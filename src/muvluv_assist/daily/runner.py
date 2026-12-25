"""Sequential Daily Routine orchestrator across Activities, Simulation, Exercises, and Maze."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
import time
from typing import Any

from muvluv_assist.activities.runner import ExtracurricularRunner
from muvluv_assist.config import AppConfig
from muvluv_assist.exercises.runner import ExercisesRunner
from muvluv_assist.logging_setup import AssistLogger
from muvluv_assist.main_quest.runner import MainQuestRunner
from muvluv_assist.maze.runner import (
    MazeRunner,
    make_win32_hotkey_checker,
    resolve_hotkey_vk,
)
from muvluv_assist.maze.states import ScreenObservation, ScreenState, classify_screen
from muvluv_assist.maze.ui_graph import UiNodeMatch, resolve_ui_graph
from muvluv_assist.nav import NavStatus, NavigationGraph, ResolvedLocation, ScreenNavigator
from muvluv_assist.simulation.runner import SimulationRunner
from muvluv_assist.vision.ocr import OcrEngine
from muvluv_assist.vision.roi import pil_to_bgr
from muvluv_assist.win32.input import InputController
from muvluv_assist.win32.window import GameWindowController


class DailyRoutineRunner:
    """Runs enabled daily phases in order and halts immediately on user/hotkey stop."""

    def __init__(
        self,
        cfg: AppConfig,
        window_ctrl: GameWindowController,
        input_ctrl: InputController,
        ocr: OcrEngine,
        logger: AssistLogger,
        *,
        hotkey_checker: Callable[[int], bool] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cfg = cfg
        self.window_ctrl = window_ctrl
        self.input_ctrl = input_ctrl
        self.ocr = ocr
        self.logger = logger

        self._hotkey_checker = (
            hotkey_checker if hotkey_checker is not None else make_win32_hotkey_checker()
        )
        self._sleep = sleep_fn
        self._monotonic = monotonic_fn
        self._pause_vk = resolve_hotkey_vk(cfg.runner.pause_hotkey)
        self._stop_vk = resolve_hotkey_vk(cfg.runner.stop_hotkey)
        self._nav_graph = NavigationGraph.load_default()
        self._navigator = ScreenNavigator(self._nav_graph, input_ctrl, logger)

        self.stopped: bool = False
        self.paused: bool = False
        self._stop_requested: bool = False
        self._prev_key_down: dict[int, bool] = {}
        self._active_runner: Any | None = None
        self.completed_phases: list[str] = []

    def request_stop(self) -> None:
        """Cancel the daily routine and signal any currently active sub-runner to stop."""
        self._stop_requested = True
        self.stopped = True
        active = self._active_runner
        if active is not None and hasattr(active, "stopped"):
            active.stopped = True

    def _sub_hotkey_checker(self, vk: int) -> bool:
        if self._stop_requested and vk == self._stop_vk:
            return True
        pressed = bool(self._hotkey_checker(vk))
        if pressed and vk == self._stop_vk:
            self._stop_requested = True
            self.stopped = True
        return pressed

    def _is_cancelled(self) -> bool:
        if self._stop_requested or self.stopped:
            self._stop_requested = True
            self.stopped = True
            return True
        if bool(self._hotkey_checker(self._stop_vk)):
            self._stop_requested = True
            self.stopped = True
            return True
        return False

    def _poll_hotkeys(self) -> str | None:
        stop_down = bool(self._hotkey_checker(self._stop_vk))
        if stop_down and not self._prev_key_down.get(self._stop_vk, False):
            self._prev_key_down[self._stop_vk] = True
            self._stop_requested = True
            self.stopped = True
            self.logger.status(
                f"[Daily] Stop hotkey ({self.cfg.runner.stop_hotkey}) pressed -> stopping"
            )
            return "STOP"
        self._prev_key_down[self._stop_vk] = stop_down

        pause_down = bool(self._hotkey_checker(self._pause_vk))
        if pause_down and not self._prev_key_down.get(self._pause_vk, False):
            self.paused = not self.paused
            self.logger.status(
                f"[Daily] Pause hotkey ({self.cfg.runner.pause_hotkey}) -> "
                f"{'PAUSED' if self.paused else 'RESUMED'}"
            )
        self._prev_key_down[self._pause_vk] = pause_down
        return None

    def _navigate_between_phases(
        self,
        target_nodes: set[str] | frozenset[str],
        *,
        max_steps: int = 12,
        max_wait_polls: int = 60,
    ) -> bool:
        """Route via `ScreenNavigator` toward `target_nodes`, aborting on active-run barriers."""
        interval = float(getattr(self.cfg.window, "screenshot_interval_sec", 0.0) or 0.0)
        targets = frozenset(target_nodes)
        self._navigator.reset()
        last_location: ResolvedLocation | None = None
        steps = 0
        wait_polls = 0

        def _abort_wait(reason: str) -> bool:
            self.logger.status(f"[Daily | Nav] {reason} -> aborting remaining phases")
            self._stop_requested = True
            self.stopped = True
            return False

        while steps < max_steps:
            if self._poll_hotkeys() == "STOP" or self._is_cancelled():
                return False
            if self.paused:
                if interval > 0:
                    self._sleep(interval)
                continue

            info = self.window_ctrl.find_window()
            if info is None:
                wait_polls += 1
                if wait_polls >= max_wait_polls:
                    return _abort_wait(
                        f"Game window missing after {wait_polls} polls during phase transition"
                    )
                if interval > 0:
                    self._sleep(interval)
                continue

            live_state: dict[str, Any] | None = None
            ui_payload: dict[str, Any] | None = None
            ui_match: UiNodeMatch | None = None
            if hasattr(self.input_ctrl, "get_state"):
                try:
                    st = self.input_ctrl.get_state()
                    if isinstance(st, dict):
                        live_state = st
                except Exception:
                    live_state = None
            if hasattr(self.input_ctrl, "get_ui"):
                try:
                    raw_ui = self.input_ctrl.get_ui()
                    if isinstance(raw_ui, dict) and raw_ui.get("ok"):
                        ui_payload = raw_ui
                        ui_match = resolve_ui_graph(raw_ui, live_state)
                except Exception:
                    ui_payload = None
                    ui_match = None

            rgb_img: Any = None
            obs: ScreenObservation | None = None
            location = self._nav_graph.resolve_location(
                ui_payload, live_state, None, ui_match=ui_match
            )
            if location.node_id is None and not location.in_transition:
                rgb_img = self.window_ctrl.capture_rgb(info.hwnd)
                if rgb_img is None and ui_payload is None:
                    wait_polls += 1
                    if wait_polls >= max_wait_polls:
                        return _abort_wait(
                            f"Capture and UI bridge unavailable after {wait_polls} polls during phase transition"
                        )
                    if interval > 0:
                        self._sleep(interval)
                    continue
                if rgb_img is not None:
                    obs = classify_screen(pil_to_bgr(rgb_img), self.ocr)
                    location = self._nav_graph.resolve_location(
                        ui_payload, live_state, obs, ui_match=ui_match
                    )

            sw = (ui_payload or {}).get("screen_width") or (ui_payload or {}).get("width")
            sh = (ui_payload or {}).get("screen_height") or (ui_payload or {}).get("height")
            if (
                isinstance(sw, int)
                and not isinstance(sw, bool)
                and isinstance(sh, int)
                and not isinstance(sh, bool)
                and sw > 0
                and sh > 0
            ):
                client_size = (int(sw), int(sh))
            elif info.client_size[0] > 0 and info.client_size[1] > 0:
                client_size = info.client_size
            elif rgb_img is not None:
                client_size = (rgb_img.width, rgb_img.height)
            else:
                rgb_img = self.window_ctrl.capture_rgb(info.hwnd)
                if rgb_img is None and ui_payload is None:
                    wait_polls += 1
                    if wait_polls >= max_wait_polls:
                        return _abort_wait(
                            f"Capture and UI bridge unavailable after {wait_polls} polls during phase transition"
                        )
                    if interval > 0:
                        self._sleep(interval)
                    continue
                client_size = (
                    (rgb_img.width, rgb_img.height) if rgb_img is not None else (1920, 1013)
                )

            last_location = location
            nav_res = self._navigator.step_toward(targets, location, info.hwnd, client_size)
            if nav_res.status == NavStatus.ARRIVED:
                return True
            if nav_res.status in (
                NavStatus.BLOCKED_IN_ACTIVE_RUN,
                NavStatus.STUCK,
                NavStatus.UNREACHABLE,
            ):
                self.logger.status(
                    f"[Daily | Nav] {nav_res.status.value} at "
                    f"node={location.node_id!r}, state={location.screen_state.value} "
                    f"({nav_res.action}) -> aborting remaining phases"
                )
                self._stop_requested = True
                self.stopped = True
                return False

            if nav_res.status == NavStatus.WAIT:
                wait_polls += 1
                if wait_polls >= max_wait_polls:
                    return _abort_wait(
                        f"Timed out waiting on transition after {wait_polls} polls ({nav_res.action})"
                    )
                if interval > 0:
                    self._sleep(interval)
                continue

            if nav_res.status == NavStatus.STEPPED:
                self.logger.status(f"[Daily | Nav] {nav_res.action}")
            steps += 1
            if interval > 0:
                self._sleep(interval)

        last_desc = (
            f"node={last_location.node_id!r}, state={last_location.screen_state.value}"
            if last_location is not None
            else "unknown"
        )
        self.logger.status(
            f"[Daily | Nav] Exceeded max_steps={max_steps} before reaching {sorted(targets)} "
            f"(last={last_desc}) -> aborting remaining phases"
        )
        self._stop_requested = True
        self.stopped = True
        return False

    def _return_to_hub(self, *, max_steps: int = 12) -> bool:
        """Back out of sub-screens until `Home` or `QuestTop` is reached."""
        return self._navigate_between_phases(
            frozenset({"Home", "QuestTop"}), max_steps=max_steps
        )

    def _build_activities_config(self) -> AppConfig:
        run_extra = bool(self.cfg.daily.run_extracurricular)
        run_idle = bool(self.cfg.daily.run_idle_mining)
        return replace(
            self.cfg,
            extracurricular=replace(
                self.cfg.extracurricular,
                enabled=bool(run_extra and self.cfg.extracurricular.enabled),
                collect_all=bool(run_extra and self.cfg.extracurricular.collect_all),
                do_all=bool(run_extra and self.cfg.extracurricular.do_all),
                idle_mining_collect=bool(
                    run_idle and self.cfg.extracurricular.idle_mining_collect
                ),
            ),
        )

    def _run_phase(
        self,
        phase_key: str,
        log_label: str,
        runner_cls: Any,
        *,
        max_steps_per_phase: int | None,
        use_run_loop: bool = False,
    ) -> int:
        self.logger.status(f"[Daily] {log_label}")
        runner = runner_cls(
            self.cfg,
            self.window_ctrl,
            self.input_ctrl,
            self.ocr,
            self.logger,
            hotkey_checker=self._sub_hotkey_checker,
            sleep_fn=self._sleep,
            monotonic_fn=self._monotonic,
        )
        self._active_runner = runner
        runs = (
            runner.run_loop(max_steps=max_steps_per_phase)
            if use_run_loop
            else runner.run(max_steps=max_steps_per_phase)
        )
        self._active_runner = None
        aborted = bool(getattr(runner, "aborted", False))
        if self._is_cancelled() or aborted:
            if aborted:
                self._stop_requested = True
                self.stopped = True
                self.logger.status(f"[Daily] {phase_key} aborted (stall/stuck) -> halting")
            else:
                self.logger.status(f"[Daily] Cancelled during {phase_key} -> halting")
        else:
            self.completed_phases.append(phase_key)
        return runs

    def run(self, *, max_steps_per_phase: int | None = None) -> dict[str, Any]:
        """Execute enabled daily phases sequentially until complete or cancelled."""
        self.completed_phases = []
        results: dict[str, Any] = {
            "phases": self.completed_phases,
            "cancelled": False,
        }

        try:
            if not self._is_cancelled() and (
                self.cfg.daily.run_extracurricular or self.cfg.daily.run_idle_mining
            ):
                phase_cfg = self._build_activities_config()
                self.logger.status(
                    "[Daily] Phase 1: Starting Activities "
                    f"(extracurricular={self.cfg.daily.run_extracurricular}, "
                    f"idle_mining={self.cfg.daily.run_idle_mining})"
                )
                act_runner = ExtracurricularRunner(
                    phase_cfg,
                    self.window_ctrl,
                    self.input_ctrl,
                    self.ocr,
                    self.logger,
                    hotkey_checker=self._sub_hotkey_checker,
                    sleep_fn=self._sleep,
                    monotonic_fn=self._monotonic,
                )
                self._active_runner = act_runner
                act_summary = act_runner.run(max_steps=max_steps_per_phase)
                self._active_runner = None
                if self.cfg.daily.run_extracurricular:
                    results["extracurricular"] = {
                        "collected": int(act_summary.get("collected", 0)),
                        "dispatched": int(act_summary.get("dispatched", 0)),
                    }
                if self.cfg.daily.run_idle_mining:
                    results["idle_mining"] = {
                        "idle_collected": int(act_summary.get("idle_collected", 0)),
                    }
                act_aborted = bool(getattr(act_runner, "aborted", False))
                if self._is_cancelled() or act_aborted:
                    if act_aborted:
                        self._stop_requested = True
                        self.stopped = True
                        self.logger.status("[Daily] Activities aborted (stall/stuck) -> halting")
                    else:
                        self.logger.status("[Daily] Cancelled during Activities -> halting")
                else:
                    if self.cfg.daily.run_extracurricular:
                        self.completed_phases.append("extracurricular")
                    if self.cfg.daily.run_idle_mining:
                        self.completed_phases.append("idle_mining")

            if not self._is_cancelled() and self.cfg.daily.run_simulation:
                if self.completed_phases:
                    self._return_to_hub()
                if not self._is_cancelled():
                    results["simulation"] = self._run_phase(
                        "simulation",
                        "Phase 2: Starting Battle Simulation",
                        SimulationRunner,
                        max_steps_per_phase=max_steps_per_phase,
                    )

            if not self._is_cancelled() and self.cfg.daily.run_exercises:
                if self.completed_phases:
                    self._return_to_hub()
                if not self._is_cancelled():
                    results["exercises"] = self._run_phase(
                        "exercises",
                        "Phase 3: Starting Exercises",
                        ExercisesRunner,
                        max_steps_per_phase=max_steps_per_phase,
                    )

            if not self._is_cancelled() and self.cfg.daily.run_main_quest:
                if self.completed_phases:
                    self._return_to_hub()
                if not self._is_cancelled():
                    results["main_quest"] = self._run_phase(
                        "main_quest",
                        "Phase 4: Starting Main Quest",
                        MainQuestRunner,
                        max_steps_per_phase=max_steps_per_phase,
                    )

            if not self._is_cancelled() and self.cfg.daily.run_maze_dive:
                if self.completed_phases:
                    self._return_to_hub()
                if not self._is_cancelled():
                    results["maze_dive"] = self._run_phase(
                        "maze_dive",
                        "Phase 5: Starting Maze Dive",
                        MazeRunner,
                        max_steps_per_phase=max_steps_per_phase,
                        use_run_loop=True,
                    )
        except KeyboardInterrupt:
            self._stop_requested = True
            self.stopped = True
            self.logger.status("[Daily] Interrupted (Ctrl+C) -> stopping cleanly")
        finally:
            self._active_runner = None
            results["cancelled"] = bool(self._stop_requested or self.stopped)
            self.logger.update_panel(
                run_num=1,
                area="daily",
                progress=f"{len(self.completed_phases)} phases",
                ore="-",
                state="STOPPED" if self.stopped else "IDLE",
                paused=False,
            )
            self.logger.status(
                f"[Daily] Finished daily routine "
                f"(phases={self.completed_phases}, cancelled={results['cancelled']})"
            )
        return results


__all__ = ["DailyRoutineRunner"]
