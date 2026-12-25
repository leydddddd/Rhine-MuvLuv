"""Extracurricular Activities & Idle Mining finite state machine runner."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
from PIL import Image

from muvluv_assist.config import AppConfig
from muvluv_assist.logging_setup import AssistLogger
from muvluv_assist.maze.runner import make_win32_hotkey_checker, resolve_hotkey_vk
from muvluv_assist.maze.states import ScreenObservation, ScreenState, classify_screen
from muvluv_assist.maze.ui_graph import UiNodeMatch, resolve_ui_graph
from muvluv_assist.nav import NavStatus, NavigationGraph, ResolvedLocation, ScreenNavigator
from muvluv_assist.vision.roi import PROMO_CLOSE_X, PROMO_OK_CENTER, pil_to_bgr
from muvluv_assist.vision.ocr import OcrEngine
from muvluv_assist.win32.input import InputController
from muvluv_assist.win32.window import GameWindowController

# Canonical 1920x1013 fallback coordinates when Unity UI graph is unavailable.
_QUEST_TAB_PT: tuple[int, int] = (1147, 946)
_QUEST_MINING_PT: tuple[int, int] = (1580, 784)
_VOLUNTEER_COLLECT_ALL_PT: tuple[int, int] = (1294, 915)
_VOLUNTEER_DO_ALL_PT: tuple[int, int] = (960, 915)
_VOLUNTEER_BULK_OK_PT: tuple[int, int] = (1127, 915)
_VOLUNTEER_BULK_CANCEL_PT: tuple[int, int] = (800, 760)
_VOLUNTEER_CLOSE_PT: tuple[int, int] = (626, 915)
_HOME_TAB_PT: tuple[int, int] = (682, 946)
_HOME_IDLE_ACTIVITY_PT: tuple[int, int] = (1484, 712)
_IDLE_COLLECT_PT: tuple[int, int] = (1408, 796)
_IDLE_CLOSE_PT: tuple[int, int] = (960, 915)

_STUCK_REPEAT_LIMIT = 25


def _is_real_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _memory_tag(src: str, has_memory: bool) -> str:
    if has_memory:
        return "MemoryDB/UI" if src == "UI" else "MemoryDB"
    return src


class ExtracurricularRunner:
    """Drives Extracurricular (VolunteerWindow) and Idle Mining (IdleActivityWindow) FSM."""

    ENTRY_NODES: frozenset[str] = frozenset({"VolunteerWindow", "IdleActivityWindow"})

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

        ec = cfg.extracurricular
        self.done_extracurricular: bool = (not ec.enabled) or (
            not ec.collect_all and not ec.do_all
        )
        self.done_idle: bool = not ec.idle_mining_collect
        self.paused: bool = False
        self.stopped: bool = False
        self.aborted: bool = False
        self.last_state: ScreenState | None = None
        self.unknown_since: float | None = None
        self._stall_checked_this_tick: bool = False

        self._collected_count: int = 0
        self._dispatched_count: int = 0
        self._idle_collected_count: int = 0

        self._collect_done: bool = False
        self._do_all_clicked: bool = False
        self._dispatch_done: bool = False
        self._idle_collect_clicked: bool = False

        self._prev_bgr: np.ndarray | None = None
        self._prev_key_down: dict[int, bool] = {}
        self._tick_live_state: dict[str, Any] | None = None
        self._tick_ui_payload: dict[str, Any] | None = None
        self._tick_ui_match: UiNodeMatch | None = None
        self._unknown_wait_logged: bool = False
        self._last_action_key: tuple[ScreenState, str] | None = None
        self._same_action_count: int = 0
        self._bulk_wait_polls: int = 0
        self._do_all_retries: int = 0

    @property
    def phase(self) -> str:
        """Return the current activity phase name."""
        if not self.done_extracurricular:
            return "extracurricular"
        if not self.done_idle:
            return "idle_mining"
        return "done"

    def summary(self) -> dict[str, int]:
        """Return action counts across Extracurricular and Idle Mining."""
        return {
            "collected": self._collected_count,
            "dispatched": self._dispatched_count,
            "idle_collected": self._idle_collected_count,
        }

    def _ui_btn(self, key: str) -> tuple[int, int] | None:
        if self._tick_ui_match is None:
            return None
        return self._tick_ui_match.buttons.get(key)

    def _active_ui_screen(self) -> str:
        if not isinstance(self._tick_ui_payload, dict):
            return ""
        return str(self._tick_ui_payload.get("active_screen") or "").strip().lower()

    def _is_memory_db_ready(self) -> bool:
        st = self._tick_live_state
        if not isinstance(st, dict):
            return False
        return st.get("memory_db_ready") is not False

    def _extracurricular_state(self) -> dict[str, Any] | None:
        if not self._is_memory_db_ready():
            return None
        extra = (self._tick_live_state or {}).get("extracurricular")
        return extra if isinstance(extra, dict) else None

    @staticmethod
    def _extra_slot_counts(extra: dict[str, Any]) -> tuple[int, int, int] | None:
        done_count = extra.get("done_count")
        doing_count = extra.get("doing_count")
        unset_count = extra.get("unset_count")
        if not (_is_real_int(done_count) and _is_real_int(unset_count)):
            return None
        doing_val = doing_count if _is_real_int(doing_count) else 0
        total_slots = done_count + doing_val + unset_count
        if total_slots <= 0:
            return None
        return done_count, doing_val, unset_count

    def _mining_state(self) -> dict[str, Any] | None:
        if not self._is_memory_db_ready():
            return None
        mining = (self._tick_live_state or {}).get("mining")
        return mining if isinstance(mining, dict) else None

    def _update_panel(self, state_label: str) -> None:
        mining = self._mining_state()
        pts = mining.get("point") if mining is not None else None
        ore_str = str(pts) if _is_real_int(pts) else "-"
        progress_str = (
            f"C:{self._collected_count} D:{self._dispatched_count} "
            f"I:{self._idle_collected_count}"
        )
        self.logger.update_panel(
            run_num=1,
            area=self.phase,
            progress=progress_str,
            ore=ore_str,
            state=state_label,
            paused=self.paused,
        )

    def _poll_hotkeys(self) -> str | None:
        stop_down = bool(self._hotkey_checker(self._stop_vk))
        if stop_down and not self._prev_key_down.get(self._stop_vk, False):
            self._prev_key_down[self._stop_vk] = True
            self.stopped = True
            self._update_panel(self.last_state.value if self.last_state else "STOP")
            self.logger.status(
                f"Stop hotkey ({self.cfg.runner.stop_hotkey}) pressed -> stopping"
            )
            return "STOP"
        self._prev_key_down[self._stop_vk] = stop_down

        pause_down = bool(self._hotkey_checker(self._pause_vk))
        if pause_down and not self._prev_key_down.get(self._pause_vk, False):
            self.paused = not self.paused
            if not self.paused:
                self.unknown_since = None
            state_name = (
                "PAUSED"
                if self.paused
                else (self.last_state.value if self.last_state else "RUNNING")
            )
            self._update_panel(state_name)
            self.logger.status(
                f"Pause hotkey ({self.cfg.runner.pause_hotkey}) -> "
                f"{'PAUSED' if self.paused else 'RESUMED'}"
            )
        self._prev_key_down[self._pause_vk] = pause_down
        return None

    def _click(self, hwnd: int, pt: tuple[int, int], client_size: tuple[int, int]) -> bool:
        try:
            clicked = self.input_ctrl.click_client(hwnd, pt, client_size)
        except OSError as exc:
            self.logger.debug(f"Click at {pt} failed: {exc!r} -> retrying next poll")
            return False
        return bool(clicked)

    def _click_node(
        self,
        hwnd: int,
        client_size: tuple[int, int],
        ui_key: str,
        fallback: tuple[int, int],
    ) -> str | None:
        """Click a UI-graph node via `click_button` if available else `fallback`."""
        ui_pt = self._ui_btn(ui_key)
        btn_path = (
            self._tick_ui_match.button_paths.get(ui_key)
            if self._tick_ui_match is not None
            else None
        )
        target_pt = ui_pt or fallback
        if btn_path and hasattr(self.input_ctrl, "click_button"):
            try:
                clicked = bool(
                    self.input_ctrl.click_button(btn_path, target_pt, client_size)
                )
            except OSError as exc:
                self.logger.debug(
                    f"Button click for {btn_path!r} failed: {exc!r} -> retrying next poll"
                )
                return None
            return "UI" if clicked else None

        src = "UI" if ui_pt is not None else "OCR"
        if not self._click(hwnd, target_pt, client_size):
            return None
        return src

    def _check_stall(self, now: float, rgb_img: Image.Image | None, reason: str) -> bool:
        self._stall_checked_this_tick = True
        if self.unknown_since is None:
            self.unknown_since = now
            return False
        elapsed = now - self.unknown_since
        if elapsed < self.cfg.runner.stall_timeout_sec:
            return False
        if rgb_img is not None:
            stall_path = self.logger.save_stall_frame(rgb_img, f"activities_stall_{reason}")
            self.logger.status(
                f"[Activities] Stall timeout ({elapsed:.1f}s, {reason}) "
                f"-> saved {stall_path.name} and stopping"
            )
        else:
            self.logger.status(
                f"[Activities] Stall timeout ({elapsed:.1f}s, {reason}) -> stopping"
            )
        self.aborted = True
        self.stopped = True
        return True

    def _handle_title_screen(
        self, obs: ScreenObservation, hwnd: int, client_size: tuple[int, int]
    ) -> str:
        header_lower = obs.header_text.lower()
        if "sign in failed" in header_lower or "connection failed" in header_lower:
            if not self._click(hwnd, (960, 745), client_size):
                return "WAIT"
            self.logger.status("[Activities | Nav] [OCR] Dismissing Sign in failed modal")
            return "Title -> dismiss error"
        if not self._click(hwnd, (960, 540), client_size):
            return "WAIT"
        self.logger.status("[Activities | Nav] [OCR] Title Screen -> clicking to start")
        return "Title -> start"

    def _handle_promo(
        self, obs: ScreenObservation, hwnd: int, client_size: tuple[int, int]
    ) -> str:
        hdr_lower = obs.header_text.lower()
        use_ok_center = any(
            kw in hdr_lower
            for kw in (
                "announcement",
                "level up",
                "purchased",
                "info",
                "ui modal",
                "achievements unlocked",
                "reward",
            )
        )
        fallback = PROMO_OK_CENTER if use_ok_center else PROMO_CLOSE_X
        btn_src = self._click_node(hwnd, client_size, "popup_close", fallback)
        if btn_src is None:
            return "WAIT"
        self.logger.status(
            f"[Activities | Nav] [{btn_src}] Dismissed popup ({obs.header_text or 'promo'})"
        )
        return "Promo -> dismiss"

    def _nav_target_nodes(self) -> frozenset[str]:
        if not self.done_extracurricular:
            return frozenset({"VolunteerWindow"})
        return frozenset({"IdleActivityWindow"})

    def _skip_extracurricular_via_memory(self) -> bool:
        if self.done_extracurricular:
            return False
        extra = self._extracurricular_state()
        counts = self._extra_slot_counts(extra) if extra is not None else None
        if counts is None:
            return False
        done_count, _, unset_count = counts
        needs_collect = self.cfg.extracurricular.collect_all and done_count > 0
        needs_dispatch = self.cfg.extracurricular.do_all and unset_count > 0
        if needs_collect or needs_dispatch:
            return False
        self.done_extracurricular = True
        self.logger.status(
            f"[Extracurricular] [MemoryDB] Already complete "
            f"(done={done_count}, unset={unset_count}) -> skipping"
        )
        if self.done_idle:
            self.stopped = True
            return True
        return False

    def _delegate_to_navigator(
        self,
        location: ResolvedLocation,
        hwnd: int,
        client_size: tuple[int, int],
        get_frame: Callable[[], tuple[Image.Image | None, np.ndarray | None]],
    ) -> str | None:
        nav_res = self._navigator.step_toward(
            self._nav_target_nodes(), location, hwnd, client_size
        )
        if nav_res.status == NavStatus.BLOCKED_IN_ACTIVE_RUN:
            self.logger.status(
                f"[Activities | Nav] Blocked in active run "
                f"(node={location.node_id!r}, state={location.screen_state.value}) -> stopping cleanly"
            )
            self.aborted = True
            self.stopped = True
            return "STOP"
        if nav_res.status == NavStatus.STEPPED:
            self.logger.status(f"[Activities | Nav] {nav_res.action}")
            return f"Nav -> {nav_res.action}"
        if nav_res.status == NavStatus.WAIT:
            return "WAIT"
        if nav_res.status == NavStatus.STUCK:
            stall_img, _ = get_frame()
            if stall_img is not None:
                stall_path = self.logger.save_stall_frame(stall_img, "activities_nav_stuck")
                self.logger.status(
                    f"[Activities | Nav] Stuck ({nav_res.action}, saved {stall_path.name}) -> stopping"
                )
            else:
                self.logger.status(f"[Activities | Nav] Stuck ({nav_res.action}) -> stopping")
            self.aborted = True
            self.stopped = True
            return "STOP"
        return None

    def _handle_outside_maze(
        self, obs: ScreenObservation, hwnd: int, client_size: tuple[int, int]
    ) -> str:
        if self._skip_extracurricular_via_memory():
            return "STOP"

        is_quest_hub = (
            self._ui_btn("quest_extracurricular") is not None
            or self._ui_btn("quest_exercises") is not None
            or self._ui_btn("simulate_battle") is not None
            or self._ui_btn("maze_dive") is not None
            or "quest" in obs.header_text.lower()
            or self._active_ui_screen() == "questtop"
        )

        if not self.done_extracurricular:
            if is_quest_hub:
                src = self._click_node(
                    hwnd, client_size, "quest_extracurricular", _QUEST_MINING_PT
                )
                if src is None:
                    return "WAIT"
                self.logger.status(
                    f"[Extracurricular | Nav] [{src}] Quest hub -> clicking Extracurricular"
                )
                return "Nav -> Extracurricular"
            src = self._click_node(hwnd, client_size, "quest_tab", _QUEST_TAB_PT)
            if src is None:
                return "WAIT"
            self.logger.status(
                f"[Extracurricular | Nav] [{src}] Outside ({obs.header_text or '?'}) -> clicking Quest tab"
            )
            return "Nav -> Quest tab"

        is_home = (
            not is_quest_hub
            and (
                self._ui_btn("home_idle_activity") is not None
                or "home" in obs.header_text.lower()
            )
        )
        if is_home:
            src = self._click_node(
                hwnd, client_size, "home_idle_activity", _HOME_IDLE_ACTIVITY_PT
            )
            if src is None:
                return "WAIT"
            self.logger.status(
                f"[IdleMining | Nav] [{src}] Home -> clicking Idle Activity"
            )
            return "Nav -> Idle Activity"
        src = self._click_node(hwnd, client_size, "home_tab", _HOME_TAB_PT)
        if src is None:
            return "WAIT"
        self.logger.status(
            f"[IdleMining | Nav] [{src}] Outside ({obs.header_text or '?'}) -> clicking Home tab"
        )
        return "Nav -> Home tab"

    def _handle_extracurricular(self, hwnd: int, client_size: tuple[int, int]) -> str:
        # Sub-modal: VolunteerBulkActivityWindow (must check before VolunteerWindow controls)
        if (
            self._ui_btn("volunteer_bulk_ok") is not None
            or self._ui_btn("volunteer_bulk_cancel") is not None
        ):
            self._bulk_wait_polls = 0
            self._do_all_retries = 0
            if (
                self.cfg.extracurricular.do_all
                and not self.done_extracurricular
                and not self._dispatch_done
            ):
                src = self._click_node(
                    hwnd, client_size, "volunteer_bulk_ok", _VOLUNTEER_BULK_OK_PT
                )
                if src is None:
                    return "WAIT"
                self._dispatch_done = True
                self._dispatched_count += 1
                self.logger.status(
                    f"[Extracurricular] [{src}] VolunteerBulkActivityWindow -> clicking OK"
                )
                return "Extracurricular -> Bulk OK"
            src = self._click_node(
                hwnd, client_size, "volunteer_bulk_cancel", _VOLUNTEER_BULK_CANCEL_PT
            )
            if src is None:
                return "WAIT"
            self.logger.status(
                f"[Extracurricular] [{src}] VolunteerBulkActivityWindow -> clicking Close"
            )
            return "Extracurricular -> Bulk Cancel"

        if self.done_extracurricular:
            src = self._click_node(hwnd, client_size, "volunteer_close", _VOLUNTEER_CLOSE_PT)
            if src is None:
                return "WAIT"
            if self.done_idle:
                self.stopped = True
            self.logger.status(
                f"[Extracurricular] [{src}] VolunteerWindow -> clicking Close"
            )
            return "Extracurricular -> Close"

        extra = self._extracurricular_state()
        counts = self._extra_slot_counts(extra) if extra is not None else None
        if counts is not None and counts[0] == 0:
            self._collect_done = True

        need_collect = self.cfg.extracurricular.collect_all and not self._collect_done
        if counts is not None and not need_collect and counts[2] == 0:
            self._dispatch_done = True

        need_dispatch = self.cfg.extracurricular.do_all and not self._dispatch_done

        if need_collect:
            src = self._click_node(
                hwnd, client_size, "volunteer_collect_all", _VOLUNTEER_COLLECT_ALL_PT
            )
            if src is None:
                return "WAIT"
            self._collect_done = True
            self._collected_count += 1
            tag = _memory_tag(src, counts is not None)
            self.logger.status(
                f"[Extracurricular] [{tag}] VolunteerWindow -> clicking Collect All"
            )
            return "Extracurricular -> Collect All"

        if need_dispatch:
            if self._do_all_clicked:
                if self._tick_ui_match is not None and self._tick_ui_match.state is not None:
                    unset_count = counts[2] if counts is not None else None
                    if _is_real_int(unset_count) and unset_count > 0:
                        if self._bulk_wait_polls < 5:
                            self._bulk_wait_polls += 1
                            self.logger.debug(
                                "[Extracurricular] [MemoryDB/UI] Waiting for VolunteerBulkActivityWindow "
                                f"(unset_count={unset_count}, poll={self._bulk_wait_polls}/5)"
                            )
                            return "WAIT"
                        self._do_all_retries += 1
                        if self._do_all_retries >= 3:
                            self.logger.status(
                                "[Extracurricular] Do All did not open VolunteerBulkActivityWindow "
                                f"after {self._do_all_retries} attempts -> finishing extracurricular cleanly"
                            )
                            self._dispatch_done = True
                            self._do_all_clicked = False
                            self._bulk_wait_polls = 0
                        else:
                            self._do_all_clicked = False
                            self._bulk_wait_polls = 0
                    else:
                        # UI graph active without VolunteerBulkActivityWindow -> Do All had no unset slots.
                        self._dispatch_done = True
                else:
                    src = self._click_node(
                        hwnd, client_size, "volunteer_bulk_ok", _VOLUNTEER_BULK_OK_PT
                    )
                    if src is None:
                        return "WAIT"
                    self._dispatch_done = True
                    self._dispatched_count += 1
                    self.logger.status(
                        f"[Extracurricular] [{src}] VolunteerBulkActivityWindow -> clicking OK"
                    )
                    return "Extracurricular -> Bulk OK"
            if not self._dispatch_done and not self._do_all_clicked:
                src = self._click_node(
                    hwnd, client_size, "volunteer_do_all", _VOLUNTEER_DO_ALL_PT
                )
                if src is None:
                    return "WAIT"
                self._do_all_clicked = True
                self._bulk_wait_polls = 0
                tag = _memory_tag(src, counts is not None)
                self.logger.status(
                    f"[Extracurricular] [{tag}] VolunteerWindow -> clicking Do All"
                )
                return "Extracurricular -> Do All"

        src = self._click_node(hwnd, client_size, "volunteer_close", _VOLUNTEER_CLOSE_PT)
        if src is None:
            return "WAIT"
        self.done_extracurricular = True
        if self.done_idle:
            self.stopped = True
        tag = _memory_tag(src, counts is not None)
        self.logger.status(
            f"[Extracurricular] [{tag}] VolunteerWindow -> clicking Close"
        )
        return "Extracurricular -> Close"

    def _handle_idle_activity(self, hwnd: int, client_size: tuple[int, int]) -> str:
        if (
            self.done_idle
            or not self.cfg.extracurricular.idle_mining_collect
            or self._idle_collect_clicked
        ):
            src = self._click_node(hwnd, client_size, "idle_close", _IDLE_CLOSE_PT)
            if src is None:
                return "WAIT"
            self.done_idle = True
            if self.done_extracurricular:
                self.stopped = True
            self.logger.status(f"[IdleMining] [{src}] IdleActivityWindow -> clicking Close")
            return "Idle -> Close"

        src = self._click_node(hwnd, client_size, "idle_collect", _IDLE_COLLECT_PT)
        if src is None:
            return "WAIT"
        self._idle_collect_clicked = True
        self._idle_collected_count += 1
        mining = self._mining_state()
        tag = _memory_tag(src, mining is not None)
        lvl = mining.get("current_level") if mining is not None else None
        lvl_note = f" (Lv.{lvl})" if _is_real_int(lvl) else ""
        self.logger.status(
            f"[IdleMining] [{tag}] IdleActivityWindow -> clicking Collect{lvl_note}"
        )
        return "Idle -> Collect"

    def step_once(self) -> str:
        """Execute a single capture -> classify -> act cycle."""
        self._stall_checked_this_tick = False
        if self.stopped:
            return "STOP"
        if not self.done_idle and not hasattr(self.input_ctrl, "get_ui"):
            self.done_idle = True
            self.logger.status(
                "[IdleMining] [OCR] Idle Mining skipped (Direct Bridge UI required)"
            )
        if self.done_extracurricular and self.done_idle:
            self.stopped = True
            return "STOP"

        hotkey_action = self._poll_hotkeys()
        if hotkey_action == "STOP":
            return "STOP"
        if self.paused:
            self._update_panel("PAUSED")
            return "PAUSED"

        now = self._monotonic()
        info = self.window_ctrl.find_window()
        if info is None:
            if self._check_stall(now, None, "window_missing"):
                return "STOP"
            return "WAIT"

        self._tick_live_state = None
        self._tick_ui_payload = None
        self._tick_ui_match = None

        if hasattr(self.input_ctrl, "get_state"):
            try:
                st = self.input_ctrl.get_state()
                if isinstance(st, dict):
                    self._tick_live_state = st
            except Exception:
                self._tick_live_state = None
        if hasattr(self.input_ctrl, "get_ui"):
            try:
                ui_payload = self.input_ctrl.get_ui()
                if isinstance(ui_payload, dict) and ui_payload.get("ok"):
                    self._tick_ui_payload = ui_payload
                    self._tick_ui_match = resolve_ui_graph(
                        ui_payload, self._tick_live_state
                    )
            except Exception:
                self._tick_ui_payload = None
                self._tick_ui_match = None

        rgb_img: Image.Image | None = None
        bgr: np.ndarray | None = None
        frame_attempted = False

        def _ensure_frame() -> tuple[Image.Image | None, np.ndarray | None]:
            nonlocal rgb_img, bgr, frame_attempted
            if frame_attempted:
                return rgb_img, bgr
            frame_attempted = True
            rgb_img = self.window_ctrl.capture_rgb(info.hwnd)
            if rgb_img is not None:
                bgr = pil_to_bgr(rgb_img)
            return rgb_img, bgr

        ui_payload_dict = self._tick_ui_payload or {}
        sw = ui_payload_dict.get("screen_width")
        if not (_is_real_int(sw) and sw > 0):
            sw = ui_payload_dict.get("width")
        sh = ui_payload_dict.get("screen_height")
        if not (_is_real_int(sh) and sh > 0):
            sh = ui_payload_dict.get("height")
        if _is_real_int(sw) and _is_real_int(sh) and sw > 0 and sh > 0:
            client_size = (int(sw), int(sh))
        elif info.client_size[0] > 0 and info.client_size[1] > 0:
            client_size = info.client_size
        else:
            cap_img, _ = _ensure_frame()
            if cap_img is None:
                if self._check_stall(now, None, "capture_failed"):
                    return "STOP"
                return "WAIT"
            client_size = (cap_img.width, cap_img.height)

        if self._tick_ui_match is not None and self._tick_ui_match.state is not None:
            if self._tick_ui_match.state == ScreenState.PROMO_POPUP:
                active_hdr = "UI Modal"
            else:
                raw_screen = str(
                    (self._tick_ui_payload or {}).get("active_screen") or "UI Graph"
                )
                if (
                    self._tick_ui_match.state == ScreenState.OUTSIDE_MAZE
                    and (
                        self._ui_btn("quest_extracurricular") is not None
                        or self._ui_btn("quest_exercises") is not None
                        or self._ui_btn("simulate_battle") is not None
                        or self._ui_btn("maze_dive") is not None
                    )
                ):
                    active_hdr = "QuestTop"
                elif (
                    raw_screen.strip().lower() == "home"
                    and self._ui_btn("home_idle_activity") is None
                ):
                    active_hdr = "UI Graph"
                else:
                    active_hdr = raw_screen
            obs = ScreenObservation(
                state=self._tick_ui_match.state,
                area=None,
                progress=None,
                ore=None,
                header_text=active_hdr,
            )
        else:
            cap_img, cap_bgr = _ensure_frame()
            if cap_img is None or cap_bgr is None:
                if self._check_stall(now, None, "capture_failed"):
                    return "STOP"
                return "WAIT"
            obs = classify_screen(cap_bgr, self.ocr, prev_bgr=self._prev_bgr)
            if obs.state == ScreenState.UNKNOWN and self._tick_ui_payload is not None:
                pre_loc = self._nav_graph.resolve_location(
                    self._tick_ui_payload,
                    self._tick_live_state,
                    ui_match=self._tick_ui_match,
                )
                if pre_loc.node_id is not None and pre_loc.screen_state != ScreenState.UNKNOWN:
                    obs = ScreenObservation(
                        state=pre_loc.screen_state,
                        area=None,
                        progress=None,
                        ore=None,
                        header_text=pre_loc.node_id,
                        node_id=pre_loc.node_id,
                    )

        self.last_state = obs.state
        if obs.state == ScreenState.TRANSITION:
            return "WAIT"

        if bgr is not None:
            self._prev_bgr = bgr

        if obs.state == ScreenState.UNKNOWN:
            self._update_panel(obs.state.value)
            if self._check_stall(now, rgb_img, "unknown"):
                return "STOP"
            if not self._unknown_wait_logged:
                self._unknown_wait_logged = True
                self.logger.debug(
                    f"[Activities] UNKNOWN screen (header={obs.header_text!r}) -> waiting"
                )
            return "WAIT"

        self._unknown_wait_logged = False
        self._update_panel(obs.state.value)

        location = self._nav_graph.resolve_location(
            self._tick_ui_payload,
            self._tick_live_state,
            obs,
            ui_match=self._tick_ui_match,
        )

        def _handle_outside_or_nav() -> str:
            if self._skip_extracurricular_via_memory():
                return "STOP"
            if location.node_id is not None and location.node_id not in ("Home", "QuestTop"):
                nav_action = self._delegate_to_navigator(
                    location, info.hwnd, client_size, _ensure_frame
                )
                if nav_action is not None:
                    return nav_action
            return self._handle_outside_maze(obs, info.hwnd, client_size)

        handlers: dict[ScreenState, Callable[[], str]] = {
            ScreenState.TITLE_SCREEN: lambda: self._handle_title_screen(
                obs, info.hwnd, client_size
            ),
            ScreenState.PROMO_POPUP: lambda: self._handle_promo(
                obs, info.hwnd, client_size
            ),
            ScreenState.OUTSIDE_MAZE: _handle_outside_or_nav,
            ScreenState.EXTRACURRICULAR: lambda: self._handle_extracurricular(
                info.hwnd, client_size
            ),
            ScreenState.IDLE_ACTIVITY: lambda: self._handle_idle_activity(
                info.hwnd, client_size
            ),
        }
        handler = handlers.get(obs.state)
        if handler is None:
            nav_action = self._delegate_to_navigator(
                location, info.hwnd, client_size, _ensure_frame
            )
            if nav_action is not None:
                if nav_action in ("WAIT", "STOP"):
                    self._last_action_key = None
                    self._same_action_count = 0
                    return nav_action
                action_result = nav_action
            else:
                if (
                    self.unknown_since is not None
                    and (now - self.unknown_since) >= self.cfg.runner.stall_timeout_sec
                ):
                    _ensure_frame()
                if self._check_stall(now, rgb_img, f"unexpected_{obs.state.value.lower()}"):
                    return "STOP"
                return "WAIT"
        else:
            action_result = handler()
        if not self._stall_checked_this_tick:
            self.unknown_since = None
        if action_result in ("WAIT", "STOP", "PAUSED"):
            self._last_action_key = None
            self._same_action_count = 0
            return action_result

        key = (obs.state, action_result)
        if key == self._last_action_key:
            self._same_action_count += 1
        else:
            self._last_action_key = key
            self._same_action_count = 1

        if self._same_action_count >= _STUCK_REPEAT_LIMIT:
            stall_img, _ = _ensure_frame()
            if stall_img is not None:
                stall_path = self.logger.save_stall_frame(
                    stall_img, f"activities_stuck_{obs.state.value.lower()}"
                )
                self.logger.status(
                    f"[Activities] Stuck repeating {obs.state.value} ({action_result}) "
                    f"{_STUCK_REPEAT_LIMIT}x (saved {stall_path.name}) -> stopping"
                )
            else:
                self.logger.status(
                    f"[Activities] Stuck repeating {obs.state.value} ({action_result}) "
                    f"{_STUCK_REPEAT_LIMIT}x -> stopping"
                )
            self.aborted = True
            self.stopped = True
            return "STOP"
        return action_result

    def run(self, *, max_steps: int | None = None) -> dict[str, int]:
        """Run the Extracurricular & Idle Mining FSM until complete, stopped, or `max_steps`."""
        steps = 0
        try:
            while not self.stopped:
                if self.done_extracurricular and self.done_idle:
                    self.logger.status(
                        "[Activities] All enabled activities complete -> stopping cleanly"
                    )
                    self.stopped = True
                    break
                if max_steps is not None and steps >= max_steps:
                    break
                result = self.step_once()
                steps += 1
                if result == "STOP":
                    break
                self._sleep(self.cfg.window.screenshot_interval_sec)
        except KeyboardInterrupt:
            self.stopped = True
            self.logger.status("Interrupted (Ctrl+C) -> stopping cleanly")
        finally:
            self._update_panel("STOPPED" if self.stopped else "IDLE")
        return self.summary()
