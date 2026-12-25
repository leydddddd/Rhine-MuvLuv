"""Main Quest campaign progression finite state machine runner."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

import numpy as np
from PIL import Image

from muvluv_assist.config import AppConfig
from muvluv_assist.logging_setup import AssistLogger
from muvluv_assist.maze.runner import (
    _NEXT_CTA_PT,
    log_combat_skip_attempt,
    make_win32_hotkey_checker,
    resolve_hotkey_vk,
)
from muvluv_assist.maze.states import ScreenObservation, ScreenState, classify_screen
from muvluv_assist.maze.ui_graph import UiNodeMatch, resolve_ui_graph
from muvluv_assist.nav import NavStatus, NavigationGraph, ResolvedLocation, ScreenNavigator
from muvluv_assist.vision.matcher import classify_button_color, has_skip_button
from muvluv_assist.vision.ocr import OcrEngine
from muvluv_assist.vision.roi import (
    COMBAT_SKIP_BOX,
    PROMO_CLOSE_X,
    PROMO_OK_CENTER,
    SIM_AUTO_FORM_ATTACK_PT,
    SIM_AUTO_FORM_BALANCE_PT,
    SIM_AUTO_FORM_CANCEL_PT,
    SIM_AUTO_FORM_DEFENSE_PT,
    SIM_AUTO_FORM_MEMORY_BOX,
    SIM_AUTO_FORM_MEMORY_PT,
    SIM_AUTO_FORM_TITLE_BOX,
    SIM_FEATURE_UNLOCKED_CLOSE_PT,
    SIM_FEATURE_UNLOCKED_TITLE_BOX,
    SIM_PREP_AUTO_PT,
    SIM_PREP_DEPLOY_PT,
    SIM_READY_BTN_BOX,
    crop_canonical,
    pil_to_bgr,
)
from muvluv_assist.win32.input import InputController
from muvluv_assist.win32.window import GameWindowController

_MAIN_QUEST_START_PT: tuple[int, int] = (1675, 944)
_MAIN_QUEST_DIFFICULTY_PT: tuple[int, int] = (1712, 779)
_SCENARIO_MENU_PT: tuple[int, int] = (1860, 60)
_SCENARIO_SKIP_PT: tuple[int, int] = (1297, 60)
_SCENARIO_CHOICE_PT: tuple[int, int] = (1442, 448)
_RESULT_HOME_PT: tuple[int, int] = (238, 943)

_AUTO_FORMATION_POINTS: dict[str, tuple[int, int]] = {
    "attack": SIM_AUTO_FORM_ATTACK_PT,
    "defense": SIM_AUTO_FORM_DEFENSE_PT,
    "balance": SIM_AUTO_FORM_BALANCE_PT,
}

_MODE_DIFFICULTY_QUEUES: dict[str, tuple[str, ...]] = {
    "normal": ("normal",),
    "hard": ("hard",),
    "normal_then_hard": ("normal", "hard"),
    "hard_then_normal": ("hard", "normal"),
}

_STUCK_REPEAT_LIMIT = 25
_MAX_COMBAT_SKIP_CLICKS = 20
_MAX_DIFFICULTY_TOGGLE_CLICKS = 3
_MAX_MISSING_START_TICKS = 3
_SCENARIO_SKIP_RETRY_SEC = 8.0
_MID_SWAP_STALL_SEC = 10.0


def _is_real_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


class MainQuestRunner:
    """Drives the Main Quest FSM loop (Normal/Hard/Sequential battles & Scenarios)."""

    ENTRY_NODES: frozenset[str] = frozenset({"MainQuest"})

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

        self._diff_queue: list[str] = list(
            _MODE_DIFFICULTY_QUEUES.get(cfg.main_quest.mode, ("normal",))
        )
        self._diff_idx: int = 0

        self.run_num: int = 1
        self.completed_runs: int = 0
        self.current_stage_label: str | None = None
        self.last_state: ScreenState | None = None
        self.unknown_since: float | None = None
        self.paused: bool = False
        self.stopped: bool = False
        self.aborted: bool = False
        self._stall_checked_this_tick: bool = False

        self._prev_bgr: np.ndarray | None = None
        self._prev_key_down: dict[int, bool] = {}
        self._last_skip_click_at: float | None = None
        self._last_battle_at: float | None = None
        self._tick_live_state: dict[str, Any] | None = None
        self._tick_ui_payload: dict[str, Any] | None = None
        self._tick_ui_match: UiNodeMatch | None = None

        self._defeat_count: int = 0
        self._auto_form_done: bool = False
        self._empty_team_auto_pending: bool = False
        self._combat_wait_logged: bool = False
        self._combat_skip_clicks: int = 0
        self._combat_skip_log_count: int = 0
        self._unknown_wait_logged: bool = False
        self._last_action_key: tuple[str, str] | None = None
        self._same_action_count: int = 0

        self._scenario_skip_toggled: bool = False
        self._scenario_skip_at: float | None = None
        self._scenario_skip_retried: bool = False
        self._scenario_wait_logged: bool = False
        self._diff_swap_started_at: float | None = None
        self._diff_toggle_clicks: int = 0
        self._missing_start_ticks: int = 0

    @property
    def active_difficulty(self) -> str:
        return self._diff_queue[self._diff_idx]

    def _ui_btn(self, key: str) -> tuple[int, int] | None:
        if self._tick_ui_match is None:
            return None
        return self._tick_ui_match.buttons.get(key)

    def _main_quest_state(self, difficulty: str) -> dict[str, Any] | None:
        st = self._tick_live_state
        if not isinstance(st, dict) or st.get("memory_db_ready") is False:
            return None
        mq = st.get("main_quest")
        if not isinstance(mq, dict):
            return None
        diff_state = mq.get(difficulty)
        return diff_state if isinstance(diff_state, dict) else None

    def _update_panel(self, state_label: str) -> None:
        mq = self._main_quest_state(self.active_difficulty)
        if mq is not None and _is_real_int(mq.get("cleared_sequence")) and _is_real_int(mq.get("max_sequence")):
            progress_str = f"{mq['cleared_sequence']}/{mq['max_sequence']}"
        else:
            progress_str = str(self.completed_runs)
        area_str = self.current_stage_label or self.active_difficulty.title()
        self.logger.update_panel(
            run_num=self.run_num,
            area=area_str,
            progress=progress_str,
            ore=self.active_difficulty.title(),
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
        """Click a UI-graph node via `click_button` when available else `fallback`."""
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
            stall_path = self.logger.save_stall_frame(rgb_img, f"main_quest_stall_{reason}")
            self.logger.status(
                f"[MainQuest #{self.run_num}] Stall timeout ({elapsed:.1f}s, {reason}) "
                f"-> saved {stall_path.name} and stopping"
            )
        else:
            self.logger.status(
                f"[MainQuest #{self.run_num}] Stall timeout ({elapsed:.1f}s, {reason}) -> stopping"
            )
        self.aborted = True
        self.stopped = True
        return True

    def _advance_difficulty_or_stop(self) -> bool:
        """Advance to the next difficulty in sequential modes, or return False when done."""
        if self._diff_idx + 1 < len(self._diff_queue):
            self._diff_idx += 1
            self._defeat_count = 0
            self._auto_form_done = False
            self._empty_team_auto_pending = False
            self._diff_toggle_clicks = 0
            self._diff_swap_started_at = None
            self._missing_start_ticks = 0
            self._scenario_skip_toggled = False
            self._scenario_skip_at = None
            self._scenario_skip_retried = False
            self.current_stage_label = None
            return True
        return False

    def _enforce_battle_pacing(self) -> None:
        min_interval = float(getattr(self.cfg.window, "min_battle_interval_sec", 0.0) or 0.0)
        if min_interval <= 0.0 or self._last_battle_at is None:
            return
        remaining = min_interval - (self._monotonic() - self._last_battle_at)
        if remaining > 0.0:
            self._sleep(remaining)

    def _fetch_bridge_state_and_ui(self) -> None:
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

    def _apply_bridge_overrides(self, obs: ScreenObservation) -> ScreenObservation:
        if self._tick_ui_match is None or self._tick_ui_match.state is None:
            return obs
        if (
            self._tick_ui_match.state == ScreenState.PROMO_POPUP
            and obs.state not in (ScreenState.PROMO_POPUP, ScreenState.TRANSITION)
        ):
            return ScreenObservation(
                state=ScreenState.PROMO_POPUP,
                area=obs.area,
                progress=obs.progress,
                ore=obs.ore,
                header_text="UI Modal",
                node_id=self._tick_ui_match.node_id,
            )
        if obs.state in (ScreenState.UNKNOWN, ScreenState.TRANSITION):
            active_hdr = (
                "UI Modal"
                if self._tick_ui_match.state == ScreenState.PROMO_POPUP
                else str((self._tick_ui_payload or {}).get("active_screen") or "UI Graph")
            )
            return ScreenObservation(
                state=self._tick_ui_match.state,
                area=obs.area,
                progress=obs.progress,
                ore=obs.ore,
                header_text=active_hdr,
                node_id=self._tick_ui_match.node_id,
            )
        return obs

    def _handle_title_screen(
        self, obs: ScreenObservation, hwnd: int, client_size: tuple[int, int]
    ) -> str:
        header_lower = obs.header_text.lower()
        if "sign in failed" in header_lower or "connection failed" in header_lower:
            if not self._click(hwnd, (960, 745), client_size):
                return "WAIT"
            self.logger.status(
                f"[MainQuest #{self.run_num} | Nav] Dismissing Sign in failed modal"
            )
            return "Title -> dismiss error"
        if not self._click(hwnd, (960, 540), client_size):
            return "WAIT"
        self.logger.status(
            f"[MainQuest #{self.run_num} | Nav] Title Screen -> clicking to start"
        )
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
            f"[MainQuest #{self.run_num} | Nav] [{btn_src}] Dismissed popup ({obs.header_text or 'promo'})"
        )
        return "Promo -> dismiss"

    def _handle_scenario(
        self,
        now: float,
        hwnd: int,
        client_size: tuple[int, int],
    ) -> str:
        self._diff_toggle_clicks = 0
        self._diff_swap_started_at = None
        self._missing_start_ticks = 0

        if not self.cfg.main_quest.auto_skip_scenario:
            if not self._scenario_wait_logged:
                self._scenario_wait_logged = True
                self.logger.status(
                    f"[MainQuest #{self.run_num}] Scenario in progress (auto_skip_scenario=False)"
                )
            return "WAIT"

        if self._ui_btn("scenario_choice") is not None:
            src = self._click_node(hwnd, client_size, "scenario_choice", _SCENARIO_CHOICE_PT)
            if src is None:
                return "WAIT"
            self.logger.status(
                f"[MainQuest #{self.run_num}] [{src}] Scenario -> selecting dialogue choice"
            )
            return "Scenario -> choice"

        if not self._scenario_skip_toggled:
            if self._ui_btn("scenario_skip") is not None:
                src = self._click_node(hwnd, client_size, "scenario_skip", _SCENARIO_SKIP_PT)
                if src is None:
                    return "WAIT"
                self._scenario_skip_toggled = True
                self._scenario_skip_at = now
                self.logger.status(
                    f"[MainQuest #{self.run_num}] [{src}] Scenario -> toggled Skip ON"
                )
                return "Scenario -> toggle skip"
            if self._ui_btn("scenario_menu") is not None:
                src = self._click_node(hwnd, client_size, "scenario_menu", _SCENARIO_MENU_PT)
                if src is None:
                    return "WAIT"
                self.logger.status(
                    f"[MainQuest #{self.run_num}] [{src}] Scenario -> opening Menu"
                )
                return "Scenario -> menu"

        if (
            self._scenario_skip_toggled
            and not self._scenario_skip_retried
            and self._scenario_skip_at is not None
            and (now - self._scenario_skip_at) > _SCENARIO_SKIP_RETRY_SEC
        ):
            self._scenario_skip_toggled = False
            self._scenario_skip_at = None
            self._scenario_skip_retried = True
            self.logger.debug(
                f"[MainQuest #{self.run_num}] Scenario fast-forward timed out (>8s) -> resetting skip toggle once"
            )

        return "WAIT"

    @staticmethod
    def _unplayable_reason(mq_state: dict[str, Any]) -> str:
        if mq_state.get("is_cleared_all"):
            return "all stages cleared"
        if mq_state.get("next_node_kind") == "maze_gate":
            return f"blocked at Maze gate ({mq_state.get('next_node_name') or 'Maze'})"
        if mq_state.get("is_locked_by_previous"):
            return "locked by prerequisite stage"
        if mq_state.get("is_open") is False:
            return "stage not open yet"
        return f"not playable (kind={mq_state.get('next_node_kind')!r})"

    def _handle_main_quest(
        self,
        now: float,
        hwnd: int,
        client_size: tuple[int, int],
        get_frame: Callable[[], tuple[Image.Image | None, np.ndarray | None]],
    ) -> str:
        self._scenario_skip_toggled = False
        self._scenario_skip_at = None
        self._scenario_skip_retried = False
        self._scenario_wait_logged = False

        # MemoryDB pre-check (check each difficulty in queue without wasting clicks)
        for _ in range(len(self._diff_queue)):
            mq_state = self._main_quest_state(self.active_difficulty)
            if mq_state is None:
                break
            stage_name = str(mq_state.get("next_node_name") or "").strip()
            next_seq = mq_state.get("next_sequence")
            if stage_name:
                self.current_stage_label = stage_name
            elif _is_real_int(next_seq):
                self.current_stage_label = f"Seq {next_seq}"

            if mq_state.get("playable") is False:
                reason = self._unplayable_reason(mq_state)
                prev_diff = self.active_difficulty
                if self._advance_difficulty_or_stop():
                    self.logger.status(
                        f"[MainQuest #{self.run_num}] [MemoryDB] {prev_diff.title()} {reason} "
                        f"-> switching to {self.active_difficulty.title()}"
                    )
                    continue
                self.logger.status(
                    f"[MainQuest #{self.run_num}] [MemoryDB] {prev_diff.title()} {reason} "
                    "-> stopping cleanly"
                )
                self.stopped = True
                return "STOP"
            break

        live_diff = (
            self._tick_ui_match.metadata.get("main_quest_difficulty")
            if self._tick_ui_match is not None
            else None
        )
        if live_diff is None:
            if self._diff_swap_started_at is None:
                self._diff_swap_started_at = now
            elif (now - self._diff_swap_started_at) > _MID_SWAP_STALL_SEC:
                stall_img, _ = get_frame()
                if self._check_stall(now, stall_img, "difficulty_swap"):
                    return "STOP"
            return "WAIT"

        self._diff_swap_started_at = None

        if live_diff != self.active_difficulty:
            if self._diff_toggle_clicks >= _MAX_DIFFICULTY_TOGGLE_CLICKS:
                prev_diff = self.active_difficulty
                self.logger.status(
                    f"[MainQuest #{self.run_num}] Difficulty toggle locked for {prev_diff.title()}"
                )
                if self._advance_difficulty_or_stop():
                    return "MainQuest -> advance difficulty"
                self.stopped = True
                return "STOP"

            src = self._click_node(
                hwnd, client_size, "main_quest_difficulty", _MAIN_QUEST_DIFFICULTY_PT
            )
            if src is None:
                return "WAIT"
            self._diff_toggle_clicks += 1
            self._missing_start_ticks = 0
            self.logger.status(
                f"[MainQuest #{self.run_num}] [{src}] Switching difficulty "
                f"{live_diff} -> {self.active_difficulty}"
            )
            return f"MainQuest -> switch difficulty ({self.active_difficulty})"

        self._diff_toggle_clicks = 0

        if self._ui_btn("main_quest_start") is None:
            self._missing_start_ticks += 1
            if self._missing_start_ticks >= _MAX_MISSING_START_TICKS:
                prev_diff = self.active_difficulty
                if self._advance_difficulty_or_stop():
                    self.logger.status(
                        f"[MainQuest #{self.run_num}] MainQuestStandby absent on {prev_diff.title()} "
                        f"-> switching to {self.active_difficulty.title()}"
                    )
                    return "MainQuest -> advance difficulty"
                self.logger.status(
                    f"[MainQuest #{self.run_num}] MainQuestStandby absent on {prev_diff.title()} "
                    "-> stopping cleanly"
                )
                self.stopped = True
                return "STOP"
            return "WAIT"

        self._missing_start_ticks = 0
        src = self._click_node(
            hwnd, client_size, "main_quest_start", _MAIN_QUEST_START_PT
        )
        if src is None:
            return "WAIT"
        self._auto_form_done = False
        self._empty_team_auto_pending = False
        self._combat_skip_clicks = 0
        self._combat_skip_log_count = 0
        self._last_skip_click_at = None
        action_kind = (
            self._tick_ui_match.metadata.get("main_quest_action", "start_quest")
            if self._tick_ui_match is not None
            else "start_quest"
        )
        stage_note = f" ({self.current_stage_label})" if self.current_stage_label else ""
        self.logger.status(
            f"[MainQuest #{self.run_num}] [{src}] {self.active_difficulty.title()}{stage_note} "
            f"-> {action_kind}"
        )
        return "MainQuest -> start"

    def _handle_quest_prep(
        self,
        bgr: np.ndarray | None,
        hwnd: int,
        client_size: tuple[int, int],
        *,
        get_bgr: Callable[[], np.ndarray | None] | None = None,
    ) -> str:
        def _resolve_bgr() -> np.ndarray | None:
            nonlocal bgr
            if bgr is None and get_bgr is not None:
                bgr = get_bgr()
            return bgr

        if self._tick_ui_match is None:
            frame_bgr = _resolve_bgr()
            if frame_bgr is not None:
                feat_title = self.ocr.read_text(
                    crop_canonical(frame_bgr, SIM_FEATURE_UNLOCKED_TITLE_BOX)
                ).lower()
                if "feature unlocked" in feat_title:
                    src = self._click_node(
                        hwnd, client_size, "popup_close", SIM_FEATURE_UNLOCKED_CLOSE_PT
                    )
                    if src is None:
                        return "WAIT"
                    self.logger.status(
                        f"[MainQuest #{self.run_num}] [{src}] Closing Feature Unlocked modal"
                    )
                    return "Quest Prep -> close Feature Unlocked"

        ui_auto_form_open = (
            self._ui_btn("auto_attack") is not None
            or self._ui_btn("auto_defense") is not None
            or self._ui_btn("auto_balance") is not None
            or self._ui_btn("auto_cancel") is not None
        )
        is_auto_form_open = ui_auto_form_open
        if not is_auto_form_open and self._tick_ui_match is None:
            frame_bgr = _resolve_bgr()
            if frame_bgr is not None:
                auto_title = self.ocr.read_text(
                    crop_canonical(frame_bgr, SIM_AUTO_FORM_TITLE_BOX)
                ).lower()
                is_auto_form_open = (
                    "auto-formation" in auto_title or "auto formation" in auto_title
                )

        if is_auto_form_open:
            choice = self.cfg.main_quest.auto_formation
            if choice not in _AUTO_FORMATION_POINTS and self._empty_team_auto_pending:
                choice = "balance"
            if choice in _AUTO_FORMATION_POINTS:
                frame_bgr = _resolve_bgr()
                if frame_bgr is not None:
                    mem_crop = crop_canonical(frame_bgr, SIM_AUTO_FORM_MEMORY_BOX)
                    dark_frac = float(
                        (
                            (mem_crop[:, :, 0] < 200)
                            & (mem_crop[:, :, 1] < 200)
                            & (mem_crop[:, :, 2] < 200)
                        ).mean()
                    )
                    is_checked = dark_frac >= 0.03
                    if is_checked != self.cfg.main_quest.equip_memory:
                        src = self._click_node(
                            hwnd, client_size, "auto_memory_checkbox", SIM_AUTO_FORM_MEMORY_PT
                        )
                        if src is None:
                            return "WAIT"
                        self.logger.status(
                            f"[MainQuest #{self.run_num}] [{src}] "
                            f"Toggling Equip Memory -> {self.cfg.main_quest.equip_memory}"
                        )
                        return "Auto-formation -> toggle Equip Memory"
                src = self._click_node(
                    hwnd, client_size, f"auto_{choice}", _AUTO_FORMATION_POINTS[choice]
                )
                if src is None:
                    return "WAIT"
                self._auto_form_done = True
                self._empty_team_auto_pending = False
                self.logger.status(
                    f"[MainQuest #{self.run_num}] [{src}] Auto-formation -> {choice}"
                )
                return f"Auto-formation -> {choice}"

            src = self._click_node(hwnd, client_size, "auto_cancel", SIM_AUTO_FORM_CANCEL_PT)
            if src is None:
                return "WAIT"
            self.logger.status(
                f"[MainQuest #{self.run_num}] [{src}] Auto-formation -> Cancel"
            )
            return "Auto-formation -> Cancel"

        if self._tick_ui_match is not None and self._ui_btn("sim_deploy") is not None:
            is_empty_team = False
        elif self._tick_ui_match is not None and self._ui_btn("sim_auto") is not None:
            is_empty_team = True
        else:
            frame_bgr = _resolve_bgr()
            if frame_bgr is None:
                return "WAIT"
            deploy_color = classify_button_color(frame_bgr, SIM_READY_BTN_BOX)
            is_empty_team = deploy_color != "pink"

        if (
            self.cfg.main_quest.auto_formation != "none" or is_empty_team
        ) and not self._auto_form_done:
            if is_empty_team and self.cfg.main_quest.auto_formation == "none":
                self._empty_team_auto_pending = True
            src = self._click_node(hwnd, client_size, "sim_auto", SIM_PREP_AUTO_PT)
            if src is None:
                return "WAIT"
            msg = (
                "Empty team detected -> opening Auto-formation (balance)"
                if self._empty_team_auto_pending
                else "Opening Auto-formation"
            )
            self.logger.status(f"[MainQuest #{self.run_num}] [{src}] {msg}")
            return "Quest Prep -> Auto"

        self._enforce_battle_pacing()
        src = self._click_node(hwnd, client_size, "sim_deploy", SIM_PREP_DEPLOY_PT)
        if src is None:
            return "WAIT"
        self._last_battle_at = self._monotonic()
        self.logger.status(f"[MainQuest #{self.run_num}] [{src}] Clicking Deploy")
        return "Quest Prep -> Deploy"

    def _handle_combat(
        self,
        bgr: np.ndarray | None,
        hwnd: int,
        client_size: tuple[int, int],
        now: float,
        *,
        get_bgr: Callable[[], np.ndarray | None] | None = None,
    ) -> str:
        if not self.cfg.main_quest.auto_skip_combat:
            if not self._combat_wait_logged:
                self._combat_wait_logged = True
                self.logger.status(
                    f"[MainQuest #{self.run_num}] Combat in progress (auto_skip_combat=False)"
                )
            return "WAIT"

        if isinstance(self._tick_live_state, dict):
            raw_outcome = self._tick_live_state.get("last_battle_outcome")
            if str(raw_outcome or "").strip():
                self._combat_skip_log_count = 0
                if not self._combat_wait_logged:
                    self._combat_wait_logged = True
                    self.logger.debug(
                        f"[MainQuest #{self.run_num}] Combat ended (outcome={raw_outcome!r}) -> waiting for result overlay"
                    )
                return "WAIT"

        can_bridge_skip = getattr(self.cfg.window, "bypass_skip_lock", False) and hasattr(
            self.input_ctrl, "trigger_battle_skip"
        )
        bridge_retry = min(float(self.cfg.combat.skip_retry_sec), 0.35)
        if can_bridge_skip and (
            self._last_skip_click_at is None
            or (now - self._last_skip_click_at) >= bridge_retry
        ):
            try:
                res = self.input_ctrl.trigger_battle_skip()
                if isinstance(res, dict) and res.get("skipped"):
                    self._last_skip_click_at = now
                    self._combat_wait_logged = False
                    self._combat_skip_log_count += 1
                    prefix = f"MainQuest #{self.run_num}"
                    log_combat_skip_attempt(
                        self.logger,
                        self._combat_skip_log_count,
                        prefix,
                        f"[{prefix}] [MemoryDB] Combat -> skipped via Direct Bridge",
                    )
                    return "Combat -> SKIP"
            except Exception as exc:
                self.logger.debug(
                    f"[MainQuest #{self.run_num}] Direct Bridge battle skip failed: {exc}"
                )

        if (
            self._last_skip_click_at is not None
            and (now - self._last_skip_click_at) < self.cfg.combat.skip_retry_sec
        ):
            return "WAIT"

        ui_skip_pt = self._ui_btn("skip")
        skip_visible = ui_skip_pt is not None
        if not skip_visible:
            frame_bgr = bgr if bgr is not None else (get_bgr() if get_bgr is not None else None)
            skip_visible = frame_bgr is not None and has_skip_button(frame_bgr)
        if skip_visible:
            src = self._click_node(hwnd, client_size, "skip", COMBAT_SKIP_BOX.center)
            if src is None:
                return "WAIT"
            self._last_skip_click_at = now
            self._combat_wait_logged = False
            self._combat_skip_log_count += 1
            prefix = f"MainQuest #{self.run_num}"
            log_combat_skip_attempt(
                self.logger,
                self._combat_skip_log_count,
                prefix,
                f"[{prefix}] [{src}] Combat -> clicking SKIP",
            )
            return "Combat -> SKIP"

        if not self._combat_wait_logged:
            self._combat_wait_logged = True
            self.logger.debug(f"[MainQuest #{self.run_num}] Combat waiting for SKIP")
        return "WAIT"

    def _handle_victory(self, hwnd: int, client_size: tuple[int, int]) -> str:
        src = self._click_node(hwnd, client_size, "next", _NEXT_CTA_PT)
        if src is None:
            return "WAIT"
        self._last_skip_click_at = None
        self._combat_skip_log_count = 0
        self._last_battle_at = self._monotonic()
        self._defeat_count = 0
        self._auto_form_done = False
        self._empty_team_auto_pending = False
        self.completed_runs += 1
        self.run_num += 1
        self.logger.status(
            f"[MainQuest #{self.run_num - 1}] [{src}] VICTORY -> clicking Next"
        )
        if self.cfg.runner.max_runs > 0 and self.completed_runs >= self.cfg.runner.max_runs:
            self.logger.status(
                f"Reached max_runs={self.cfg.runner.max_runs} -> stopping cleanly"
            )
            self.stopped = True
        return "Victory -> Next"

    def _handle_defeat(self, hwnd: int, client_size: tuple[int, int]) -> str:
        self._last_skip_click_at = None
        self._combat_skip_log_count = 0
        if self._defeat_count >= self.cfg.main_quest.max_defeat_retries:
            src = self._click_node(hwnd, client_size, "result_home", _RESULT_HOME_PT)
            if src is None:
                return "WAIT"
            prev_diff = self.active_difficulty
            if self._advance_difficulty_or_stop():
                self.logger.status(
                    f"[MainQuest #{self.run_num}] [{src}] DEFEAT limit reached on {prev_diff.title()} "
                    f"({self.cfg.main_quest.max_defeat_retries} retries) -> returning Home & switching to {self.active_difficulty.title()}"
                )
                return "Defeat -> Home (switch difficulty)"
            self.logger.status(
                f"[MainQuest #{self.run_num}] [{src}] DEFEAT limit reached on {prev_diff.title()} "
                f"({self.cfg.main_quest.max_defeat_retries} retries) -> returning Home & stopping cleanly"
            )
            self.stopped = True
            return "STOP"

        retry_key = "result_retry" if self._ui_btn("result_retry") is not None else "next"
        src = self._click_node(hwnd, client_size, retry_key, _NEXT_CTA_PT)
        if src is None:
            return "WAIT"
        self._defeat_count += 1
        self.logger.status(
            f"[MainQuest #{self.run_num}] [{src}] "
            f"DEFEAT ({self._defeat_count}/{self.cfg.main_quest.max_defeat_retries}) -> retrying"
        )
        return "Defeat -> retry"

    def _delegate_to_navigator(
        self,
        location: ResolvedLocation,
        hwnd: int,
        client_size: tuple[int, int],
        get_frame: Callable[[], tuple[Image.Image | None, np.ndarray | None]],
    ) -> str | None:
        nav_res = self._navigator.step_toward(
            self.ENTRY_NODES, location, hwnd, client_size
        )
        if nav_res.status == NavStatus.BLOCKED_IN_ACTIVE_RUN:
            self.logger.status(
                f"[MainQuest #{self.run_num} | Nav] Blocked in active run "
                f"(node={location.node_id!r}, state={location.screen_state.value}) -> stopping cleanly"
            )
            self.aborted = True
            self.stopped = True
            return "STOP"
        if nav_res.status == NavStatus.STEPPED:
            self.logger.status(f"[MainQuest #{self.run_num} | Nav] {nav_res.action}")
            return f"Nav -> {nav_res.action}"
        if nav_res.status == NavStatus.WAIT:
            return "WAIT"
        if nav_res.status == NavStatus.STUCK:
            stall_img, _ = get_frame()
            if stall_img is not None:
                stall_path = self.logger.save_stall_frame(stall_img, "main_quest_nav_stuck")
                self.logger.status(
                    f"[MainQuest #{self.run_num} | Nav] Stuck ({nav_res.action}, saved {stall_path.name}) -> stopping"
                )
            else:
                self.logger.status(
                    f"[MainQuest #{self.run_num} | Nav] Stuck ({nav_res.action}) -> stopping"
                )
            self.aborted = True
            self.stopped = True
            return "STOP"
        return None

    def step_once(self) -> str:
        """Execute a single Bridge-first (or lazy capture -> classify) -> act cycle."""
        self._stall_checked_this_tick = False
        if self.stopped:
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

        self._fetch_bridge_state_and_ui()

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

        def _ensure_bgr() -> np.ndarray | None:
            _, frame_bgr = _ensure_frame()
            return frame_bgr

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
            active_hdr = (
                "UI Modal"
                if self._tick_ui_match.state == ScreenState.PROMO_POPUP
                else str((self._tick_ui_payload or {}).get("active_screen") or "UI Graph")
            )
            obs = ScreenObservation(
                state=self._tick_ui_match.state,
                area=None,
                progress=None,
                ore=None,
                header_text=active_hdr,
                node_id=self._tick_ui_match.node_id,
            )
        else:
            cap_img, cap_bgr = _ensure_frame()
            if cap_img is None or cap_bgr is None:
                if self._check_stall(now, None, "capture_failed"):
                    return "STOP"
                return "WAIT"
            obs = classify_screen(cap_bgr, self.ocr, prev_bgr=self._prev_bgr)
            obs = self._apply_bridge_overrides(obs)
            if obs.state == ScreenState.UNKNOWN and self._tick_ui_payload is not None:
                pre_loc = self._nav_graph.resolve_location(
                    self._tick_ui_payload,
                    self._tick_live_state,
                    ui_match=self._tick_ui_match,
                )
                if pre_loc.node_id is not None and pre_loc.screen_state != ScreenState.UNKNOWN:
                    obs = ScreenObservation(
                        state=pre_loc.screen_state,
                        area=obs.area,
                        progress=obs.progress,
                        ore=obs.ore,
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
                    f"[MainQuest #{self.run_num}] UNKNOWN screen (header={obs.header_text!r}) -> waiting"
                )
            return "WAIT"

        self._unknown_wait_logged = False
        if obs.state != ScreenState.COMBAT:
            self._combat_wait_logged = False
            self._combat_skip_clicks = 0
            self._combat_skip_log_count = 0

        location = self._nav_graph.resolve_location(
            self._tick_ui_payload,
            self._tick_live_state,
            obs,
            ui_match=self._tick_ui_match,
        )
        panel_label = location.node_id or obs.state.value
        self._update_panel(panel_label)

        action_result: str
        if obs.state == ScreenState.TITLE_SCREEN:
            action_result = self._handle_title_screen(obs, info.hwnd, client_size)
        elif obs.state == ScreenState.PROMO_POPUP:
            action_result = self._handle_promo(obs, info.hwnd, client_size)
        elif location.node_id == "Scenario":
            action_result = self._handle_scenario(now, info.hwnd, client_size)
        elif location.node_id == "MainQuest":
            action_result = self._handle_main_quest(
                now, info.hwnd, client_size, _ensure_frame
            )
        elif obs.state == ScreenState.QUEST_PREP:
            action_result = self._handle_quest_prep(
                bgr, info.hwnd, client_size, get_bgr=_ensure_bgr
            )
        elif obs.state == ScreenState.COMBAT:
            action_result = self._handle_combat(
                bgr, info.hwnd, client_size, now, get_bgr=_ensure_bgr
            )
        elif obs.state == ScreenState.VICTORY:
            action_result = self._handle_victory(info.hwnd, client_size)
        elif obs.state == ScreenState.DEFEAT:
            action_result = self._handle_defeat(info.hwnd, client_size)
        else:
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

        if not self._stall_checked_this_tick:
            self.unknown_since = None
        if obs.state == ScreenState.COMBAT and action_result == "Combat -> SKIP":
            self._combat_skip_clicks += 1
            if self._combat_skip_clicks >= _MAX_COMBAT_SKIP_CLICKS:
                stall_img, _ = _ensure_frame()
                if stall_img is not None:
                    stall_path = self.logger.save_stall_frame(
                        stall_img, "main_quest_stuck_combat"
                    )
                    self.logger.status(
                        f"[MainQuest #{self.run_num}] Stuck clicking Combat SKIP "
                        f"{self._combat_skip_clicks}x (saved {stall_path.name}) -> stopping"
                    )
                else:
                    self.logger.status(
                        f"[MainQuest #{self.run_num}] Stuck clicking Combat SKIP "
                        f"{self._combat_skip_clicks}x -> stopping"
                    )
                self.aborted = True
                self.stopped = True
                return "STOP"

        if action_result in ("WAIT", "STOP", "PAUSED") or obs.state == ScreenState.COMBAT:
            self._last_action_key = None
            self._same_action_count = 0
            return action_result

        key = (panel_label, action_result)
        if key == self._last_action_key:
            self._same_action_count += 1
        else:
            self._last_action_key = key
            self._same_action_count = 1

        if self._same_action_count >= _STUCK_REPEAT_LIMIT:
            stall_img, _ = _ensure_frame()
            if stall_img is not None:
                stall_path = self.logger.save_stall_frame(
                    stall_img, f"main_quest_stuck_{panel_label.lower()}"
                )
                self.logger.status(
                    f"[MainQuest #{self.run_num}] Stuck repeating {panel_label} ({action_result}) "
                    f"{_STUCK_REPEAT_LIMIT}x (saved {stall_path.name}) -> stopping"
                )
            else:
                self.logger.status(
                    f"[MainQuest #{self.run_num}] Stuck repeating {panel_label} ({action_result}) "
                    f"{_STUCK_REPEAT_LIMIT}x -> stopping"
                )
            self.aborted = True
            self.stopped = True
            return "STOP"

        return action_result

    def run(self, *, max_steps: int | None = None) -> int:
        """Run the Main Quest FSM until stopped, `max_runs`, or `max_steps` is reached."""
        steps = 0
        try:
            while not self.stopped:
                if (
                    self.cfg.runner.max_runs > 0
                    and self.completed_runs >= self.cfg.runner.max_runs
                ):
                    self.logger.status(
                        f"Reached max_runs={self.cfg.runner.max_runs} -> stopping cleanly"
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
        return self.completed_runs
