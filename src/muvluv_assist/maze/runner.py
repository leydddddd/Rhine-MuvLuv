"""Maze Dive finite state machine runner, hotkeys, and watchdog/stall recovery."""

from __future__ import annotations

from collections.abc import Callable
import ctypes
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from muvluv_assist.nav import ResolvedLocation

import numpy as np

from muvluv_assist.config import AppConfig, EventConfig
from muvluv_assist.logging_setup import AssistLogger
from muvluv_assist.maze.policies import (
    choose_event_action,
    choose_event_option_from_decision,
    choose_relic_card,
    choose_route_node,
    choose_route_option_from_memory,
    choose_shop_action,
    choose_support_action,
    detect_route_nodes,
    read_lowest_squad_hp,
)
from muvluv_assist.maze.states import ScreenObservation, ScreenState, classify_screen
from muvluv_assist.maze.tuneup import (
    TuneUpSpender,
    _canonical_tab_name,
    _detect_active_tab,
    _match_card_rule,
)
from muvluv_assist.maze.tuneup_tracker import TuneUpTracker
from muvluv_assist.maze.ui_graph import UiNodeMatch, resolve_ui_graph
from muvluv_assist.vision.matcher import (
    classify_button_color,
    has_pink_cta_bottom_right,
    has_skip_button,
)
from muvluv_assist.vision.ocr import OcrEngine
from muvluv_assist.vision.roi import (
    BOTTOM_NAV_QUEST_PT,
    CANONICAL_SIZE,
    COMBAT_SKIP_BOX,
    EVENT_CHOICE_BOXES,
    LOBBY_ARROW_LEFT_PT,
    LOBBY_ARROW_RIGHT_PT,
    LOBBY_PREPARE_PT,
    MAZE_SUSPEND_BTN_PT,
    PREP_EXPLORE_PT,
    PROMO_CLOSE_X,
    PROMO_OK_CENTER,
    QUEST_MAZE_DIVE_PT,
    ROUTE_SELECT_BTN_PT,
    SUPPORT_LEAVE_PT,
    TUNEUP_DONE_PT,
    TUNEUP_EXIT_CONFIRM_BODY_BOX,
    TUNEUP_EXIT_CONFIRM_OK_PT,
    crop_canonical,
    pil_to_bgr,
)
from muvluv_assist.win32.input import DryRunInputController, InputController
from muvluv_assist.win32.window import GameWindowController

_NEXT_CTA_PT: tuple[int, int] = (1720, 935)
_TITLE_TOUCH_PT: tuple[int, int] = (960, 870)
_SIGNIN_CLOSE_PT: tuple[int, int] = (960, 760)
_MAZE_MODE_NORMAL_PT: tuple[int, int] = (720, 500)
_MAX_COMBAT_SKIP_CLICKS = 20

_NON_MAZE_BACKOUT_STATES = frozenset(
    {
        ScreenState.EXTRACURRICULAR,
        ScreenState.IDLE_ACTIVITY,
        ScreenState.EXERCISES,
        ScreenState.SIM_STAGE,
        ScreenState.SIM_HUB,
    }
)

_ACTIVE_MAZE_PHASE_MAP: dict[str, ScreenState] = {
    "RouteSelection": ScreenState.SELECT_ROUTE,
    "Battle": ScreenState.COMBAT,
    "RelicSelection": ScreenState.SELECT_RELIC,
    "ItemSelection": ScreenState.SELECT_RELIC,
    "Shop": ScreenState.SHOP,
    "Workshop": ScreenState.SHOP,
    "EncounterDecision": ScreenState.EVENT,
    "EncounterOutcome": ScreenState.EVENT,
    "SearchResults": ScreenState.SEARCH_RESULTS,
    "TuneUp": ScreenState.TUNE_UP,
    "PartyFormation": ScreenState.QUEST_PREP,
}

_NAMED_VK_MAP: dict[str, int] = {
    "ESC": 0x1B,
    "ESCAPE": 0x1B,
    "PAUSE": 0x13,
    "SPACE": 0x20,
    "END": 0x23,
    "HOME": 0x24,
}


def log_combat_skip_attempt(
    logger: AssistLogger,
    count: int,
    prefix: str,
    msg: str,
) -> None:
    """Log the 1st combat skip at status, repeats at debug, and every 10th at warning."""
    if count <= 1:
        logger.status(msg)
        return
    logger.debug(msg)
    if count % 10 == 0:
        logger.warning(
            f"[{prefix}] Combat still active after {count} consecutive skip attempts"
        )


def resolve_hotkey_vk(name: str) -> int:
    """Resolve a configured hotkey string (e.g. `'F8'`, `'F9'`) to its Win32 VK code."""
    cleaned = name.strip().upper()
    if not cleaned:
        raise ValueError("Hotkey name must be non-empty")
    if cleaned in _NAMED_VK_MAP:
        return _NAMED_VK_MAP[cleaned]
    if cleaned.startswith("F") and cleaned[1:].isdigit():
        fn_num = int(cleaned[1:])
        if 1 <= fn_num <= 24:
            return 0x70 + (fn_num - 1)
    if cleaned.startswith("0X"):
        return int(cleaned, 16)
    if len(cleaned) == 1 and cleaned.isalnum():
        return ord(cleaned)
    raise ValueError(f"Unsupported hotkey name: {name!r}")


def make_win32_hotkey_checker(user32: Any | None = None) -> Callable[[int], bool]:
    """Return a callable polling `user32.GetAsyncKeyState(vk)` high-order key-down bit `0x8000`."""
    if user32 is None:
        if os.name != "nt":
            return lambda _vk: False
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        user32.GetAsyncKeyState.argtypes = [ctypes.c_int]
        user32.GetAsyncKeyState.restype = ctypes.c_short

    def _is_key_down(vk: int) -> bool:
        return bool(int(user32.GetAsyncKeyState(int(vk))) & 0x8000)

    return _is_key_down


class MazeRunner:
    """Drives the end-to-end Maze Dive FSM loop with pause/stop hotkeys and stall dumps."""

    ENTRY_NODES: frozenset[str] = frozenset({"MazeTop"})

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
        tuneup_spender: TuneUpSpender | None = None,
        max_area_adjust_steps: int = 25,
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
        from muvluv_assist.nav import (
            ActionCycleDetector,
            NavigationGraph,
            ScreenNavigator,
        )

        self._nav_graph = NavigationGraph.load_default()
        self._navigator = ScreenNavigator(self._nav_graph, input_ctrl, logger)
        if tuneup_spender is not None:
            self.tuneup_spender = tuneup_spender
        else:
            tracker = (
                TuneUpTracker.load(Path(cfg.tune_up.tracker_path))
                if cfg.tune_up.use_tracker
                else None
            )
            self.tuneup_spender = TuneUpSpender(
                cfg.tune_up, ocr, input_ctrl, logger, sleep_fn=sleep_fn, tracker=tracker
            )
        self._pause_vk = resolve_hotkey_vk(cfg.runner.pause_hotkey)
        self._stop_vk = resolve_hotkey_vk(cfg.runner.stop_hotkey)
        self._max_area_adjust_steps = max(1, int(max_area_adjust_steps))

        self.run_num: int = 1
        self.completed_runs: int = 0
        self.current_area: int | None = None
        self.current_progress: str | None = None
        self.current_ore: int | None = None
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
        self._area_source: str = "OCR"
        self._ore_source: str = "OCR"
        self._relic_names_by_id: dict[int, str] | None = None
        self._last_min_hp_pct: int | None = None
        self._run_completion_pending: bool = False
        self._tuneup_done_for_run: bool = False
        self._tuneup_fail_count: int = 0
        self._run_battles_won: int = 0
        self._in_battle_this_step: bool = False
        self._pending_give_up_confirm: bool = False
        self._area_adjust_steps: int = 0
        self._combat_wait_logged: bool = False
        self._combat_skip_clicks: int = 0
        self._combat_skip_log_count: int = 0
        self._unknown_wait_logged: bool = False
        self._window_missing_logged: bool = False
        self._capture_failed_logged: bool = False
        self._empty_route_polls: int = 0
        self._empty_route_retries: int = 0
        self._cycle_detector = ActionCycleDetector(repeat_limit=25, cycle_pairs=12)
        self._progression_target_area: int | None = (
            cfg.start_area.target_area
            if cfg.start_area.mode == "progression" and cfg.start_area.target_area > 0
            else None
        )

    def _area_str(self) -> str:
        return f"{self.current_area:03d}" if self.current_area is not None else "???"

    def _prog_str(self) -> str:
        return self.current_progress or "?/?"

    def _ore_str(self) -> str:
        return str(self.current_ore) if self.current_ore is not None else "?"

    def _is_dry_run(self) -> bool:
        return bool(self.cfg.window.dry_run or isinstance(self.input_ctrl, DryRunInputController))

    def _check_rising_edge(self, vk: int) -> bool:
        is_down = bool(self._hotkey_checker(vk))
        was_down = self._prev_key_down.get(vk, False)
        self._prev_key_down[vk] = is_down
        return is_down and not was_down

    def _poll_hotkeys(self) -> None:
        if self._check_rising_edge(self._stop_vk):
            self.stopped = True
            self.logger.status(
                f"[Run #{self.run_num}] Stop hotkey ({self.cfg.runner.stop_hotkey}) pressed -> stopping cleanly"
            )
            return
        if self._check_rising_edge(self._pause_vk):
            self.paused = not self.paused
            self.unknown_since = None
            verb = "Paused" if self.paused else "Resumed"
            self.logger.status(
                f"[Run #{self.run_num}] {verb} via {self.cfg.runner.pause_hotkey}"
            )

    def _update_panel(self, state_label: str) -> None:
        self.logger.update_panel(
            run_num=self.run_num,
            area=self._area_str(),
            progress=self._prog_str(),
            ore=self._ore_str(),
            state=state_label,
            paused=self.paused,
        )

    def _click(
        self,
        hwnd: int,
        canonical_xy: tuple[int, int],
        client_size: tuple[int, int],
    ) -> bool:
        try:
            clicked = self.input_ctrl.click_client(hwnd, canonical_xy, client_size)
        except OSError as exc:
            self.logger.debug(
                f"[Run #{self.run_num}] Transient input error at {canonical_xy} ({exc}) -> retrying"
            )
            return False
        if not clicked:
            self.logger.debug(
                f"[Run #{self.run_num}] Click at {canonical_xy} suppressed by cooldown"
            )
        return clicked

    def _click_ui_key(
        self,
        hwnd: int,
        key: str,
        fallback_canonical_xy: tuple[int, int],
        client_size: tuple[int, int],
    ) -> tuple[bool, str]:
        ui_match = self._tick_ui_match
        ui_pt = ui_match.buttons.get(key) if ui_match is not None else None
        btn_path = ui_match.button_paths.get(key) if ui_match is not None else None
        fallback_pt = ui_pt or fallback_canonical_xy

        if btn_path and hasattr(self.input_ctrl, "click_button"):
            try:
                clicked = bool(
                    self.input_ctrl.click_button(btn_path, fallback_pt, client_size)
                )
                return clicked, "UI"
            except OSError as exc:
                self.logger.debug(
                    f"[Run #{self.run_num}] Transient button click error for {btn_path!r} ({exc}) -> retrying"
                )
                return False, "UI"

        src = "UI" if ui_pt is not None else "OCR"
        return self._click(hwnd, fallback_pt, client_size), src

    def _check_stall(self, now: float, rgb_img: Any | None, tag: str) -> bool:
        self._stall_checked_this_tick = True
        if self.unknown_since is None:
            self.unknown_since = now
            return False
        elapsed = now - self.unknown_since
        if elapsed < self.cfg.runner.stall_timeout_sec:
            return False

        if rgb_img is not None:
            stall_path = self.logger.save_stall_frame(rgb_img, tag)
            note = f"saved {stall_path.name}"
        else:
            note = "no frame available"
        self.logger.status(
            f"[Run #{self.run_num}] Stalled on {tag.upper()} for {elapsed:.1f}s ({note}) -> stopping"
        )
        self.aborted = True
        self.stopped = True
        return True

    def _update_context_from_obs(self, obs: ScreenObservation) -> None:
        if obs.area is not None:
            self.current_area = obs.area
            tracker = getattr(self.tuneup_spender, "tracker", None)
            if tracker is not None:
                tracker.on_area_seen(obs.area)
        if obs.progress is not None:
            self.current_progress = obs.progress
        if obs.ore is not None:
            self.current_ore = obs.ore

    def _reset_auto_give_up_state(self) -> None:
        self._run_battles_won = 0
        self._in_battle_this_step = False
        self._pending_give_up_confirm = False

    def _handle_promo(
        self,
        obs: ScreenObservation,
        hwnd: int,
        client_size: tuple[int, int],
    ) -> str:
        if self._pending_give_up_confirm:
            ui_match = self._tick_ui_match
            if ui_match is not None and "modal_ok" in ui_match.buttons:
                clicked, btn_src = self._click_ui_key(
                    hwnd, "modal_ok", PROMO_OK_CENTER, client_size
                )
                if not clicked:
                    return "WAIT"
                self.logger.status(
                    f"[Run #{self.run_num} | Area {self._area_str()}] [{btn_src}] Auto Give Up -> confirming modal OK"
                )
                return "Auto Give Up -> Confirm"
            if ui_match is not None:
                for raw_lbl in ("end dive", "ok", "yes", "confirm", "give up"):
                    if raw_lbl in ui_match.raw_by_text:
                        pt = ui_match.raw_by_text[raw_lbl]
                        if hasattr(self.input_ctrl, "click_button"):
                            try:
                                clicked = bool(
                                    self.input_ctrl.click_button("", pt, client_size, text=raw_lbl)
                                )
                            except OSError:
                                return "WAIT"
                        else:
                            clicked = self._click(hwnd, pt, client_size)
                        if not clicked:
                            return "WAIT"
                        self.logger.status(
                            f"[Run #{self.run_num} | Area {self._area_str()}] [UI] Auto Give Up -> confirming modal OK"
                        )
                        return "Auto Give Up -> Confirm"
                if (
                    "close_x" in ui_match.buttons
                    or "auto_cancel" in ui_match.buttons
                    or "cancel" in ui_match.raw_by_text
                    or "close" in ui_match.raw_by_text
                ):
                    return "WAIT"

        hdr_lower = obs.header_text.lower()
        ui_close_pt = (
            self._tick_ui_match.buttons.get("popup_close")
            if self._tick_ui_match is not None
            else None
        )
        use_ok_center = (
            "purchased" in hdr_lower
            or "level up" in hdr_lower
            or "achievements unlocked" in hdr_lower
            or "info" in hdr_lower
            or "ui modal" in hdr_lower
        )
        fallback_xy = PROMO_OK_CENTER if use_ok_center else PROMO_CLOSE_X
        clicked, btn_src = self._click_ui_key(hwnd, "popup_close", fallback_xy, client_size)
        btn_label = "OK" if (use_ok_center or ui_close_pt is not None) else "X"
        if not clicked:
            return "WAIT"
        self.logger.status(
            f"[Run #{self.run_num} | Promo] [{btn_src}] Dismissed {obs.header_text or 'popup'} -> clicked {btn_label}"
        )
        return f"Promo -> {btn_label}"

    def _finalize_pending_run(self, state_label: str) -> bool:
        """Complete a pending run upon returning to Lobby/Outside Maze; return True if max_runs reached."""
        if not self._run_completion_pending:
            return False
        self.completed_runs += 1
        self._run_completion_pending = False
        self._reset_auto_give_up_state()
        self._last_min_hp_pct = None
        self.current_progress = None
        self.logger.status(
            f"[Run #{self.run_num}] Run complete (total completed={self.completed_runs})"
        )
        if (
            self.cfg.start_area.mode == "progression"
            and self._progression_target_area is not None
        ):
            self._progression_target_area += 1
            self.logger.status(
                f"[Run #{self.run_num}] Progression -> next target Area {self._progression_target_area:03d}"
            )
        if (
            self.cfg.runner.max_runs > 0
            and self.completed_runs >= self.cfg.runner.max_runs
        ):
            self.logger.status(
                f"[Run #{self.run_num}] Reached max_runs={self.cfg.runner.max_runs} -> stopping cleanly"
            )
            self.stopped = True
            return True
        self.run_num += 1
        self._update_panel(state_label)
        return False

    def _handle_title_screen(
        self,
        obs: ScreenObservation,
        hwnd: int,
        client_size: tuple[int, int],
    ) -> str:
        if "failed" in obs.header_text.lower():
            if not self._click(hwnd, _SIGNIN_CLOSE_PT, client_size):
                return "WAIT"
            self.logger.status(f"[Run #{self.run_num} | Nav] Sign-in error modal -> clicking Close")
            return "Title -> Close sign-in error"

        if not self._click(hwnd, _TITLE_TOUCH_PT, client_size):
            return "WAIT"
        self.logger.status(f"[Run #{self.run_num} | Nav] Title Screen -> clicking Touch to Start")
        return "Title -> Touch to Start"

    def _handle_outside_maze(
        self,
        obs: ScreenObservation,
        hwnd: int,
        client_size: tuple[int, int],
    ) -> str:
        if self._finalize_pending_run(ScreenState.OUTSIDE_MAZE.value):
            return "STOP"

        if (
            self._tick_ui_match is not None and "maze_mode_normal" in self._tick_ui_match.buttons
        ) or "maze mode" in obs.header_text.lower():
            clicked, btn_src = self._click_ui_key(
                hwnd, "maze_mode_normal", _MAZE_MODE_NORMAL_PT, client_size
            )
            if not clicked:
                return "WAIT"
            self.logger.status(
                f"[Run #{self.run_num} | Nav] [{btn_src}] Maze Mode -> clicking NORMAL"
            )
            return "Nav -> Maze Mode NORMAL"

        if "quest" in obs.header_text.lower():
            raw_pt = (
                self._tick_ui_match.raw_by_text.get("maze dive")
                if self._tick_ui_match is not None
                else None
            )
            clicked, btn_src = self._click_ui_key(
                hwnd, "maze_dive", raw_pt or QUEST_MAZE_DIVE_PT, client_size
            )
            if not clicked:
                return "WAIT"
            self.logger.status(
                f"[Run #{self.run_num} | Nav] [{btn_src}] Quest hub -> clicking MAZE DIVE"
            )
            return "Nav -> MAZE DIVE"

        clicked, btn_src = self._click_ui_key(hwnd, "quest_tab", BOTTOM_NAV_QUEST_PT, client_size)
        if not clicked:
            return "WAIT"
        self.logger.status(
            f"[Run #{self.run_num} | Nav] [{btn_src}] Outside Maze ({obs.header_text or '?'}) -> clicking Quest tab"
        )
        return "Nav -> Quest tab"

    def _handle_lobby(
        self,
        obs: ScreenObservation,
        hwnd: int,
        client_size: tuple[int, int],
        now: float,
        rgb_img: Any = None,
        *,
        get_rgb: Callable[[], Any | None] | None = None,
    ) -> str:
        if self._finalize_pending_run(ScreenState.LOBBY.value):
            return "STOP"
        self._reset_auto_give_up_state()

        if self.cfg.start_area.mode in ("fixed", "progression"):
            if obs.area is None:
                stall_img = rgb_img
                if (
                    stall_img is None
                    and get_rgb is not None
                    and self.unknown_since is not None
                    and (now - self.unknown_since) >= self.cfg.runner.stall_timeout_sec
                ):
                    stall_img = get_rgb()
                if self._check_stall(now, stall_img, "lobby_area_unreadable"):
                    return "STOP"
                return "WAIT"
            if self.cfg.start_area.mode == "progression":
                if self._progression_target_area is None:
                    self._progression_target_area = obs.area
                target_area = self._progression_target_area
            else:
                target_area = self.cfg.start_area.target_area
            if obs.area != target_area:
                if self._area_adjust_steps >= self._max_area_adjust_steps:
                    stall_img = rgb_img if rgb_img is not None else (get_rgb() if get_rgb is not None else None)
                    if stall_img is not None:
                        stall_path = self.logger.save_stall_frame(stall_img, "area_adjust_exceeded")
                        note = f"saved {stall_path.name}"
                    else:
                        note = "no frame available"
                    self.logger.status(
                        f"[Run #{self.run_num} | Area {self._area_str()}] Start Area "
                        f"adjustment exceeded {self._max_area_adjust_steps} steps ({note}) -> stopping"
                    )
                    self.aborted = True
                    self.stopped = True
                    return "STOP"
                arrow_key = "arrow_right" if obs.area < target_area else "arrow_left"
                fallback_arrow = (
                    LOBBY_ARROW_RIGHT_PT if obs.area < target_area else LOBBY_ARROW_LEFT_PT
                )
                arrow_sym = ">" if obs.area < target_area else "<"
                clicked, btn_src = self._click_ui_key(
                    hwnd, arrow_key, fallback_arrow, client_size
                )
                if not clicked:
                    return "WAIT"
                self._area_adjust_steps += 1
                self.logger.status(
                    f"[Run #{self.run_num} | Area {obs.area:03d}] [{self._area_source}/{btn_src}] Start Area {obs.area:03d} "
                    f"!= target {target_area:03d} -> clicking {arrow_sym}"
                )
                return f"Start Area {obs.area:03d} -> {target_area:03d} ({arrow_sym})"

        self._area_adjust_steps = 0
        clicked, btn_src = self._click_ui_key(hwnd, "prepare", LOBBY_PREPARE_PT, client_size)
        if not clicked:
            return "WAIT"
        self.logger.status(
            f"[Run #{self.run_num} | Area {self._area_str()}] [{self._area_source}/{btn_src}] Start Area verified: {self._area_str()} -> clicking Prepare"
        )
        return "Lobby -> Prepare"

    def _enforce_battle_pacing(self) -> None:
        min_interval = float(getattr(self.cfg.window, "min_battle_interval_sec", 0.0) or 0.0)
        if min_interval <= 0.0 or self._last_battle_at is None:
            return
        remaining = min_interval - (self._monotonic() - self._last_battle_at)
        if remaining > 0.0:
            self._sleep(remaining)

    def _handle_quest_prep(
        self,
        hwnd: int,
        client_size: tuple[int, int],
    ) -> str:
        self._area_adjust_steps = 0
        self._last_skip_click_at = None
        self._combat_skip_clicks = 0
        self._combat_skip_log_count = 0
        self._last_min_hp_pct = None
        self._reset_auto_give_up_state()
        self._enforce_battle_pacing()
        clicked, btn_src = self._click_ui_key(hwnd, "explore", PREP_EXPLORE_PT, client_size)
        if not clicked:
            return "WAIT"
        self._last_battle_at = self._monotonic()
        self.logger.status(
            f"[Run #{self.run_num} | Area {self._area_str()}] [{btn_src}] Quest Preparation -> clicking Explore"
        )
        return "Quest Prep -> Explore"

    def _record_combat_skip_or_stop(
        self,
        hwnd: int,
        get_rgb: Callable[[], Any | None] | None,
    ) -> str:
        self._combat_skip_clicks += 1
        if self._combat_skip_clicks >= _MAX_COMBAT_SKIP_CLICKS:
            stall_img = get_rgb() if get_rgb is not None else None
            if stall_img is None and hasattr(self.window_ctrl, "capture_rgb"):
                try:
                    stall_img = self.window_ctrl.capture_rgb(hwnd)
                except Exception:
                    stall_img = None
            if stall_img is not None:
                stall_path = self.logger.save_stall_frame(stall_img, "maze_stuck_combat")
                self.logger.status(
                    f"[Run #{self.run_num} | Area {self._area_str()}] Stuck clicking Combat SKIP "
                    f"{self._combat_skip_clicks}x (saved {stall_path.name}) -> stopping"
                )
            else:
                self.logger.status(
                    f"[Run #{self.run_num} | Area {self._area_str()}] Stuck clicking Combat SKIP "
                    f"{self._combat_skip_clicks}x -> stopping"
                )
            self.aborted = True
            self.stopped = True
            return "STOP"
        return "Combat -> SKIP"

    def _handle_combat(
        self,
        bgr: np.ndarray | None,
        hwnd: int,
        client_size: tuple[int, int],
        now: float,
        *,
        get_bgr: Callable[[], np.ndarray | None] | None = None,
        get_rgb: Callable[[], Any | None] | None = None,
    ) -> str:
        if self.cfg.combat.auto_skip:
            if isinstance(self._tick_live_state, dict):
                raw_outcome = self._tick_live_state.get("last_battle_outcome")
                if str(raw_outcome or "").strip():
                    self._combat_skip_clicks = 0
                    self._combat_skip_log_count = 0
                    if not self._combat_wait_logged:
                        self._combat_wait_logged = True
                        self.logger.debug(
                            f"[Run #{self.run_num} | Area {self._area_str()}] Combat ended (outcome={raw_outcome!r}) -> waiting for result overlay"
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
                        prefix = f"Run #{self.run_num} | Area {self._area_str()}"
                        log_combat_skip_attempt(
                            self.logger,
                            self._combat_skip_log_count,
                            prefix,
                            f"[{prefix}] [MemoryDB] Combat -> skipped via Direct Bridge",
                        )
                        return self._record_combat_skip_or_stop(hwnd, get_rgb)
                except Exception as exc:
                    self.logger.debug(
                        f"[Run #{self.run_num} | Area {self._area_str()}] Direct Bridge battle skip failed: {exc}"
                    )

            ui_skip_pt = (
                self._tick_ui_match.buttons.get("skip")
                if self._tick_ui_match is not None
                else None
            )
            skip_visible = ui_skip_pt is not None
            if not skip_visible:
                frame_bgr = bgr if bgr is not None else (get_bgr() if get_bgr is not None else None)
                skip_visible = frame_bgr is not None and has_skip_button(frame_bgr)
            if skip_visible:
                ready = (
                    self._last_skip_click_at is None
                    or (now - self._last_skip_click_at) >= self.cfg.combat.skip_retry_sec
                )
                if ready:
                    clicked, btn_src = self._click_ui_key(
                        hwnd, "skip", COMBAT_SKIP_BOX.center, client_size
                    )
                    if clicked:
                        self._last_skip_click_at = now
                        self._combat_wait_logged = False
                        self._combat_skip_log_count += 1
                        prefix = f"Run #{self.run_num} | Area {self._area_str()}"
                        log_combat_skip_attempt(
                            self.logger,
                            self._combat_skip_log_count,
                            prefix,
                            f"[{prefix}] [{btn_src}] Combat -> clicked SKIP",
                        )
                        return self._record_combat_skip_or_stop(hwnd, get_rgb)
                self.logger.debug(
                    f"[Run #{self.run_num}] Combat SKIP cooldown active -> waiting"
                )
                return "WAIT"

        if not self._combat_wait_logged:
            self._combat_wait_logged = True
            self.logger.status(
                f"[Run #{self.run_num} | Area {self._area_str()}] Combat in progress -> waiting"
            )
        return "WAIT"

    def _handle_victory(
        self,
        bgr: np.ndarray | None,
        hwnd: int,
        client_size: tuple[int, int],
        *,
        get_bgr: Callable[[], np.ndarray | None] | None = None,
    ) -> str:
        self._last_skip_click_at = None
        self._combat_skip_clicks = 0
        self._combat_skip_log_count = 0
        self._last_battle_at = self._monotonic()
        next_pt = (
            self._tick_ui_match.buttons.get("next")
            if self._tick_ui_match is not None
            else None
        )
        if next_pt is None:
            frame_bgr = bgr if bgr is not None else (get_bgr() if get_bgr is not None else None)
            if frame_bgr is None or not has_pink_cta_bottom_right(frame_bgr):
                return "WAIT"
        clicked, btn_src = self._click_ui_key(hwnd, "next", _NEXT_CTA_PT, client_size)
        if not clicked:
            return "WAIT"
        self.logger.status(
            f"[Run #{self.run_num} | Area {self._area_str()}] [{btn_src}] VICTORY -> clicking Next"
        )
        return "Victory -> Next"

    def _handle_defeat(
        self,
        hwnd: int,
        client_size: tuple[int, int],
    ) -> str:
        self._last_skip_click_at = None
        self._combat_skip_clicks = 0
        self._combat_skip_log_count = 0
        if self.cfg.combat.on_defeat == "stop":
            self.logger.status(
                f"[Run #{self.run_num} | Area {self._area_str()}] DEFEAT (on_defeat='stop') -> stopping cleanly"
            )
            self.stopped = True
            return "STOP"

        clicked, btn_src = self._click_ui_key(hwnd, "next", _NEXT_CTA_PT, client_size)
        if not clicked:
            return "WAIT"
        self.logger.status(
            f"[Run #{self.run_num} | Area {self._area_str()}] [{btn_src}] DEFEAT (on_defeat='retry') -> returning to Lobby"
        )
        return "Defeat -> retry"

    def _resolve_relic_name(self, relic_id: int) -> str | None:
        if self._relic_names_by_id is None:
            self._relic_names_by_id = {}
            try:
                from muvluv_assist.data.master_db import load_master_db

                db = load_master_db()
                for row in db.tables.get("MazeRelicMaster", []):
                    rid = row.get("Id")
                    name = str(row.get("Name") or "").strip()
                    if not name and isinstance(row.get("Names"), dict):
                        names_map = row["Names"]
                        name = str(names_map.get("2") or names_map.get(2) or next(iter(names_map.values()), "")).strip()
                    if rid is not None and name:
                        self._relic_names_by_id[int(rid)] = name
            except Exception:
                pass
        return self._relic_names_by_id.get(int(relic_id))

    def _handle_item_selection(
        self,
        live_maze: dict[str, Any],
        bgr: np.ndarray | None,
        hwnd: int,
        client_size: tuple[int, int],
        *,
        get_bgr: Callable[[], np.ndarray | None] | None = None,
    ) -> str:
        from muvluv_assist.maze.advisor import score_relic_text
        from muvluv_assist.vision.roi import RELIC_CARD_BOXES

        ui_match = self._tick_ui_match
        items = live_maze.get("item_selection")
        if isinstance(items, list):
            scored: list[tuple[tuple[int, float, int], int, str, int]] = []
            for idx, opt in enumerate(items):
                if not isinstance(opt, dict):
                    continue
                iname = str(opt.get("name") or "").strip()
                idesc = str(opt.get("description") or "").strip()
                raw_rank = opt.get("rarity_rank")
                rank = (
                    raw_rank
                    if isinstance(raw_rank, int) and not isinstance(raw_rank, bool)
                    else 0
                )
                kw_score, _ = score_relic_text(iname, idesc, rarity=max(1, rank))
                scored.append(((rank, kw_score, -idx), idx, iname, rank))

            if scored:
                _, best_idx, best_name, best_rank = max(scored, key=lambda row: row[0])
                clicked_item = False
                if best_name and hasattr(self.input_ctrl, "click_button"):
                    try:
                        clicked_item = bool(
                            self.input_ctrl.click_button("", text=best_name)
                        )
                    except OSError as exc:
                        self.logger.debug(
                            f"[Run #{self.run_num}] ItemSelection button click for {best_name!r} failed: {exc!r} -> retrying"
                        )
                        return "WAIT"

                if clicked_item:
                    if ui_match is not None:
                        for confirm_key in ("next", "done"):
                            if confirm_key in ui_match.buttons:
                                self._click_ui_key(
                                    hwnd, confirm_key, _NEXT_CTA_PT, client_size
                                )
                                break
                        else:
                            for raw_lbl in ("confirm", "select", "ok"):
                                if raw_lbl in ui_match.raw_by_text:
                                    try:
                                        self.input_ctrl.click_button("", text=raw_lbl)
                                    except OSError:
                                        pass
                                    break
                    label = best_name or f"item_{best_idx + 1}"
                    self.logger.status(
                        f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] "
                        f"[MemoryDB/UI] ItemSelection -> {label} (rank={best_rank})"
                    )
                    return f"ItemSelection -> {label} (MemoryDB)"

                if best_idx < len(RELIC_CARD_BOXES):
                    xy = RELIC_CARD_BOXES[best_idx].center
                    if not self._click(hwnd, xy, client_size):
                        return "WAIT"
                    label = best_name or f"card_{best_idx + 1}"
                    self.logger.status(
                        f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] "
                        f"[MemoryDB/Fallback] ItemSelection -> {label} (rank={best_rank})"
                    )
                    return f"ItemSelection -> {label} (fallback)"

        if ui_match is not None:
            for confirm_key in ("next", "done", "popup_close"):
                if confirm_key in ui_match.buttons:
                    clicked, btn_src = self._click_ui_key(
                        hwnd, confirm_key, _NEXT_CTA_PT, client_size
                    )
                    if not clicked:
                        return "WAIT"
                    self.logger.status(
                        f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] "
                        f"[{btn_src}] ItemSelection -> {confirm_key}"
                    )
                    return f"ItemSelection -> {confirm_key}"

        frame_bgr = bgr if bgr is not None else (get_bgr() if get_bgr is not None else None)
        if frame_bgr is not None and has_pink_cta_bottom_right(frame_bgr):
            if not self._click(hwnd, _NEXT_CTA_PT, client_size):
                return "WAIT"
            return "ItemSelection -> Next"

        if not self._click(hwnd, RELIC_CARD_BOXES[0].center, client_size):
            return "WAIT"
        self.logger.status(
            f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] ItemSelection -> card 1 (fallback)"
        )
        return "ItemSelection -> card 1 (fallback)"

    def _handle_select_relic(
        self,
        bgr: np.ndarray | None,
        hwnd: int,
        client_size: tuple[int, int],
        *,
        get_bgr: Callable[[], np.ndarray | None] | None = None,
        location: ResolvedLocation | None = None,
    ) -> str:
        from muvluv_assist.maze.advisor import score_relic_text
        from muvluv_assist.vision.roi import RELIC_CARD_BOXES

        live_maze = (self._tick_live_state or {}).get("maze") or {}
        if (
            (location is not None and location.node_id == "MazeItemSelection")
            or (
                self._tick_ui_match is not None
                and self._tick_ui_match.node_id == "MazeItemSelection"
            )
            or str(live_maze.get("phase") or "") == "ItemSelection"
        ):
            return self._handle_item_selection(
                live_maze, bgr, hwnd, client_size, get_bgr=get_bgr
            )

        offered = live_maze.get("offered_relics")
        if isinstance(offered, list) and len(offered) == 3:
            # 1) Manual relic priority match (zero OCR)
            for prio in self.cfg.relic_priority:
                pl = prio.strip().lower()
                if not pl:
                    continue
                for idx, opt in enumerate(offered):
                    if not isinstance(opt, dict):
                        continue
                    rname = str(opt.get("name") or "").strip()
                    rdesc = str(opt.get("description") or "").strip()
                    if pl in rname.lower() or pl in rdesc.lower():
                        xy = RELIC_CARD_BOXES[idx].center
                        if not self._click(hwnd, xy, client_size):
                            return "WAIT"
                        desc = f"Relic card {idx + 1}: {rname or prio} (MemoryDB)"
                        self.logger.status(
                            f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] Relic -> {desc}"
                        )
                        return desc
            # 2) Smart Advisor fallback on live RelicSelectionPhaseData (zero OCR)
            best_idx = 0
            best_score = -1.0
            best_name = ""
            best_tags: list[str] = []
            for idx, opt in enumerate(offered):
                if not isinstance(opt, dict):
                    continue
                rname = str(opt.get("name") or "").strip()
                rdesc = str(opt.get("description") or "").strip()
                rrar = int(opt.get("rarity") or 2)
                sc, tags = score_relic_text(rname, rdesc, rarity=rrar)
                if sc > best_score:
                    best_score = sc
                    best_idx = idx
                    best_name = rname or f"card_{idx + 1}"
                    best_tags = tags
            if best_score > 0.0:
                xy = RELIC_CARD_BOXES[best_idx].center
                if not self._click(hwnd, xy, client_size):
                    return "WAIT"
                tag_str = ",".join(best_tags[:3])
                desc = f"Relic card {best_idx + 1}: {best_name} (MemoryDB advisor={best_score:.0f} [{tag_str}])"
                self.logger.status(
                    f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] Relic -> {desc}"
                )
                return desc

        live_relic_ids = live_maze.get("relic_ids")
        if isinstance(live_relic_ids, list) and len(live_relic_ids) == 3:
            names = [self._resolve_relic_name(int(rid)) for rid in live_relic_ids]
            if all(names):
                for prio in self.cfg.relic_priority:
                    pl = prio.lower()
                    for idx, rname in enumerate(names):
                        if rname and pl in rname.lower():
                            xy = RELIC_CARD_BOXES[idx].center
                            if not self._click(hwnd, xy, client_size):
                                return "WAIT"
                            desc = f"Relic card {idx + 1}: {rname} (MemoryDB)"
                            self.logger.status(
                                f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] Relic -> {desc}"
                            )
                            return desc

        frame_bgr = bgr if bgr is not None else (get_bgr() if get_bgr is not None else None)
        if frame_bgr is None:
            return "WAIT"
        xy, desc = choose_relic_card(
            frame_bgr, self.ocr, self.cfg.relic_priority, use_smart_fallback=True
        )
        if not self._click(hwnd, xy, client_size):
            return "WAIT"
        self.logger.status(
            f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] Relic -> {desc}"
        )
        return desc

    def _handle_select_route(
        self,
        bgr: np.ndarray | None,
        hwnd: int,
        client_size: tuple[int, int],
        *,
        get_bgr: Callable[[], np.ndarray | None] | None = None,
        get_rgb: Callable[[], Any | None] | None = None,
    ) -> str:
        target_battles = int(self.cfg.route.auto_give_up_after_battles)
        if target_battles > 0 and self._run_battles_won >= target_battles:
            ui_match = self._tick_ui_match
            if ui_match is not None and "maze_give_up" in ui_match.buttons:
                clicked, btn_src = self._click_ui_key(
                    hwnd, "maze_give_up", MAZE_SUSPEND_BTN_PT, client_size
                )
            elif ui_match is not None and any(
                k in ui_match.raw_by_text for k in ("suspend", "give up")
            ):
                btn_src = "UI"
                raw_key = "suspend" if "suspend" in ui_match.raw_by_text else "give up"
                pt = ui_match.raw_by_text[raw_key]
                if hasattr(self.input_ctrl, "click_button"):
                    try:
                        clicked = bool(
                            self.input_ctrl.click_button("", pt, client_size, text=raw_key)
                        )
                    except OSError:
                        return "WAIT"
                else:
                    clicked = self._click(hwnd, pt, client_size)
            else:
                btn_src = "Fallback"
                clicked = self._click(hwnd, MAZE_SUSPEND_BTN_PT, client_size)
            if not clicked:
                return "WAIT"
            self._pending_give_up_confirm = True
            self._empty_route_polls = 0
            self._empty_route_retries = 0
            self.logger.status(
                f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] "
                f"[{btn_src}] Auto Give Up triggered (battles_won={self._run_battles_won} >= target={target_battles}) -> clicking Suspend"
            )
            return "Auto Give Up -> Suspend"

        live_maze = (self._tick_live_state or {}).get("maze") or {}
        route_opts = live_maze.get("route_options")
        if (
            isinstance(route_opts, list)
            and len(route_opts) == 1
            and self._tick_ui_match is not None
            and "select_route" in self._tick_ui_match.buttons
        ):
            opt0 = route_opts[0] if isinstance(route_opts[0], dict) else {}
            rtype = str(opt0.get("type") or "")
            is_battle = rtype in (
                "Battle",
                "EliteBattle",
                "RiskyBattle",
                "DisasterBattle",
                "BossBattle",
            )
            if is_battle:
                self._enforce_battle_pacing()
            clicked, btn_src = self._click_ui_key(
                hwnd, "select_route", ROUTE_SELECT_BTN_PT, client_size
            )
            if not clicked:
                return "WAIT"
            self._empty_route_polls = 0
            self._empty_route_retries = 0
            if is_battle:
                self._last_battle_at = self._monotonic()
            live_min_hp = live_maze.get("min_hp_pct")
            if isinstance(live_min_hp, int) and not isinstance(live_min_hp, bool):
                self._last_min_hp_pct = max(0, min(100, live_min_hp))
            self.logger.status(
                f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] "
                f"[MemoryDB/{btn_src}] Single route ({rtype or 'Unknown'}) -> Select Route"
            )
            return f"Route confirm {rtype or 'Single'}"

        if isinstance(route_opts, list) and len(route_opts) >= 2:
            has_usable_targets = any(
                isinstance(o, dict)
                and (
                    bool(str(o.get("button_path") or "").strip())
                    or (
                        isinstance(o.get("x"), int)
                        and not isinstance(o.get("x"), bool)
                        and isinstance(o.get("y"), int)
                        and not isinstance(o.get("y"), bool)
                    )
                )
                for o in route_opts
            )
            if not has_usable_targets and isinstance(self._tick_ui_payload, dict):
                raw_btns = self._tick_ui_payload.get("buttons") or []
                card_btns = [
                    b
                    for b in raw_btns
                    if isinstance(b, dict)
                    and b.get("interactable") is not False
                    and (
                        "rputemapcard" in str(b.get("path") or "").lower()
                        or "routemapcard" in str(b.get("path") or "").lower()
                    )
                    and "backimage" in str(b.get("path") or "").lower()
                    and isinstance(b.get("x"), int)
                    and not isinstance(b.get("x"), bool)
                    and isinstance(b.get("y"), int)
                    and not isinstance(b.get("y"), bool)
                ]
                if len(card_btns) == len(route_opts):
                    card_btns.sort(key=lambda b: int(b["y"]))
                    enriched_opts: list[Any] = []
                    for opt, cbtn in zip(route_opts, card_btns):
                        if isinstance(opt, dict):
                            copy_opt = dict(opt)
                            copy_opt["x"] = int(cbtn["x"])
                            copy_opt["y"] = int(cbtn["y"])
                            bpath = str(cbtn.get("path") or "").strip()
                            if bpath:
                                copy_opt["button_path"] = bpath
                            cname = str(cbtn.get("text") or cbtn.get("name") or "").strip()
                            if cname and not copy_opt.get("card_name"):
                                copy_opt["card_name"] = cname
                            enriched_opts.append(copy_opt)
                        else:
                            enriched_opts.append(opt)
                    route_opts = enriched_opts
                    has_usable_targets = True
            if has_usable_targets:
                live_min_hp = live_maze.get("min_hp_pct")
                if isinstance(live_min_hp, int) and not isinstance(live_min_hp, bool):
                    min_hp = max(0, min(100, live_min_hp))
                    self._last_min_hp_pct = min_hp
                elif isinstance(self._last_min_hp_pct, int) and not isinstance(
                    self._last_min_hp_pct, bool
                ):
                    min_hp = self._last_min_hp_pct
                else:
                    min_hp = 100

                squad_hps = live_maze.get("squad_hp_pcts")
                squad_size = (
                    len(squad_hps) if isinstance(squad_hps, list) and squad_hps else None
                )
                live_relics = live_maze.get("relic_ids")
                raw_avg_hp = live_maze.get("avg_hp_pct")
                avg_hp_pct = (
                    raw_avg_hp
                    if isinstance(raw_avg_hp, int) and not isinstance(raw_avg_hp, bool)
                    else None
                )
                raw_alive = live_maze.get("alive_count")
                alive_count = (
                    raw_alive
                    if isinstance(raw_alive, int) and not isinstance(raw_alive, bool)
                    else None
                )
                chosen_opt, chosen_type, chosen_bonus = choose_route_option_from_memory(
                    route_opts,
                    min_hp,
                    self.cfg.route,
                    relic_priority=self.cfg.relic_priority,
                    avg_hp_pct=avg_hp_pct,
                    alive_count=alive_count,
                    squad_size=squad_size,
                    relic_count=len(live_relics) if isinstance(live_relics, list) else 0,
                )
                if chosen_opt is not None and chosen_type is not None:
                    btn_path = str(chosen_opt.get("button_path") or "").strip() or None
                    opt_x = chosen_opt.get("x")
                    opt_y = chosen_opt.get("y")
                    scaled_xy: tuple[int, int] | None = None
                    if (
                        isinstance(opt_x, int)
                        and not isinstance(opt_x, bool)
                        and isinstance(opt_y, int)
                        and not isinstance(opt_y, bool)
                    ):
                        sx, sy = opt_x, opt_y
                        ui_payload = self._tick_ui_payload
                        if isinstance(ui_payload, dict):
                            sw = ui_payload.get("screen_width") or ui_payload.get("width")
                            sh = ui_payload.get("screen_height") or ui_payload.get("height")
                            if (
                                isinstance(sw, int)
                                and not isinstance(sw, bool)
                                and isinstance(sh, int)
                                and not isinstance(sh, bool)
                                and sw > 0
                                and sh > 0
                                and (sw, sh) != CANONICAL_SIZE
                            ):
                                sx = int(round(opt_x * CANONICAL_SIZE[0] / float(sw)))
                                sy = int(round(opt_y * CANONICAL_SIZE[1] / float(sh)))
                        scaled_xy = (sx, sy)

                    is_selected = chosen_opt.get("is_selected") is True
                    has_clickable = bool(
                        (btn_path and hasattr(self.input_ctrl, "click_button"))
                        or scaled_xy is not None
                    )
                    if is_selected or has_clickable:
                        if not is_selected:
                            clicked = False
                            if btn_path and hasattr(self.input_ctrl, "click_button"):
                                try:
                                    clicked = bool(
                                        self.input_ctrl.click_button(
                                            btn_path, scaled_xy, client_size
                                        )
                                    )
                                except OSError as exc:
                                    self.logger.debug(
                                        f"[Run #{self.run_num}] Transient route card click error for {btn_path!r} ({exc}) -> retrying"
                                    )
                                    return "WAIT"
                            elif scaled_xy is not None:
                                clicked = self._click(hwnd, scaled_xy, client_size)
                            if not clicked:
                                return "WAIT"
                            self._empty_route_polls = 0
                            self._empty_route_retries = 0
                            opt_labels = [
                                str(o.get("type") or o.get("card_name") or "?")
                                for o in route_opts
                                if isinstance(o, dict)
                            ]
                            self.logger.status(
                                f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] "
                                f"[MemoryDB/UI] Route options: {opt_labels} (min_hp={min_hp}%) "
                                f"-> Selecting {chosen_type} (bonus={chosen_bonus:.1f})"
                            )
                            return f"Route select {chosen_type}"

                        is_battle = chosen_type in (
                            "BATTLE",
                            "RISKY_BATTLE",
                            "BOSS_BATTLE",
                            "DISASTER_BATTLE",
                        )
                        if is_battle:
                            self._enforce_battle_pacing()
                        clicked, btn_src = self._click_ui_key(
                            hwnd, "select_route", ROUTE_SELECT_BTN_PT, client_size
                        )
                        if not clicked:
                            return "WAIT"
                        self._empty_route_polls = 0
                        self._empty_route_retries = 0
                        if is_battle:
                            self._last_battle_at = self._monotonic()
                        self.logger.status(
                            f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] "
                            f"[MemoryDB/{btn_src}] Route confirmed -> {chosen_type} "
                            f"(bonus={chosen_bonus:.1f}, min_hp={min_hp}%)"
                        )
                        return f"Route confirm {chosen_type}"

        frame_bgr = bgr if bgr is not None else (get_bgr() if get_bgr is not None else None)
        if frame_bgr is None:
            return "WAIT"
        nodes = detect_route_nodes(frame_bgr, self.ocr)
        live_min_hp = live_maze.get("min_hp_pct")
        if isinstance(live_min_hp, int) and not isinstance(live_min_hp, bool):
            min_hp = max(0, min(100, live_min_hp))
            hp_src = "MemoryDB"
        else:
            min_hp = read_lowest_squad_hp(frame_bgr, self.ocr)
            hp_src = "OCR"
        self._last_min_hp_pct = min_hp
        squad_hps = live_maze.get("squad_hp_pcts")
        squad_size = len(squad_hps) if isinstance(squad_hps, list) and squad_hps else None
        live_relics = live_maze.get("relic_ids")
        chosen = choose_route_node(
            nodes,
            min_hp,
            self.cfg.route,
            avg_hp_pct=live_maze.get("avg_hp_pct") if isinstance(live_maze.get("avg_hp_pct"), int) else None,
            alive_count=live_maze.get("alive_count") if isinstance(live_maze.get("alive_count"), int) else None,
            squad_size=squad_size,
            relic_count=len(live_relics) if isinstance(live_relics, list) else 0,
        )
        if chosen is None:
            self._empty_route_polls += 1
            required_polls = (
                1
                if (
                    self._tick_ui_match is not None
                    and "select_route" in self._tick_ui_match.buttons
                )
                else 3
            )
            if self._empty_route_polls < required_polls:
                return "WAIT"
            self._empty_route_retries += 1
            if self._empty_route_retries >= 6:
                stall_img = get_rgb() if get_rgb is not None else None
                if stall_img is not None:
                    stall_path = self.logger.save_stall_frame(stall_img, "maze_route_stalled")
                    self.logger.status(
                        f"[Run #{self.run_num} | Area {self._area_str()}] Route selection stalled "
                        f"after {self._empty_route_retries} empty fallback retries (saved {stall_path.name}) -> stopping"
                    )
                else:
                    self.logger.status(
                        f"[Run #{self.run_num} | Area {self._area_str()}] Route selection stalled "
                        f"after {self._empty_route_retries} empty fallback retries -> stopping"
                    )
                self.aborted = True
                self.stopped = True
                return "STOP"
            clicked, btn_src = self._click_ui_key(
                hwnd, "select_route", ROUTE_SELECT_BTN_PT, client_size
            )
            if not clicked:
                return "WAIT"
            self._empty_route_polls = 0
            self.logger.status(
                f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] [{btn_src}] Route fallback -> Select Route"
            )
            return "Route -> fallback Select Route"

        self._empty_route_polls = 0
        self._empty_route_retries = 0
        if not chosen.is_selected:
            if not self._click(hwnd, chosen.center_xy, client_size):
                return "WAIT"
            options = [node.node_type for node in nodes]
            self.logger.status(
                f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] [OCR] "
                f"Route options: {options} (min_hp={min_hp}%) -> Selecting {chosen.node_type}"
            )
            return f"Route select {chosen.node_type}"

        if chosen.node_type in ("BATTLE", "RISKY_BATTLE", "DISASTER_BATTLE", "BOSS_BATTLE"):
            self._enforce_battle_pacing()
        clicked, btn_src = self._click_ui_key(
            hwnd, "select_route", ROUTE_SELECT_BTN_PT, client_size
        )
        if not clicked:
            return "WAIT"
        if chosen.node_type in ("BATTLE", "RISKY_BATTLE", "DISASTER_BATTLE", "BOSS_BATTLE"):
            self._last_battle_at = self._monotonic()
        self.logger.status(
            f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] [OCR/{btn_src}] "
            f"Route confirmed -> {chosen.node_type} (min_hp={min_hp}%)"
        )
        return f"Route confirm {chosen.node_type}"

    def _handle_event(
        self,
        bgr: np.ndarray | None,
        hwnd: int,
        client_size: tuple[int, int],
        *,
        get_bgr: Callable[[], np.ndarray | None] | None = None,
    ) -> str:
        live_maze = (self._tick_live_state or {}).get("maze") or {}
        live_min_hp = live_maze.get("min_hp_pct")
        effective_min_hp = (
            live_min_hp
            if isinstance(live_min_hp, int) and not isinstance(live_min_hp, bool)
            else self._last_min_hp_pct
        )
        event_cfg = self.cfg.event
        if (
            effective_min_hp is not None
            and effective_min_hp < self.cfg.event.escape_hp_threshold
        ):
            ordered = ["Escape"] + [
                item
                for item in self.cfg.event.priority
                if item.strip().lower() != "escape"
            ]
            event_cfg = EventConfig(
                priority=ordered,
                escape_hp_threshold=self.cfg.event.escape_hp_threshold,
            )

        live_ore = live_maze.get("ore")
        effective_ore = (
            live_ore
            if isinstance(live_ore, int) and not isinstance(live_ore, bool)
            else self.current_ore
        )
        live_relics = live_maze.get("relic_ids")
        relic_count = len(live_relics) if isinstance(live_relics, list) else 0

        ev_dec = live_maze.get("event_decision")
        if (
            isinstance(ev_dec, dict)
            and isinstance(ev_dec.get("options"), list)
            and ev_dec["options"]
            and hasattr(self.input_ctrl, "click_button")
        ):
            chosen_text, reason = choose_event_option_from_decision(
                ev_dec,
                self.cfg.event,
                min_hp_pct=effective_min_hp,
                ore=effective_ore,
                relic_count=relic_count,
            )
            if chosen_text is not None:
                try:
                    clicked = bool(self.input_ctrl.click_button("", text=chosen_text))
                except OSError as exc:
                    self.logger.debug(
                        f"[Run #{self.run_num}] Button click for event {chosen_text!r} failed: {exc!r} -> retrying next poll"
                    )
                    return "WAIT"
                if clicked:
                    ev_title = str(ev_dec.get("title") or "Event").strip() or "Event"
                    self.logger.status(
                        f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] "
                        f"[MemoryDB/UI] Event ({ev_title}) -> {chosen_text} ({reason})"
                    )
                    return f"Event -> {chosen_text} (MemoryDB)"

        if self._tick_ui_match is not None and "next" in self._tick_ui_match.buttons:
            clicked, btn_src = self._click_ui_key(hwnd, "next", _NEXT_CTA_PT, client_size)
            if not clicked:
                return "WAIT"
            self.logger.status(
                f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] "
                f"[{btn_src}] Event outcome -> Next"
            )
            return "Event outcome -> Next"

        frame_bgr = bgr if bgr is not None else (get_bgr() if get_bgr is not None else None)
        if frame_bgr is None:
            return "WAIT"
        xy, desc = choose_event_action(frame_bgr, self.ocr, event_cfg)
        if "next" in desc.lower():
            clicked, btn_src = self._click_ui_key(hwnd, "next", xy, client_size)
            if not clicked:
                return "WAIT"
            self.logger.status(
                f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] [{btn_src}] Event -> {desc}"
            )
            return desc
        if not self._click(hwnd, xy, client_size):
            return "WAIT"
        self.logger.status(
            f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] Event -> {desc}"
        )
        return desc

    def _handle_rest(
        self,
        bgr: np.ndarray | None,
        hwnd: int,
        client_size: tuple[int, int],
        *,
        get_bgr: Callable[[], np.ndarray | None] | None = None,
    ) -> str:
        self._last_min_hp_pct = None
        if self._tick_ui_match is not None:
            if "next" in self._tick_ui_match.buttons:
                clicked, btn_src = self._click_ui_key(hwnd, "next", _NEXT_CTA_PT, client_size)
                if not clicked:
                    return "WAIT"
                self.logger.status(
                    f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] [{btn_src}] Rest -> clicking Next"
                )
                return "Rest -> Next"
            if "rest" in self._tick_ui_match.buttons:
                clicked, btn_src = self._click_ui_key(
                    hwnd, "rest", EVENT_CHOICE_BOXES[0].center, client_size
                )
                if not clicked:
                    return "WAIT"
                self.logger.status(
                    f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] [{btn_src}] Rest -> clicking Rest"
                )
                return "Rest -> Rest"

        frame_bgr = bgr if bgr is not None else (get_bgr() if get_bgr is not None else None)
        if frame_bgr is None:
            return "WAIT"
        if has_pink_cta_bottom_right(frame_bgr):
            if not self._click(hwnd, _NEXT_CTA_PT, client_size):
                return "WAIT"
            self.logger.status(
                f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] Rest -> clicking Next"
            )
            return "Rest -> Next"
        if classify_button_color(frame_bgr, EVENT_CHOICE_BOXES[0]) == "white":
            choice_xy = EVENT_CHOICE_BOXES[0].center
            if not self._click(hwnd, choice_xy, client_size):
                return "WAIT"
            self.logger.status(
                f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] Rest -> clicking Rest"
            )
            return "Rest -> Rest"
        return "WAIT"

    def _handle_workshop(
        self,
        hwnd: int,
        client_size: tuple[int, int],
    ) -> str:
        ui_match = self._tick_ui_match
        if ui_match is not None:
            for exit_key in ("leave", "back", "popup_close", "done", "next"):
                if exit_key in ui_match.buttons:
                    clicked, btn_src = self._click_ui_key(
                        hwnd, exit_key, SUPPORT_LEAVE_PT, client_size
                    )
                    if not clicked:
                        return "WAIT"
                    self.logger.status(
                        f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] "
                        f"[MemoryDB/{btn_src}] Workshop -> {exit_key}"
                    )
                    return f"Workshop -> {exit_key}"
            for raw_txt in ("finish crafting", "leave", "exit", "back", "close", "done", "cancel"):
                if raw_txt in ui_match.raw_by_text:
                    pt = ui_match.raw_by_text[raw_txt]
                    if hasattr(self.input_ctrl, "click_button"):
                        try:
                            if self.input_ctrl.click_button("", pt, client_size, text=raw_txt):
                                self.logger.status(
                                    f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] "
                                    f"[MemoryDB/UI] Workshop -> {raw_txt}"
                                )
                                return f"Workshop -> {raw_txt}"
                        except OSError:
                            return "WAIT"
                    if self._click(hwnd, pt, client_size):
                        self.logger.status(
                            f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] "
                            f"[MemoryDB/UI] Workshop -> {raw_txt}"
                        )
                        return f"Workshop -> {raw_txt}"
                    return "WAIT"

        if not self._click(hwnd, SUPPORT_LEAVE_PT, client_size):
            return "WAIT"
        self.logger.status(
            f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] "
            "[MemoryDB/Fallback] Workshop -> Leave"
        )
        return "Workshop -> Leave"

    def _handle_shop(
        self,
        obs: ScreenObservation,
        bgr: np.ndarray | None,
        hwnd: int,
        client_size: tuple[int, int],
        *,
        get_bgr: Callable[[], np.ndarray | None] | None = None,
        location: ResolvedLocation | None = None,
    ) -> str:
        live_maze = (self._tick_live_state or {}).get("maze") or {}
        if (
            (location is not None and location.node_id == "MazeWorkshop")
            or (
                self._tick_ui_match is not None
                and self._tick_ui_match.node_id == "MazeWorkshop"
            )
            or str(live_maze.get("phase") or "") == "Workshop"
        ):
            return self._handle_workshop(hwnd, client_size)

        shop_opts = live_maze.get("shop_options")

        if not self.cfg.shop.enabled:
            clicked, btn_src = self._click_ui_key(
                hwnd, "leave", SUPPORT_LEAVE_PT, client_size
            )
            if not clicked:
                return "WAIT"
            desc = "Shop disabled -> Leave"
            self.logger.status(
                f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] [{btn_src}] {desc}"
            )
            return desc

        if isinstance(shop_opts, list) and shop_opts:
            available_ore = obs.ore if obs.ore is not None else live_maze.get("ore")
            if isinstance(available_ore, int) and not isinstance(available_ore, bool):
                has_buyable = False
                for opt in shop_opts:
                    if not isinstance(opt, dict) or opt.get("is_purchased"):
                        continue
                    raw_price = opt.get("price")
                    raw_disc = opt.get("price_discounted")
                    eff_price = (
                        raw_disc
                        if isinstance(raw_disc, int) and not isinstance(raw_disc, bool)
                        else raw_price
                    )
                    if not isinstance(eff_price, int) or isinstance(eff_price, bool):
                        continue
                    if eff_price > available_ore - self.cfg.shop.min_ore_keep:
                        continue
                    opt_name = str(opt.get("name") or "").lower()
                    opt_desc = str(opt.get("description") or "").lower()
                    matches_prio = any(
                        p.strip().lower() in opt_name or p.strip().lower() in opt_desc
                        for p in self.cfg.shop.priority_relics
                        if p.strip()
                    )
                    is_discounted = (
                        isinstance(raw_disc, int)
                        and not isinstance(raw_disc, bool)
                        and isinstance(raw_price, int)
                        and not isinstance(raw_price, bool)
                        and raw_disc < raw_price
                    )
                    if matches_prio or (self.cfg.shop.buy_discounted and is_discounted):
                        has_buyable = True
                        break
                if not has_buyable:
                    clicked, btn_src = self._click_ui_key(
                        hwnd, "leave", SUPPORT_LEAVE_PT, client_size
                    )
                    if not clicked:
                        return "WAIT"
                    desc = f"Shop no matching target (ore={available_ore}) -> Leave"
                    self.logger.status(
                        f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] [{btn_src}] {desc}"
                    )
                    return desc

        frame_bgr = bgr if bgr is not None else (get_bgr() if get_bgr is not None else None)
        if frame_bgr is None:
            return "WAIT"
        xy, desc = choose_shop_action(frame_bgr, self.ocr, obs.ore, self.cfg.shop)
        if "leave" in desc.lower():
            clicked, btn_src = self._click_ui_key(
                hwnd, "leave", xy or SUPPORT_LEAVE_PT, client_size
            )
            if not clicked:
                return "WAIT"
            self.logger.status(
                f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] [{btn_src}] Shop -> {desc}"
            )
            return desc
        if xy is not None and not self._click(hwnd, xy, client_size):
            return "WAIT"
        self.logger.status(
            f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] Shop -> {desc}"
        )
        return desc

    def _handle_support(
        self,
        obs: ScreenObservation,
        bgr: np.ndarray | None,
        hwnd: int,
        client_size: tuple[int, int],
        *,
        get_bgr: Callable[[], np.ndarray | None] | None = None,
    ) -> str:
        frame_bgr = bgr if bgr is not None else (get_bgr() if get_bgr is not None else None)
        if frame_bgr is None:
            return "WAIT"
        xy, desc = choose_support_action(obs.state, frame_bgr, self.ocr, self.cfg.support)
        if "leave" in desc.lower():
            clicked, btn_src = self._click_ui_key(hwnd, "leave", xy, client_size)
            if not clicked:
                return "WAIT"
            self.logger.status(
                f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] [{btn_src}] Support -> {desc}"
            )
            return desc
        if not self._click(hwnd, xy, client_size):
            return "WAIT"
        self.logger.status(
            f"[Run #{self.run_num} | Area {self._area_str()} | {self._prog_str()}] Support -> {desc}"
        )
        return desc

    def _handle_search_results(
        self,
        hwnd: int,
        client_size: tuple[int, int],
    ) -> str:
        self._reset_auto_give_up_state()
        self._run_completion_pending = True
        clicked, btn_src = self._click_ui_key(hwnd, "next", _NEXT_CTA_PT, client_size)
        if not clicked:
            return "WAIT"
        self.logger.status(
            f"[Run #{self.run_num} | Search Results] [{btn_src}] Area {self._area_str()} Cleared | "
            f"Progress {self._prog_str()} | Ore Obtained: {self._ore_str()}"
        )
        return "Search Results -> Next"

    def _handle_tune_up(
        self,
        bgr: np.ndarray | None,
        hwnd: int,
        client_size: tuple[int, int],
        *,
        get_bgr: Callable[[], np.ndarray | None] | None = None,
    ) -> str:
        tu_store = ((self._tick_live_state or {}).get("maze") or {}).get("tuneup_store")
        tu_inactive = not isinstance(tu_store, dict) or tu_store.get("active") is not True
        if (
            tu_inactive
            and self._tick_ui_match is not None
            and "prepare" in self._tick_ui_match.buttons
        ):
            self.logger.debug(
                f"[Run #{self.run_num} | Tune-up] Stale TuneUp phase on Maze Lobby -> WAIT"
            )
            return "WAIT"
        self._pending_give_up_confirm = False
        self._run_completion_pending = True
        if (
            not self._is_dry_run()
            and self._tuneup_done_for_run
            and self._tick_ui_match is not None
            and "modal_ok" not in self._tick_ui_match.buttons
            and "popup_close" not in self._tick_ui_match.buttons
            and "done" in self._tick_ui_match.buttons
        ):
            clicked, btn_src = self._click_ui_key(hwnd, "done", TUNEUP_DONE_PT, client_size)
            if not clicked:
                return "WAIT"
            self.logger.status(
                f"[Run #{self.run_num} | Tune-up] [{btn_src}] Already finished -> clicking Done"
            )
            return "Tune-up -> Done"

        frame_bgr = bgr if bgr is not None else (get_bgr() if get_bgr is not None else None)
        if frame_bgr is None:
            return "WAIT"
        if self._is_dry_run():
            ore = self.tuneup_spender.read_ore(frame_bgr)
            mult = self.tuneup_spender.read_multiplier(frame_bgr)
            active_tab = _detect_active_tab(frame_bgr)
            daily_limit = (
                self.tuneup_spender.read_daily_limit(frame_bgr)
                if active_tab == "Daily"
                else None
            )
            daily_exhausted = daily_limit is not None and daily_limit[0] <= 0
            cards = self.tuneup_spender.inspect_cards(frame_bgr)
            target_xy = TUNEUP_DONE_PT
            target_desc = "Done"
            if self.cfg.tune_up.enabled and (ore is None or ore > 0):
                for rule in self.cfg.tune_up.priority_queue:
                    canon_tab = _canonical_tab_name(rule.tab)
                    if canon_tab is None or (canon_tab == "Daily" and daily_exhausted):
                        continue
                    card = _match_card_rule(cards, rule.item)
                    if card is not None and card.button_state == "action":
                        target_xy = card.button_xy
                        target_desc = f"card {card.title}"
                        break
            self._click(hwnd, target_xy, client_size)
            self.logger.status(
                f"[Run #{self.run_num} | Tune-up DRY-RUN] Ore={ore} | Mult={mult or '?'} "
                f"| Cards={len(cards)} -> planned {target_desc}"
            )
            return f"Tune-up dry-run ({target_desc})"

        def _capture_tuneup_bgr() -> np.ndarray | None:
            while True:
                self._poll_hotkeys()
                if self.stopped:
                    self._update_panel("STOPPED")
                    return None
                if not self.paused:
                    break
                self._update_panel(ScreenState.TUNE_UP.value)
                wait_sec = (
                    self.cfg.window.screenshot_interval_sec
                    if self.cfg.window.screenshot_interval_sec > 0
                    else 0.05
                )
                self._sleep(wait_sec)
            rgb = self.window_ctrl.capture_rgb(hwnd)
            if rgb is None:
                return None
            return pil_to_bgr(rgb)

        confirm_text = self.ocr.read_text(
            crop_canonical(frame_bgr, TUNEUP_EXIT_CONFIRM_BODY_BOX)
        ).lower()
        confirm_modal_ui = (
            self._tuneup_done_for_run
            and self._tick_ui_match is not None
            and "modal_ok" in self._tick_ui_match.buttons
        )
        if (
            confirm_modal_ui
            or "remaining" in confirm_text
            or "carried over" in confirm_text
            or "quit with" in confirm_text
        ):
            confirm_key = (
                "modal_ok"
                if (self._tick_ui_match is not None and "modal_ok" in self._tick_ui_match.buttons)
                else "popup_close"
            )
            clicked, btn_src = self._click_ui_key(
                hwnd, confirm_key, TUNEUP_EXIT_CONFIRM_OK_PT, client_size
            )
            if not clicked:
                return "WAIT"
            self.logger.status(
                f"[Run #{self.run_num} | Tune-up] [{btn_src}] Exit confirmation (remaining Ore) -> clicking OK"
            )
            return "Tune-up -> confirm exit"

        if self._tuneup_done_for_run:
            clicked, btn_src = self._click_ui_key(hwnd, "done", TUNEUP_DONE_PT, client_size)
            if not clicked:
                return "WAIT"
            self.logger.status(
                f"[Run #{self.run_num} | Tune-up] [{btn_src}] Already finished -> clicking Done"
            )
            return "Tune-up -> Done"

        remaining_ore = self.tuneup_spender.run_spend_session(
            hwnd, client_size, _capture_tuneup_bgr
        )
        if self.stopped:
            self._update_panel("STOPPED")
            return "STOP"
        if remaining_ore >= 0:
            self._tuneup_done_for_run = True
            self._tuneup_fail_count = 0
            self.current_ore = remaining_ore
            self.logger.status(
                f"[Run #{self.run_num} | Tune-up] Session finished (remaining Ore={remaining_ore})"
            )
            return f"Tune-up complete (ore={remaining_ore})"

        self._tuneup_fail_count += 1
        if self._tuneup_fail_count >= 3:
            clicked, _btn_src = self._click_ui_key(hwnd, "done", TUNEUP_DONE_PT, client_size)
            self.logger.status(
                f"[Run #{self.run_num} | Tune-up] Session failed {self._tuneup_fail_count}x "
                f"(remaining Ore=-1) -> {'clicking Done & ' if clicked else ''}stopping cleanly"
            )
            self._tuneup_done_for_run = True
            self.aborted = True
            self.stopped = True
            return "STOP"

        self.logger.status(
            f"[Run #{self.run_num} | Tune-up] Session failed to read Ore "
            f"(attempt {self._tuneup_fail_count}/3) -> retrying"
        )
        return "WAIT"

    def _delegate_to_navigator(
        self,
        obs_state: ScreenState,
        location: ResolvedLocation,
        hwnd: int,
        client_size: tuple[int, int],
        get_frame: Callable[[], tuple[Any | None, np.ndarray | None]],
    ) -> str | None:
        from muvluv_assist.nav import NavStatus

        nav_res = self._navigator.step_toward(
            self.ENTRY_NODES, location, hwnd, client_size
        )
        if nav_res.status == NavStatus.BLOCKED_IN_ACTIVE_RUN:
            self.logger.status(
                f"[Run #{self.run_num} | Nav] Blocked in active run "
                f"(node={location.node_id!r}, state={location.screen_state.value}) -> stopping cleanly"
            )
            self.aborted = True
            self.stopped = True
            return "STOP"
        if nav_res.status == NavStatus.STEPPED:
            if obs_state in _NON_MAZE_BACKOUT_STATES:
                self.logger.status(
                    f"[Run #{self.run_num} | Nav] Unexpected {obs_state.value} in MazeRunner -> {nav_res.action}"
                )
                return f"Back out -> {obs_state.value}"
            self.logger.status(f"[Run #{self.run_num} | Nav] {nav_res.action}")
            return f"Nav -> {nav_res.action}"
        if nav_res.status == NavStatus.WAIT:
            return "WAIT"
        if nav_res.status == NavStatus.STUCK:
            stall_img, _ = get_frame()
            if stall_img is not None:
                stall_path = self.logger.save_stall_frame(stall_img, "maze_nav_stuck")
                self.logger.status(
                    f"[Run #{self.run_num} | Nav] Stuck ({nav_res.action}, saved {stall_path.name}) -> stopping"
                )
            else:
                self.logger.status(
                    f"[Run #{self.run_num} | Nav] Stuck ({nav_res.action}) -> stopping"
                )
            self.aborted = True
            self.stopped = True
            return "STOP"
        return None

    def step_once(self) -> str:
        """Poll hotkeys, capture and classify one frame, and perform at most one FSM action."""
        self._stall_checked_this_tick = False
        self._poll_hotkeys()
        if self.stopped:
            self._update_panel("STOPPED")
            return "STOP"
        if self.paused:
            self._update_panel(
                self.last_state.value if self.last_state is not None else "PAUSED"
            )
            return "PAUSED"

        now = self._monotonic()
        info = self.window_ctrl.find_window()
        if info is None:
            if not self._window_missing_logged:
                self._window_missing_logged = True
                self.logger.status(
                    f"[WARN] Game window not found (process={self.cfg.window.process_name!r}, "
                    f"title={self.cfg.window.window_title!r}) -> waiting"
                )
            if self._check_stall(now, None, "window_missing"):
                return "STOP"
            return "WAIT"
        self._window_missing_logged = False

        if info.iconic and hasattr(self.window_ctrl, "wake_and_send_back"):
            try:
                self.window_ctrl.wake_and_send_back()
            except (RuntimeError, OSError) as exc:
                self.logger.debug(
                    f"[Run #{self.run_num}] Iconic wake failed ({exc}) -> capture_failed stall"
                )
                return "STOP" if self._check_stall(now, None, "capture_failed") else "WAIT"

        self._tick_live_state = None
        self._tick_ui_payload = None
        self._tick_ui_match = None
        live_area: int | None = None
        live_lobby_area: int | None = None
        live_progress: str | None = None
        live_ore: int | None = None

        if hasattr(self.input_ctrl, "get_state"):
            try:
                st = self.input_ctrl.get_state()
                if isinstance(st, dict):
                    self._tick_live_state = st
                    maze_st = st.get("maze") or {}
                    raw_area = maze_st.get("area")
                    raw_lobby_area = maze_st.get("lobby_area")
                    raw_ore = maze_st.get("ore")
                    raw_prog = maze_st.get("progress")
                    if (
                        isinstance(raw_area, int)
                        and not isinstance(raw_area, bool)
                        and raw_area > 0
                    ):
                        live_area = raw_area
                    if (
                        isinstance(raw_lobby_area, int)
                        and not isinstance(raw_lobby_area, bool)
                        and raw_lobby_area > 0
                    ):
                        live_lobby_area = raw_lobby_area
                    if (
                        isinstance(raw_ore, int)
                        and not isinstance(raw_ore, bool)
                        and raw_ore >= 0
                    ):
                        live_ore = raw_ore
                    if isinstance(raw_prog, str) and raw_prog.strip():
                        live_progress = raw_prog.strip()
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

        rgb_img: Any = None
        bgr: np.ndarray | None = None
        frame_attempted = False

        def _ensure_frame() -> tuple[Any | None, np.ndarray | None]:
            nonlocal rgb_img, bgr, frame_attempted
            if frame_attempted:
                return rgb_img, bgr
            frame_attempted = True
            rgb_img = self.window_ctrl.capture_rgb(info.hwnd)
            if rgb_img is None:
                if not self._capture_failed_logged:
                    self._capture_failed_logged = True
                    self.logger.status(
                        f"[WARN] Window capture returned no frame (hwnd={info.hwnd}, title={info.title!r}) -> waiting"
                    )
                return None, None
            self._capture_failed_logged = False
            bgr = pil_to_bgr(rgb_img)
            return rgb_img, bgr

        def _ensure_rgb() -> Any | None:
            img, _ = _ensure_frame()
            return img

        def _ensure_bgr() -> np.ndarray | None:
            _, frame_bgr = _ensure_frame()
            return frame_bgr

        ui_payload_dict = self._tick_ui_payload or {}
        sw = ui_payload_dict.get("screen_width")
        if not (isinstance(sw, int) and not isinstance(sw, bool) and sw > 0):
            sw = ui_payload_dict.get("width")
        sh = ui_payload_dict.get("screen_height")
        if not (isinstance(sh, int) and not isinstance(sh, bool) and sh > 0):
            sh = ui_payload_dict.get("height")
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
        else:
            cap_img, _ = _ensure_frame()
            if cap_img is None:
                if self._check_stall(now, None, "capture_failed"):
                    return "STOP"
                return "WAIT"
            client_size = (cap_img.width, cap_img.height)

        has_result_nav = (
            self._tick_ui_match is not None
            and "next" in self._tick_ui_match.buttons
            and (
                "result_home" in self._tick_ui_match.buttons
                or any(
                    "result navigation" in p.lower()
                    for p in self._tick_ui_match.button_paths.values()
                )
            )
        )
        lobby_bridge_area = (
            live_lobby_area
            if self.cfg.start_area.mode in ("fixed", "progression")
            else (live_lobby_area if live_lobby_area is not None else live_area)
        )
        needs_lobby_area_ocr = (
            self._tick_ui_match is not None
            and self._tick_ui_match.state == ScreenState.LOBBY
            and self.cfg.start_area.mode in ("fixed", "progression")
            and live_lobby_area is None
        )
        live_phase = str(
            ((self._tick_live_state or {}).get("maze") or {}).get("phase") or ""
        )
        mapped_active_phase = _ACTIVE_MAZE_PHASE_MAP.get(live_phase)

        if (
            self._tick_ui_match is not None
            and self._tick_ui_match.state is not None
            and not needs_lobby_area_ocr
        ):
            tick_area = (
                lobby_bridge_area
                if self._tick_ui_match.state == ScreenState.LOBBY
                else live_area
            )
            self._area_source = "MemoryDB" if tick_area is not None else "OCR"
            self._ore_source = "MemoryDB" if live_ore is not None else "OCR"
            active_screen = str(
                (self._tick_ui_payload or {}).get("active_screen") or ""
            ).strip()
            btns = self._tick_ui_match.buttons
            if self._tick_ui_match.state == ScreenState.PROMO_POPUP:
                hdr = "UI Modal"
            elif (
                self._tick_ui_match.state == ScreenState.OUTSIDE_MAZE
                and btns.get("maze_mode_normal") is not None
            ):
                hdr = "Maze Mode"
            elif self._tick_ui_match.state == ScreenState.OUTSIDE_MAZE and (
                "maze_dive" in btns
                or "simulate_battle" in btns
                or "quest_exercises" in btns
                or "quest_extracurricular" in btns
                or active_screen.lower() == "questtop"
            ):
                hdr = "QuestTop"
            else:
                hdr = active_screen or "UI Graph"
            obs = ScreenObservation(
                state=self._tick_ui_match.state,
                area=tick_area,
                progress=live_progress,
                ore=live_ore,
                header_text=hdr,
            )
        elif (
            (self._tick_ui_match is not None or self._tick_live_state is not None)
            and mapped_active_phase is not None
            and not has_result_nav
            and not needs_lobby_area_ocr
        ):
            self._area_source = "MemoryDB" if live_area is not None else "OCR"
            self._ore_source = "MemoryDB" if live_ore is not None else "OCR"
            obs = ScreenObservation(
                state=mapped_active_phase,
                area=live_area,
                progress=live_progress,
                ore=live_ore,
                header_text=f"MemoryDB:{live_phase}",
            )
        else:
            cap_img, cap_bgr = _ensure_frame()
            if cap_img is None or cap_bgr is None:
                if self._check_stall(now, None, "capture_failed"):
                    return "STOP"
                return "WAIT"
            obs = classify_screen(cap_bgr, self.ocr, prev_bgr=self._prev_bgr)
            if obs.state == ScreenState.UNKNOWN and self._tick_ui_payload is not None and not needs_lobby_area_ocr:
                pre_loc = self._nav_graph.resolve_location(
                    self._tick_ui_payload,
                    self._tick_live_state,
                    ui_match=self._tick_ui_match,
                )
                if pre_loc.node_id is not None and pre_loc.screen_state != ScreenState.UNKNOWN:
                    obs = ScreenObservation(
                        state=pre_loc.screen_state,
                        area=live_area,
                        progress=live_progress,
                        ore=live_ore,
                        header_text=pre_loc.node_id,
                        node_id=pre_loc.node_id,
                    )
            ocr_area = obs.area
            if live_ore is not None:
                self._ore_source = "MemoryDB"
                obs = ScreenObservation(
                    state=obs.state,
                    area=obs.area,
                    progress=obs.progress,
                    ore=live_ore,
                    header_text=obs.header_text,
                )
            else:
                self._ore_source = "OCR"

            if self._tick_ui_match is not None:
                if (
                    self._tick_ui_match.state == ScreenState.PROMO_POPUP
                    and obs.state not in (ScreenState.PROMO_POPUP, ScreenState.TRANSITION)
                ):
                    obs = ScreenObservation(
                        state=ScreenState.PROMO_POPUP,
                        area=obs.area,
                        progress=obs.progress,
                        ore=obs.ore,
                        header_text="UI Modal",
                    )
                elif (
                    obs.state in (ScreenState.UNKNOWN, ScreenState.OUTSIDE_MAZE, ScreenState.LOBBY)
                    and self._tick_ui_match.state == ScreenState.QUEST_PREP
                    and "explore" in self._tick_ui_match.buttons
                ):
                    obs = ScreenObservation(
                        state=ScreenState.QUEST_PREP,
                        area=obs.area,
                        progress=obs.progress,
                        ore=obs.ore,
                        header_text="UI Graph",
                    )
                elif (
                    obs.state in (ScreenState.UNKNOWN, ScreenState.OUTSIDE_MAZE)
                    and self._tick_ui_match.state in _NON_MAZE_BACKOUT_STATES
                ):
                    obs = ScreenObservation(
                        state=self._tick_ui_match.state,
                        area=obs.area,
                        progress=obs.progress,
                        ore=obs.ore,
                        header_text="UI Graph",
                    )
                elif (
                    obs.state in (ScreenState.UNKNOWN, ScreenState.TRANSITION)
                    and self._tick_ui_match.state is not None
                ):
                    obs = ScreenObservation(
                        state=self._tick_ui_match.state,
                        area=obs.area,
                        progress=obs.progress,
                        ore=obs.ore,
                        header_text="UI Graph",
                    )

            if obs.state in (ScreenState.UNKNOWN, ScreenState.TRANSITION) and self._tick_live_state:
                fallback_phase_map = dict(_ACTIVE_MAZE_PHASE_MAP)
                fallback_phase_map["NoActiveMaze"] = ScreenState.LOBBY
                mapped_phase = fallback_phase_map.get(live_phase)
                if mapped_phase is not None:
                    obs = ScreenObservation(
                        state=mapped_phase,
                        area=obs.area,
                        progress=obs.progress,
                        ore=obs.ore,
                        header_text=f"MemoryDB:{live_phase}",
                    )

            bridge_area = (
                lobby_bridge_area
                if obs.state == ScreenState.LOBBY
                else live_area
            )
            if bridge_area is not None and (
                ocr_area is None or obs.state == ScreenState.LOBBY
            ):
                self._area_source = "MemoryDB"
                obs = ScreenObservation(
                    state=obs.state,
                    area=bridge_area,
                    progress=obs.progress,
                    ore=obs.ore,
                    header_text=obs.header_text,
                )
            else:
                self._area_source = "OCR"

        prev_state = self.last_state
        self.last_state = obs.state

        if obs.state == ScreenState.TRANSITION:
            self.logger.debug(f"[Run #{self.run_num}] Transition/fade frame ignored")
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
                    f"[Run #{self.run_num}] UNKNOWN screen (header={obs.header_text!r}) -> waiting"
                )
            return "WAIT"

        if obs.state == ScreenState.COMBAT:
            self._in_battle_this_step = True
        elif obs.state == ScreenState.DEFEAT:
            self._in_battle_this_step = False
        elif obs.state == ScreenState.VICTORY:
            if self._in_battle_this_step or prev_state != ScreenState.VICTORY:
                self._run_battles_won += 1
                self._in_battle_this_step = False
        elif self._in_battle_this_step and obs.state in (
            ScreenState.SELECT_RELIC,
            ScreenState.SELECT_ROUTE,
            ScreenState.SHOP,
            ScreenState.EVENT,
            ScreenState.REST,
            ScreenState.SEARCH_RESULTS,
        ):
            self._run_battles_won += 1
            self._in_battle_this_step = False

        self._unknown_wait_logged = False
        if obs.state != ScreenState.COMBAT:
            self._combat_wait_logged = False
            self._combat_skip_clicks = 0
            self._combat_skip_log_count = 0
        if obs.state != ScreenState.SELECT_ROUTE:
            self._empty_route_polls = 0
            self._empty_route_retries = 0
        if obs.state != ScreenState.TUNE_UP:
            self._tuneup_done_for_run = False
            self._tuneup_fail_count = 0

        self._update_context_from_obs(obs)
        self._update_panel(obs.state.value)

        location = self._nav_graph.resolve_location(
            self._tick_ui_payload,
            self._tick_live_state,
            obs,
            ui_match=self._tick_ui_match,
        )

        def _handle_outside_or_nav() -> str:
            if self._finalize_pending_run(ScreenState.OUTSIDE_MAZE.value):
                return "STOP"
            if location.node_id is not None and location.node_id not in (
                "Home",
                "QuestTop",
                "MazeTopWindow",
            ):
                nav_action = self._delegate_to_navigator(
                    obs.state, location, info.hwnd, client_size, _ensure_frame
                )
                if nav_action is not None:
                    return nav_action
            return self._handle_outside_maze(obs, info.hwnd, client_size)

        handlers: dict[ScreenState, Callable[[], str]] = {
            ScreenState.TITLE_SCREEN: lambda: self._handle_title_screen(obs, info.hwnd, client_size),
            ScreenState.PROMO_POPUP: lambda: self._handle_promo(obs, info.hwnd, client_size),
            ScreenState.OUTSIDE_MAZE: _handle_outside_or_nav,
            ScreenState.LOBBY: lambda: self._handle_lobby(
                obs, info.hwnd, client_size, now, rgb_img, get_rgb=_ensure_rgb
            ),
            ScreenState.QUEST_PREP: lambda: self._handle_quest_prep(info.hwnd, client_size),
            ScreenState.COMBAT: lambda: self._handle_combat(
                bgr, info.hwnd, client_size, now, get_bgr=_ensure_bgr, get_rgb=_ensure_rgb
            ),
            ScreenState.VICTORY: lambda: self._handle_victory(
                bgr, info.hwnd, client_size, get_bgr=_ensure_bgr
            ),
            ScreenState.DEFEAT: lambda: self._handle_defeat(info.hwnd, client_size),
            ScreenState.SELECT_RELIC: lambda: self._handle_select_relic(
                bgr, info.hwnd, client_size, get_bgr=_ensure_bgr, location=location
            ),
            ScreenState.SELECT_ROUTE: lambda: self._handle_select_route(
                bgr, info.hwnd, client_size, get_bgr=_ensure_bgr, get_rgb=_ensure_rgb
            ),
            ScreenState.EVENT: lambda: self._handle_event(
                bgr, info.hwnd, client_size, get_bgr=_ensure_bgr
            ),
            ScreenState.REST: lambda: self._handle_rest(
                bgr, info.hwnd, client_size, get_bgr=_ensure_bgr
            ),
            ScreenState.SHOP: lambda: self._handle_shop(
                obs, bgr, info.hwnd, client_size, get_bgr=_ensure_bgr, location=location
            ),
            ScreenState.SUPPORT_TYPE: lambda: self._handle_support(
                obs, bgr, info.hwnd, client_size, get_bgr=_ensure_bgr
            ),
            ScreenState.SUPPORT_LIST: lambda: self._handle_support(
                obs, bgr, info.hwnd, client_size, get_bgr=_ensure_bgr
            ),
            ScreenState.SELECT_HELPER: lambda: self._handle_support(
                obs, bgr, info.hwnd, client_size, get_bgr=_ensure_bgr
            ),
            ScreenState.SEARCH_RESULTS: lambda: self._handle_search_results(info.hwnd, client_size),
            ScreenState.TUNE_UP: lambda: self._handle_tune_up(
                bgr, info.hwnd, client_size, get_bgr=_ensure_bgr
            ),
        }
        handler = handlers.get(obs.state)
        if (
            self._pending_give_up_confirm
            and self._tick_ui_match is not None
            and "modal_ok" in self._tick_ui_match.buttons
            and obs.state != ScreenState.PROMO_POPUP
        ):
            action_result = self._handle_promo(obs, info.hwnd, client_size)
        elif handler is None:
            nav_action = self._delegate_to_navigator(
                obs.state, location, info.hwnd, client_size, _ensure_frame
            )
            if nav_action is not None:
                if nav_action in ("WAIT", "STOP"):
                    self._cycle_detector.reset_streak()
                    if nav_action == "STOP":
                        self._cycle_detector.reset()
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
        if action_result in ("WAIT", "STOP", "PAUSED") or obs.state in (
            ScreenState.COMBAT,
            ScreenState.TUNE_UP,
        ):
            if (
                obs.state in (ScreenState.COMBAT, ScreenState.TUNE_UP)
                or action_result == "STOP"
            ):
                self._cycle_detector.reset()
            else:
                self._cycle_detector.reset_streak()
            return action_result

        if obs.state == ScreenState.LOBBY and action_result.startswith("Adjust area"):
            self._cycle_detector.reset()
            return action_result

        stuck_reason = self._cycle_detector.record((obs.state, action_result))
        if stuck_reason is not None:
            stall_img, _ = _ensure_frame()
            if stall_img is not None:
                stall_path = self.logger.save_stall_frame(
                    stall_img, f"stuck_{obs.state.value.lower()}"
                )
                self.logger.status(
                    f"[Run #{self.run_num}] Stuck {stuck_reason} "
                    f"(saved {stall_path.name}) -> stopping"
                )
            else:
                self.logger.status(
                    f"[Run #{self.run_num}] Stuck {stuck_reason} -> stopping"
                )
            self.aborted = True
            self.stopped = True
            return "STOP"
        return action_result

    def run_loop(self, max_steps: int | None = None) -> int:
        """Run the Maze Dive FSM until stopped, `max_runs`, or `max_steps` is reached."""
        steps = 0
        try:
            while max_steps is None or steps < max_steps:
                steps += 1
                result = self.step_once()
                if result == "STOP" or self.stopped:
                    break
                if max_steps is not None and steps >= max_steps:
                    break
                interval = self.cfg.window.screenshot_interval_sec
                if interval > 0:
                    self._sleep(interval)
        except KeyboardInterrupt:
            self.stopped = True
            self.logger.status(
                f"[Run #{self.run_num}] Interrupted (Ctrl+C) -> stopping cleanly"
            )
        return self.completed_runs


__all__ = [
    "MazeRunner",
    "log_combat_skip_attempt",
    "make_win32_hotkey_checker",
    "resolve_hotkey_vk",
]
