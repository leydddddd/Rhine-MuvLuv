"""Battle Simulation finite state machine runner with hotkeys and stall recovery."""

from __future__ import annotations

import re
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
    BOTTOM_NAV_QUEST_PT,
    COMBAT_SKIP_BOX,
    PROMO_CLOSE_X,
    PROMO_OK_CENTER,
    QUEST_SIMULATE_BATTLE_PT,
    SIM_AGGRESSIVE_PT,
    SIM_ALL_ATTRIBUTES_PT,
    SIM_ATTEMPTS_BOX,
    SIM_AUTO_FORM_ATTACK_PT,
    SIM_AUTO_FORM_BALANCE_PT,
    SIM_AUTO_FORM_CANCEL_PT,
    SIM_AUTO_FORM_DEFENSE_PT,
    SIM_AUTO_FORM_MEMORY_BOX,
    SIM_AUTO_FORM_MEMORY_PT,
    SIM_AUTO_FORM_TITLE_BOX,
    SIM_BACK_PT,
    SIM_CUTE_PT,
    SIM_FEATURE_UNLOCKED_CLOSE_PT,
    SIM_FEATURE_UNLOCKED_TITLE_BOX,
    SIM_PREP_AUTO_PT,
    SIM_PREP_DEPLOY_PT,
    SIM_READY_BTN_BOX,
    SIM_READY_CTA_PT,
    SIM_SHY_PT,
    SIM_SMART_PT,
    crop_canonical,
    pil_to_bgr,
)
from muvluv_assist.win32.input import InputController
from muvluv_assist.win32.window import GameWindowController

_TOWER_POINTS: dict[str, tuple[int, int]] = {
    "all_attributes": SIM_ALL_ATTRIBUTES_PT,
    "aggressive": SIM_AGGRESSIVE_PT,
    "smart": SIM_SMART_PT,
    "shy": SIM_SHY_PT,
    "cute": SIM_CUTE_PT,
}

_AUTO_FORMATION_POINTS: dict[str, tuple[int, int]] = {
    "attack": SIM_AUTO_FORM_ATTACK_PT,
    "defense": SIM_AUTO_FORM_DEFENSE_PT,
    "balance": SIM_AUTO_FORM_BALANCE_PT,
}

_DAILY_TOWER_ORDER: tuple[str, ...] = (
    "aggressive",
    "smart",
    "shy",
    "cute",
    "all_attributes",
)
_MAX_COMBAT_SKIP_CLICKS = 20


class SimulationRunner:
    """Drives the Battle Simulation FSM loop with pause/stop hotkeys and stall dumps."""

    ENTRY_NODES: frozenset[str] = frozenset({"Simulate", "SimulateStageSelection"})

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

        if cfg.simulation.tower == "daily_then_all":
            self._tower_queue: list[str] = list(_DAILY_TOWER_ORDER)
        else:
            self._tower_queue = [cfg.simulation.tower]
        self._tower_idx: int = 0
        self._pending_tower_switch: bool = False

        self.run_num: int = 1
        self.completed_runs: int = 0
        self.current_stage: int | None = None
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
        self._stage_source: str = "OCR"
        self._hub_unopened_tower: str | None = None
        self._hub_unopened_clicks: int = 0
        self._defeat_count_on_stage: int = 0
        self._auto_form_done_for_stage: bool = False
        self._empty_team_auto_pending: bool = False
        self._combat_wait_logged: bool = False
        self._combat_skip_clicks: int = 0
        self._combat_skip_log_count: int = 0
        self._unknown_wait_logged: bool = False
        self._last_action_key: tuple[ScreenState, str] | None = None
        self._same_action_count: int = 0

    @property
    def active_tower(self) -> str:
        return self._tower_queue[self._tower_idx]

    def _ui_btn(self, key: str) -> tuple[int, int] | None:
        if self._tick_ui_match is None:
            return None
        return self._tick_ui_match.buttons.get(key)

    @staticmethod
    def _is_real_int(val: Any) -> bool:
        return isinstance(val, int) and not isinstance(val, bool)

    def _tower_state(self, tower: str) -> dict[str, Any] | None:
        st = self._tick_live_state
        if not isinstance(st, dict) or st.get("memory_db_ready") is False:
            return None
        sim = st.get("simulation")
        if not isinstance(sim, dict):
            return None
        towers = sim.get("towers")
        if isinstance(towers, dict) and isinstance(towers.get(tower), dict):
            return towers[tower]
        return None

    def _tower_attempts_left(self, tower: str) -> tuple[int | None, str]:
        t = self._tower_state(tower)
        if t is not None and self._is_real_int(t.get("attempts_left")):
            return t["attempts_left"], "MemoryDB"
        st = self._tick_live_state
        if isinstance(st, dict) and st.get("memory_db_ready") is not False:
            sim_attempts = (st.get("simulation") or {}).get("attempts_left")
            if isinstance(sim_attempts, dict) and self._is_real_int(sim_attempts.get(tower)):
                return sim_attempts[tower], "MemoryDB"
        return None, "OCR"

    def _tower_is_open(self, tower: str) -> bool | None:
        t = self._tower_state(tower)
        if t is not None and isinstance(t.get("is_open_today"), bool):
            return t["is_open_today"]
        return None

    def _tower_stage(self, tower: str) -> tuple[int | None, str]:
        t = self._tower_state(tower)
        if t is not None and self._is_real_int(t.get("current_stage")) and t["current_stage"] > 0:
            return t["current_stage"], "MemoryDB"
        if self._tick_ui_match is not None:
            tower_stages = self._tick_ui_match.metadata.get("sim_tower_stages")
            if isinstance(tower_stages, dict):
                st = tower_stages.get(tower)
                if self._is_real_int(st) and st > 0:
                    return st, "UI"
            cells = self._tick_ui_match.metadata.get("sim_stages")
            if isinstance(cells, list) and cells and self._is_real_int(cells[0]) and cells[0] > 0:
                return cells[0], "UI"
        return None, "OCR"

    def _stage_str(self) -> str:
        return f"{self.current_stage}" if self.current_stage is not None else "?"

    def _mode_str(self) -> str:
        if self.stopped:
            return f"STOPPED ({self.cfg.runner.stop_hotkey} Stop)"
        if self.paused:
            return f"PAUSED ({self.cfg.runner.pause_hotkey} Resume)"
        return f"RUNNING ({self.cfg.runner.pause_hotkey} Pause)"

    def _update_panel(self, state_label: str) -> None:
        self.logger.update_panel(
            run_num=self.run_num,
            area=self._stage_str(),
            progress=self.active_tower,
            ore="-",
            state=state_label,
            paused=self.paused,
        )

    def _poll_hotkeys(self) -> str | None:
        stop_down = bool(self._hotkey_checker(self._stop_vk))
        if stop_down and not self._prev_key_down.get(self._stop_vk, False):
            self._prev_key_down[self._stop_vk] = True
            self.stopped = True
            self._update_panel(self.last_state.value if self.last_state else "STOP")
            self.logger.status(f"Stop hotkey ({self.cfg.runner.stop_hotkey}) pressed -> stopping")
            return "STOP"
        self._prev_key_down[self._stop_vk] = stop_down

        pause_down = bool(self._hotkey_checker(self._pause_vk))
        if pause_down and not self._prev_key_down.get(self._pause_vk, False):
            self.paused = not self.paused
            if not self.paused:
                self.unknown_since = None
            state_name = "PAUSED" if self.paused else (self.last_state.value if self.last_state else "RUNNING")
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
            stall_path = self.logger.save_stall_frame(rgb_img, f"sim_stall_{reason}")
            self.logger.status(
                f"[Sim #{self.run_num}] Stall timeout ({elapsed:.1f}s, {reason}) "
                f"-> saved {stall_path.name} and stopping"
            )
        else:
            self.logger.status(
                f"[Sim #{self.run_num}] Stall timeout ({elapsed:.1f}s, {reason}) -> stopping"
            )
        self.aborted = True
        self.stopped = True
        return True

    def _advance_tower_or_stop(self) -> bool:
        """Advance to the next tower in `daily_then_all`, or return False when done."""
        if self._tower_idx + 1 < len(self._tower_queue):
            self._tower_idx += 1
            self._defeat_count_on_stage = 0
            self._auto_form_done_for_stage = False
            self.current_stage = None
            return True
        return False

    def _handle_title_screen(
        self, obs: ScreenObservation, hwnd: int, client_size: tuple[int, int]
    ) -> str:
        header_lower = obs.header_text.lower()
        if "sign in failed" in header_lower or "connection failed" in header_lower:
            if not self._click(hwnd, (960, 745), client_size):
                return "WAIT"
            self.logger.status(f"[Sim #{self.run_num} | Nav] Dismissing Sign in failed modal")
            return "Title -> dismiss error"
        if not self._click(hwnd, (960, 540), client_size):
            return "WAIT"
        self.logger.status(f"[Sim #{self.run_num} | Nav] Title Screen -> clicking to start")
        return "Title -> start"

    def _handle_promo(self, obs: ScreenObservation, hwnd: int, client_size: tuple[int, int]) -> str:
        hdr_lower = obs.header_text.lower()
        use_ok_center = (
            "announcement" in hdr_lower
            or "level up" in hdr_lower
            or "purchased" in hdr_lower
            or "info" in hdr_lower
            or "ui modal" in hdr_lower
        )
        fallback = PROMO_OK_CENTER if use_ok_center else PROMO_CLOSE_X
        btn_src = self._click_node(hwnd, client_size, "popup_close", fallback)
        if btn_src is None:
            return "WAIT"
        self.logger.status(
            f"[Sim #{self.run_num} | Nav] [{btn_src}] Dismissed popup ({obs.header_text or 'promo'})"
        )
        return "Promo -> dismiss"

    def _handle_outside_maze(
        self, obs: ScreenObservation, hwnd: int, client_size: tuple[int, int]
    ) -> str:
        self._hub_unopened_tower = None
        self._hub_unopened_clicks = 0
        if "quest" in obs.header_text.lower() or self._ui_btn("simulate_battle") is not None:
            raw_sim = (
                self._tick_ui_match.raw_by_text.get("simulate battle")
                if self._tick_ui_match is not None
                else None
            )
            btn_src = self._click_node(
                hwnd, client_size, "simulate_battle", raw_sim or QUEST_SIMULATE_BATTLE_PT
            )
            if btn_src is None:
                return "WAIT"
            self.logger.status(
                f"[Sim #{self.run_num} | Nav] [{btn_src}] Quest hub -> clicking SIMULATE BATTLE"
            )
            return "Nav -> SIMULATE BATTLE"
        btn_src = self._click_node(hwnd, client_size, "quest_tab", BOTTOM_NAV_QUEST_PT)
        if btn_src is None:
            return "WAIT"
        self.logger.status(
            f"[Sim #{self.run_num} | Nav] [{btn_src}] Outside ({obs.header_text or '?'}) -> clicking Quest tab"
        )
        return "Nav -> Quest tab"

    def _handle_sim_hub(self, hwnd: int, client_size: tuple[int, int]) -> str:
        self._pending_tower_switch = False

        # Skip closed or 0-attempt towers using MemoryDB before clicking
        while True:
            is_open = self._tower_is_open(self.active_tower)
            live_left, _ = self._tower_attempts_left(self.active_tower)
            skip_closed = is_open is False
            skip_empty = (
                self.cfg.simulation.stop_on_zero_attempts
                and self.active_tower != "all_attributes"
                and isinstance(live_left, int)
                and live_left <= 0
            )
            if not (skip_closed or skip_empty):
                break
            prev_tower = self.active_tower
            reason = "closed today" if skip_closed else "0 attempts left today"
            if self._advance_tower_or_stop():
                self.logger.status(
                    f"[Sim #{self.run_num}] [MemoryDB] {prev_tower} {reason} -> skipping to {self.active_tower}"
                )
                continue
            self.logger.status(
                f"[Sim #{self.run_num} | {prev_tower}] [MemoryDB] {reason} -> stopping cleanly"
            )
            self.stopped = True
            return "STOP"

        # Runtime guard: if MemoryDB open flags aren't loaded and a daily tower button fails to open
        if (
            self.cfg.simulation.tower == "daily_then_all"
            and self.active_tower != "all_attributes"
            and self._tower_is_open(self.active_tower) is None
        ):
            if self._hub_unopened_tower == self.active_tower:
                self._hub_unopened_clicks += 1
            else:
                self._hub_unopened_tower = self.active_tower
                self._hub_unopened_clicks = 1
            if self._hub_unopened_clicks > 2:
                prev_tower = self.active_tower
                if self._advance_tower_or_stop():
                    self._hub_unopened_tower = None
                    self._hub_unopened_clicks = 0
                    self.logger.status(
                        f"[Sim #{self.run_num}] [UI] {prev_tower} did not open (likely closed today) -> skipping to {self.active_tower}"
                    )

        live_stage, stage_src = self._tower_stage(self.active_tower)
        if live_stage is not None:
            self.current_stage = live_stage
            self._stage_source = stage_src

        btn_src = self._click_node(
            hwnd,
            client_size,
            f"sim_tower_{self.active_tower}",
            _TOWER_POINTS[self.active_tower],
        )
        if btn_src is None:
            return "WAIT"
        stage_note = f" (Stage {live_stage})" if live_stage is not None else ""
        src_tag = f"{stage_src}/{btn_src}" if live_stage is not None else btn_src
        self.logger.status(
            f"[Sim #{self.run_num} | Nav] [{src_tag}] Battle Simulation Hub -> {self.active_tower}{stage_note}"
        )
        return f"Sim Hub -> {self.active_tower}"

    def _handle_sim_stage(
        self,
        obs: ScreenObservation,
        bgr: np.ndarray | None,
        hwnd: int,
        client_size: tuple[int, int],
        *,
        get_bgr: Callable[[], np.ndarray | None] | None = None,
    ) -> str:
        self._hub_unopened_tower = None
        self._hub_unopened_clicks = 0

        if self._pending_tower_switch:
            back_src = self._click_node(hwnd, client_size, "back", SIM_BACK_PT)
            if back_src is None:
                return "WAIT"
            self.logger.status(
                f"[Sim #{self.run_num}] [{back_src}] Returning to Battle Simulation Hub for {self.active_tower}"
            )
            return "Sim Stage -> Back to Hub"

        live_stage, live_stage_src = self._tower_stage(self.active_tower)
        resolved_stage = live_stage if live_stage is not None else obs.area
        if live_stage is not None:
            self._stage_source = live_stage_src
        elif obs.area is not None:
            self._stage_source = "OCR"

        if resolved_stage is not None and resolved_stage != self.current_stage:
            self.current_stage = resolved_stage
            self._defeat_count_on_stage = 0
            self._auto_form_done_for_stage = False

        if not self.cfg.simulation.auto_run and self.completed_runs >= 1:
            self.logger.status(
                f"[Sim #{self.run_num} | Stage {self._stage_str()}] Auto Run disabled after 1 clear -> stopping"
            )
            self.stopped = True
            return "STOP"

        if self.active_tower != "all_attributes" and self.cfg.simulation.stop_on_zero_attempts:
            live_left, att_src = self._tower_attempts_left(self.active_tower)
            if self._is_real_int(live_left):
                out_of_attempts = live_left <= 0
            else:
                frame_bgr = bgr if bgr is not None else (get_bgr() if get_bgr is not None else None)
                if frame_bgr is None:
                    return "WAIT"
                att_src = "OCR"
                attempts_text = self.ocr.read_text(crop_canonical(frame_bgr, SIM_ATTEMPTS_BOX)).lower()
                btn_color = classify_button_color(frame_bgr, SIM_READY_BTN_BOX)
                out_of_attempts = bool(re.search(r"\b0\s*attempts?\b", attempts_text)) or btn_color != "pink"
            if out_of_attempts:
                if self._advance_tower_or_stop():
                    self._pending_tower_switch = True
                    back_src = self._click_node(hwnd, client_size, "back", SIM_BACK_PT)
                    if back_src is None:
                        return "WAIT"
                    self.logger.status(
                        f"[Sim #{self.run_num}] [{att_src}/{back_src}] 0 attempts left -> switching to {self.active_tower}"
                    )
                    return f"0 attempts -> {self.active_tower}"
                self.logger.status(
                    f"[Sim #{self.run_num} | {self.active_tower}] [{att_src}] 0 attempts left today -> stopping cleanly"
                )
                self.stopped = True
                return "STOP"

        ready_src = self._click_node(hwnd, client_size, "sim_ready", SIM_READY_CTA_PT)
        if ready_src is None:
            return "WAIT"
        self.logger.status(
            f"[Sim #{self.run_num} | {self.active_tower} | Stage {self._stage_str()}] [{self._stage_source}/{ready_src}] Clicking Ready"
        )
        return "Sim Stage -> Ready"

    def _handle_quest_prep(
        self,
        bgr: np.ndarray | None,
        hwnd: int,
        client_size: tuple[int, int],
        *,
        get_bgr: Callable[[], np.ndarray | None] | None = None,
    ) -> str:
        self._hub_unopened_tower = None
        self._hub_unopened_clicks = 0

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
                    self.logger.status(f"[Sim #{self.run_num}] [{src}] Closing Feature Unlocked modal")
                    return "Quest Prep -> close Feature Unlocked"

        ui_auto_form_open = (
            self._ui_btn("auto_attack") is not None or self._ui_btn("auto_cancel") is not None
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
            choice = self.cfg.simulation.auto_formation
            if choice not in _AUTO_FORMATION_POINTS and self._empty_team_auto_pending:
                choice = "balance"
            if choice in _AUTO_FORMATION_POINTS:
                frame_bgr = _resolve_bgr()
                if frame_bgr is not None:
                    mem_crop = crop_canonical(frame_bgr, SIM_AUTO_FORM_MEMORY_BOX)
                    dark_frac = float(
                        ((mem_crop[:, :, 0] < 200) & (mem_crop[:, :, 1] < 200) & (mem_crop[:, :, 2] < 200)).mean()
                    )
                    is_checked = dark_frac >= 0.03
                    if is_checked != self.cfg.simulation.equip_memory:
                        btn_src = self._click_node(
                            hwnd, client_size, "auto_memory_checkbox", SIM_AUTO_FORM_MEMORY_PT
                        )
                        if btn_src is None:
                            return "WAIT"
                        self.logger.status(
                            f"[Sim #{self.run_num} | Stage {self._stage_str()}] [{btn_src}] "
                            f"Toggling Equip Memory -> {self.cfg.simulation.equip_memory}"
                        )
                        return "Auto-formation -> toggle Equip Memory"
                btn_src = self._click_node(
                    hwnd, client_size, f"auto_{choice}", _AUTO_FORMATION_POINTS[choice]
                )
                if btn_src is None:
                    return "WAIT"
                self._auto_form_done_for_stage = True
                self._empty_team_auto_pending = False
                self.logger.status(
                    f"[Sim #{self.run_num} | Stage {self._stage_str()}] [{btn_src}] Auto-formation -> {choice}"
                )
                return f"Auto-formation -> {choice}"
            cancel_src = self._click_node(
                hwnd, client_size, "auto_cancel", SIM_AUTO_FORM_CANCEL_PT
            )
            if cancel_src is None:
                return "WAIT"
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
            self.cfg.simulation.auto_formation != "none" or is_empty_team
        ) and not self._auto_form_done_for_stage:
            if is_empty_team and self.cfg.simulation.auto_formation == "none":
                self._empty_team_auto_pending = True
            btn_src = self._click_node(hwnd, client_size, "sim_auto", SIM_PREP_AUTO_PT)
            if btn_src is None:
                return "WAIT"
            msg = (
                "Empty team detected -> opening Auto-formation (balance)"
                if self._empty_team_auto_pending
                else "Opening Auto-formation"
            )
            self.logger.status(f"[Sim #{self.run_num} | Stage {self._stage_str()}] [{btn_src}] {msg}")
            return "Quest Prep -> Auto"

        self._enforce_battle_pacing()
        btn_src = self._click_node(hwnd, client_size, "sim_deploy", SIM_PREP_DEPLOY_PT)
        if btn_src is None:
            return "WAIT"
        self._last_battle_at = self._monotonic()
        self.logger.status(
            f"[Sim #{self.run_num} | {self.active_tower} | Stage {self._stage_str()}] [{self._stage_source}/{btn_src}] Clicking Deploy"
        )
        return "Quest Prep -> Deploy"

    def _enforce_battle_pacing(self) -> None:
        min_interval = float(getattr(self.cfg.window, "min_battle_interval_sec", 0.0) or 0.0)
        if min_interval <= 0.0 or self._last_battle_at is None:
            return
        remaining = min_interval - (self._monotonic() - self._last_battle_at)
        if remaining > 0.0:
            self._sleep(remaining)

    def _handle_combat(
        self,
        bgr: np.ndarray | None,
        hwnd: int,
        client_size: tuple[int, int],
        now: float,
        *,
        get_bgr: Callable[[], np.ndarray | None] | None = None,
    ) -> str:
        if not self.cfg.simulation.auto_skip:
            if not self._combat_wait_logged:
                self._combat_wait_logged = True
                self.logger.status(
                    f"[Sim #{self.run_num} | Stage {self._stage_str()}] Combat in progress (auto_skip=False)"
                )
            return "WAIT"

        if isinstance(self._tick_live_state, dict):
            raw_outcome = self._tick_live_state.get("last_battle_outcome")
            if str(raw_outcome or "").strip():
                self._combat_skip_log_count = 0
                if not self._combat_wait_logged:
                    self._combat_wait_logged = True
                    self.logger.debug(
                        f"[Sim #{self.run_num}] Combat ended (outcome={raw_outcome!r}) -> waiting for result overlay"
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
                    prefix = f"Sim #{self.run_num} | Stage {self._stage_str()}"
                    log_combat_skip_attempt(
                        self.logger,
                        self._combat_skip_log_count,
                        prefix,
                        f"[{prefix}] [MemoryDB] Combat -> skipped via Direct Bridge",
                    )
                    return "Combat -> SKIP"
            except Exception as exc:
                self.logger.debug(
                    f"[Sim #{self.run_num} | Stage {self._stage_str()}] Direct Bridge battle skip failed: {exc}"
                )

        if self._last_skip_click_at is not None and (now - self._last_skip_click_at) < self.cfg.combat.skip_retry_sec:
            return "WAIT"

        ui_skip_pt = self._ui_btn("skip")
        skip_visible = ui_skip_pt is not None
        if not skip_visible:
            frame_bgr = bgr if bgr is not None else (get_bgr() if get_bgr is not None else None)
            skip_visible = frame_bgr is not None and has_skip_button(frame_bgr)
        if skip_visible:
            btn_src = self._click_node(hwnd, client_size, "skip", COMBAT_SKIP_BOX.center)
            if btn_src is None:
                return "WAIT"
            self._last_skip_click_at = now
            self._combat_wait_logged = False
            self._combat_skip_log_count += 1
            prefix = f"Sim #{self.run_num} | Stage {self._stage_str()}"
            log_combat_skip_attempt(
                self.logger,
                self._combat_skip_log_count,
                prefix,
                f"[{prefix}] [{btn_src}] Combat -> clicking SKIP",
            )
            return "Combat -> SKIP"

        if not self._combat_wait_logged:
            self._combat_wait_logged = True
            self.logger.debug(f"[Sim #{self.run_num}] Combat waiting for SKIP")
        return "WAIT"

    def _handle_victory(self, hwnd: int, client_size: tuple[int, int]) -> str:
        btn_src = self._click_node(hwnd, client_size, "next", _NEXT_CTA_PT)
        if btn_src is None:
            return "WAIT"
        self._last_skip_click_at = None
        self._combat_skip_log_count = 0
        self._last_battle_at = self._monotonic()
        self._defeat_count_on_stage = 0
        self._auto_form_done_for_stage = False
        self.completed_runs += 1
        self.run_num += 1
        self.logger.status(
            f"[Sim #{self.run_num - 1} | {self.active_tower} | Stage {self._stage_str()}] "
            f"[{btn_src}] VICTORY -> clicking Next"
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
        if self._defeat_count_on_stage >= self.cfg.simulation.max_defeat_retries:
            btn_src = self._click_node(hwnd, client_size, "result_home", (140, 935))
            if btn_src is None:
                return "WAIT"
            if self.cfg.simulation.tower == "daily_then_all" and self._advance_tower_or_stop():
                self._pending_tower_switch = True
                self.logger.status(
                    f"[Sim #{self.run_num}] [{btn_src}] Defeat limit reached -> returning Home for {self.active_tower}"
                )
                return f"Defeat limit -> {self.active_tower}"
            self.logger.status(
                f"[Sim #{self.run_num} | {self.active_tower} | Stage {self._stage_str()}] "
                f"[{btn_src}] DEFEAT limit reached ({self.cfg.simulation.max_defeat_retries} retries) "
                "-> returning Home & stopping cleanly"
            )
            self.stopped = True
            return "STOP"

        retry_key = "result_retry" if self._ui_btn("result_retry") is not None else "next"
        btn_src = self._click_node(hwnd, client_size, retry_key, _NEXT_CTA_PT)
        if btn_src is None:
            return "WAIT"
        self._defeat_count_on_stage += 1
        self.logger.status(
            f"[Sim #{self.run_num} | {self.active_tower} | Stage {self._stage_str()}] "
            f"[{btn_src}] DEFEAT ({self._defeat_count_on_stage}/{self.cfg.simulation.max_defeat_retries}) -> retrying"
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
                f"[Sim #{self.run_num} | Nav] Blocked in active run "
                f"(node={location.node_id!r}, state={location.screen_state.value}) -> stopping cleanly"
            )
            self.aborted = True
            self.stopped = True
            return "STOP"
        if nav_res.status == NavStatus.STEPPED:
            self.logger.status(f"[Sim #{self.run_num} | Nav] {nav_res.action}")
            return f"Nav -> {nav_res.action}"
        if nav_res.status == NavStatus.WAIT:
            return "WAIT"
        if nav_res.status == NavStatus.STUCK:
            stall_img, _ = get_frame()
            if stall_img is not None:
                stall_path = self.logger.save_stall_frame(stall_img, "sim_nav_stuck")
                self.logger.status(
                    f"[Sim #{self.run_num} | Nav] Stuck ({nav_res.action}, saved {stall_path.name}) -> stopping"
                )
            else:
                self.logger.status(
                    f"[Sim #{self.run_num} | Nav] Stuck ({nav_res.action}) -> stopping"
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
                    self._tick_ui_match = resolve_ui_graph(ui_payload, self._tick_live_state)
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

        def _ensure_bgr() -> np.ndarray | None:
            _, frame_bgr = _ensure_frame()
            return frame_bgr

        ui_payload_dict = self._tick_ui_payload or {}
        sw = ui_payload_dict.get("screen_width")
        if not (self._is_real_int(sw) and sw > 0):
            sw = ui_payload_dict.get("width")
        sh = ui_payload_dict.get("screen_height")
        if not (self._is_real_int(sh) and sh > 0):
            sh = ui_payload_dict.get("height")
        if self._is_real_int(sw) and self._is_real_int(sh) and sw > 0 and sh > 0:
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
            elif (
                self._tick_ui_match.state == ScreenState.OUTSIDE_MAZE
                and (
                    self._ui_btn("simulate_battle") is not None
                    or self._ui_btn("quest_extracurricular") is not None
                    or self._ui_btn("quest_exercises") is not None
                    or self._ui_btn("maze_dive") is not None
                )
            ):
                active_hdr = "QuestTop"
            else:
                active_hdr = str(
                    (self._tick_ui_payload or {}).get("active_screen") or "UI Graph"
                )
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
            if self._tick_ui_match is not None:
                if self._tick_ui_match.state == ScreenState.PROMO_POPUP and obs.state not in (
                    ScreenState.PROMO_POPUP,
                    ScreenState.TRANSITION,
                ):
                    obs = ScreenObservation(
                        state=ScreenState.PROMO_POPUP,
                        area=obs.area,
                        progress=obs.progress,
                        ore=obs.ore,
                        header_text="UI Modal",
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
                    f"[Sim #{self.run_num}] UNKNOWN screen (header={obs.header_text!r}) -> waiting"
                )
            return "WAIT"

        self._unknown_wait_logged = False
        if obs.state != ScreenState.COMBAT:
            self._combat_wait_logged = False
            self._combat_skip_clicks = 0
            self._combat_skip_log_count = 0

        self._update_panel(obs.state.value)

        location = self._nav_graph.resolve_location(
            self._tick_ui_payload,
            self._tick_live_state,
            obs,
            ui_match=self._tick_ui_match,
        )

        def _handle_outside_or_nav() -> str:
            if location.node_id is not None and location.node_id not in ("Home", "QuestTop"):
                nav_action = self._delegate_to_navigator(
                    location, info.hwnd, client_size, _ensure_frame
                )
                if nav_action is not None:
                    return nav_action
            return self._handle_outside_maze(obs, info.hwnd, client_size)

        handlers: dict[ScreenState, Callable[[], str]] = {
            ScreenState.TITLE_SCREEN: lambda: self._handle_title_screen(obs, info.hwnd, client_size),
            ScreenState.PROMO_POPUP: lambda: self._handle_promo(obs, info.hwnd, client_size),
            ScreenState.OUTSIDE_MAZE: _handle_outside_or_nav,
            ScreenState.SIM_HUB: lambda: self._handle_sim_hub(info.hwnd, client_size),
            ScreenState.SIM_STAGE: lambda: self._handle_sim_stage(
                obs, bgr, info.hwnd, client_size, get_bgr=_ensure_bgr
            ),
            ScreenState.QUEST_PREP: lambda: self._handle_quest_prep(
                bgr, info.hwnd, client_size, get_bgr=_ensure_bgr
            ),
            ScreenState.COMBAT: lambda: self._handle_combat(
                bgr, info.hwnd, client_size, now, get_bgr=_ensure_bgr
            ),
            ScreenState.VICTORY: lambda: self._handle_victory(info.hwnd, client_size),
            ScreenState.DEFEAT: lambda: self._handle_defeat(info.hwnd, client_size),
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
        if obs.state == ScreenState.COMBAT and action_result == "Combat -> SKIP":
            self._combat_skip_clicks += 1
            if self._combat_skip_clicks >= _MAX_COMBAT_SKIP_CLICKS:
                stall_img, _ = _ensure_frame()
                if stall_img is not None:
                    stall_path = self.logger.save_stall_frame(
                        stall_img, "sim_stuck_combat"
                    )
                    self.logger.status(
                        f"[Sim #{self.run_num}] Stuck clicking Combat SKIP "
                        f"{self._combat_skip_clicks}x (saved {stall_path.name}) -> stopping"
                    )
                else:
                    self.logger.status(
                        f"[Sim #{self.run_num}] Stuck clicking Combat SKIP "
                        f"{self._combat_skip_clicks}x -> stopping"
                    )
                self.aborted = True
                self.stopped = True
                return "STOP"
        if action_result in ("WAIT", "STOP", "PAUSED") or obs.state == ScreenState.COMBAT:
            self._last_action_key = None
            self._same_action_count = 0
            return action_result

        key = (obs.state, action_result)
        if key == self._last_action_key:
            self._same_action_count += 1
        else:
            self._last_action_key = key
            self._same_action_count = 1

        if self._same_action_count >= 25:
            stall_img, _ = _ensure_frame()
            if stall_img is not None:
                stall_path = self.logger.save_stall_frame(
                    stall_img, f"sim_stuck_{obs.state.value.lower()}"
                )
                self.logger.status(
                    f"[Sim #{self.run_num}] Stuck repeating {obs.state.value} ({action_result}) "
                    f"25x (saved {stall_path.name}) -> stopping"
                )
            else:
                self.logger.status(
                    f"[Sim #{self.run_num}] Stuck repeating {obs.state.value} ({action_result}) "
                    "25x -> stopping"
                )
            self.aborted = True
            self.stopped = True
            return "STOP"
        return action_result

    def run(self, *, max_steps: int | None = None) -> int:
        """Run the Battle Simulation FSM until stopped, `max_runs`, or `max_steps` is reached."""
        steps = 0
        try:
            while not self.stopped:
                if self.cfg.runner.max_runs > 0 and self.completed_runs >= self.cfg.runner.max_runs:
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
