"""Mandatory post-Maze Tune-up priority spender, multiplier cycler, and card parser."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
import re
import time
from typing import Any, Literal

import cv2
import numpy as np

from muvluv_assist.config import TuneUpConfig, TuneUpRule
from muvluv_assist.logging_setup import AssistLogger
from muvluv_assist.maze.tuneup_tracker import TuneUpTracker, parse_level_ratio
from muvluv_assist.vision.matcher import classify_button_color, is_transition_frame
from muvluv_assist.vision.ocr import OcrEngine, parse_int, parse_ratio
from muvluv_assist.vision.roi import (
    CANONICAL_SIZE,
    ORE_PILL_BOX,
    TUNEUP_CARD_SLOTS,
    TUNEUP_DAILY_LIMIT_BOX,
    TUNEUP_DONE_PT,
    TUNEUP_MULT_CYCLE_PT,
    TUNEUP_MULT_TEXT_BOX,
    TUNEUP_SUBTAB_PTS,
    TUNEUP_TAB_PTS,
    Box,
    crop_canonical,
)
from muvluv_assist.win32.input import InputController

ButtonState = Literal["action", "lvmax", "not_enough", "disabled"]

# Secondary canonical sub-ROIs relative to 1920x1013 Tune-up screen / card slots.
_TAB_HALF_W = 80
_TAB_HALF_H = 35
_SUBTAB_HALF_W = 105
_SUBTAB_HALF_H = 28
_TOAST_LEFT_MARGIN_BOX = Box(210, 460, 325, 540)

_MULT_TOKEN_RE = re.compile(
    r"(?:[xX\u00d7\u2715]\s*(?:\d+|max\b)|\bmax\b)", re.IGNORECASE
)

_TAB_ALIASES: dict[str, str] = {
    "daily": "Daily",
    "type gear": "Type Gear",
    "type_gear": "Type Gear",
    "typegear": "Type Gear",
    "mining": "Mining",
    "artifacts": "Artifacts",
    "artifact": "Artifacts",
}

_STORE_CATEGORY_MAP: dict[str, str] = {
    "typeequipment": "Type Gear",
    "mining": "Mining",
    "artifact": "Artifacts",
    "daily": "Daily",
}

_STORE_MAG_MAP: dict[str, str] = {
    "single": "x1",
    "times10": "x10",
    "max": "Max",
}

_KNOWN_SUBTAB_INDEX: dict[str, int] = {
    "skill report i": 0,
    "skill report ii": 1,
    "disk": 2,
    "unit": 3,
    "physical": 0,
    "en": 1,
    "agile": 2,
}

_DAILY_ITEM_ALIASES: dict[str, tuple[str, ...]] = {
    "disk": ("disk", "disc", "update disc"),
    "disc": ("disk", "disc", "update disc"),
    "update disc": ("disk", "disc", "update disc"),
    "unit": ("unit", "update unit"),
    "update unit": ("unit", "update unit"),
}


def _is_partial_ore_tab(tab: str) -> bool:
    return tab in ("Artifacts", "Type Gear", "Mining")


def _option_min_spend_cost(opt: dict[str, Any]) -> int | None:
    cur_lv = opt.get("current_level")
    max_lv = opt.get("max_level")
    if (
        isinstance(cur_lv, int)
        and not isinstance(cur_lv, bool)
        and isinstance(max_lv, int)
        and not isinstance(max_lv, bool)
        and max_lv > 0
        and cur_lv >= max_lv
    ):
        return None
    rem_lim = opt.get("remaining_limit")
    if isinstance(rem_lim, int) and not isinstance(rem_lim, bool) and rem_lim <= 0:
        return None
    min_cost = opt.get("min_spend_cost")
    if isinstance(min_cost, int) and not isinstance(min_cost, bool) and min_cost > 0:
        return min_cost
    if opt.get("allows_partial_ore") is True or opt.get("kind") in (
        "artifact",
        "type_gear",
        "mining",
    ):
        return 1
    cost_x1 = opt.get("cost_x1")
    if isinstance(cost_x1, int) and not isinstance(cost_x1, bool) and cost_x1 > 0:
        return cost_x1
    return None


@dataclass(frozen=True)
class TuneUpCard:
    """Parsed state and action button metadata for a single Tune-up item card."""

    title: str
    level_text: str
    button_state: ButtonState
    button_xy: tuple[int, int]
    cost: int | None
    button_path: str = ""


def _validate_bgr(bgr: np.ndarray) -> np.ndarray:
    if bgr.ndim != 3 or bgr.shape[0] <= 0 or bgr.shape[1] <= 0 or bgr.shape[2] < 3:
        raise ValueError(f"Expected HxWx3 BGR image, got shape {bgr.shape!r}")
    return bgr[:, :, :3] if bgr.shape[2] > 3 else bgr


def _normalize_multiplier(raw: str) -> str:
    cleaned = raw.replace("\u00d7", "x").replace("\u2715", "x").strip()
    match = _MULT_TOKEN_RE.search(cleaned)
    token = match.group(0) if match is not None else cleaned
    token = re.sub(r"\s+", "", token)
    if not token:
        return ""
    if re.fullmatch(r"[xX](\d+)", token):
        return "x" + token[1:]
    if re.fullmatch(r"\d+", token):
        return "x" + token
    if token.lower() in ("max", "xmax"):
        return "Max"
    return token


def _multiplier_matches(current: str, target: str) -> bool:
    norm_cur = _normalize_multiplier(current).lower()
    norm_tgt = _normalize_multiplier(target).lower()
    return bool(norm_cur) and norm_cur == norm_tgt


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().lower())


def _normalize_subtab(text: str) -> str:
    collapsed = _normalize_text(text)
    collapsed = re.sub(r"(?<=\s)(?:il|li|ll|11)$", "ii", collapsed)
    collapsed = re.sub(r"(?<=\s)[l1]$", "i", collapsed)
    return collapsed


def _normalize_card_title(text: str) -> str:
    cleaned = text.replace("\u2161", "ii").replace("\u2160", "i")
    collapsed = _normalize_text(cleaned)
    collapsed = re.sub(r"(?<=\s)(?:il|li|ll|11|2)$", "ii", collapsed)
    collapsed = re.sub(r"(?<=\s)[l1]$", "i", collapsed)
    return collapsed


def _canonical_tab_name(tab: str) -> str | None:
    return _TAB_ALIASES.get(_normalize_text(tab))


def _has_white_card_header(title_crop: np.ndarray) -> bool:
    white_mask = (
        (title_crop[:, :, 0] > 235)
        & (title_crop[:, :, 1] > 235)
        & (title_crop[:, :, 2] > 235)
    )
    return float(white_mask.mean()) >= 0.30


def _is_cyan_under_toast(btn_crop: np.ndarray) -> bool:
    b = btn_crop[:, :, 0].astype(np.int16)
    g = btn_crop[:, :, 1].astype(np.int16)
    r = btn_crop[:, :, 2].astype(np.int16)
    mask = (b > 130) & (g > 85) & (r >= 85) & (r <= 175) & ((b - g) > 30) & ((b - r) >= 5)
    return float(mask.mean()) >= 0.30


def _is_active_subtab(crop: np.ndarray) -> bool:
    b = crop[:, :, 0].astype(np.int16)
    g = crop[:, :, 1].astype(np.int16)
    r = crop[:, :, 2].astype(np.int16)
    mask = (b > 180) & (g > 130) & (r < 140) & ((b - r) > 80)
    return float(mask.mean()) >= 0.30


def _has_insufficient_ore_toast(bgr: np.ndarray) -> bool:
    crop = crop_canonical(bgr, _TOAST_LEFT_MARGIN_BOX)
    b = crop[:, :, 0].astype(np.int16)
    g = crop[:, :, 1].astype(np.int16)
    r = crop[:, :, 2].astype(np.int16)
    mask = (r > 170) & (b > 120) & ((r - g) > 50)
    return float(mask.mean()) >= 0.40


def _detect_active_tab(
    bgr: np.ndarray | None,
    live_state: dict[str, Any] | None = None,
) -> str | None:
    if isinstance(live_state, dict):
        tu_store = (live_state.get("maze") or {}).get("tuneup_store")
        if isinstance(tu_store, dict) and tu_store.get("active"):
            cat = str(tu_store.get("category") or "").strip().lower()
            mapped = _STORE_CATEGORY_MAP.get(cat)
            if mapped is not None:
                return mapped
    if bgr is None:
        return None
    for tab_name, (tx, ty) in TUNEUP_TAB_PTS.items():
        box = Box(tx - _TAB_HALF_W, ty - _TAB_HALF_H, tx + _TAB_HALF_W, ty + _TAB_HALF_H)
        if classify_button_color(bgr, box) == "cyan":
            return tab_name
    return None


def _match_card_rule(cards: list[TuneUpCard], item_name: str) -> TuneUpCard | None:
    target = _normalize_card_title(item_name)
    if not target:
        return None
    target_aliases = _DAILY_ITEM_ALIASES.get(target, (target,))
    for card in cards:
        title = _normalize_card_title(card.title)
        if title == target or title in target_aliases:
            return card
    for card in cards:
        title = _normalize_card_title(card.title)
        if title and any(alias in title or title in alias for alias in target_aliases):
            return card
    return None


class TuneUpSpender:
    """Navigates Tune-up tabs, toggles multipliers, and spends Ore by priority."""

    def __init__(
        self,
        cfg: TuneUpConfig,
        ocr: OcrEngine,
        input_ctrl: InputController,
        logger: AssistLogger,
        settle_sec: float = 0.45,
        toast_wait_sec: float = 0.9,
        sleep_fn: Callable[[float], None] = time.sleep,
        tracker: TuneUpTracker | None = None,
    ) -> None:
        self.cfg = cfg
        self.ocr = ocr
        self.input_ctrl = input_ctrl
        self.logger = logger
        self._settle_sec = max(0.0, float(settle_sec))
        self._toast_wait_sec = max(0.0, float(toast_wait_sec))
        self._sleep = sleep_fn
        self.tracker = tracker
        self._last_capture: np.ndarray | None = None
        self._ore_source: str = "OCR"
        self._last_mult_unreadable: bool = False

    def _log_warning(self, msg: str) -> None:
        warn = getattr(self.logger, "warning", None)
        if callable(warn):
            warn(msg)
        else:
            self.logger.status(msg)

    def _get_live_state(self) -> dict[str, Any] | None:
        get_state = getattr(self.input_ctrl, "get_state", None)
        if get_state is None:
            return None
        try:
            st = get_state()
            return st if isinstance(st, dict) else None
        except Exception:
            return None

    def read_ore(
        self, bgr: np.ndarray | None, live_state: dict[str, Any] | None = None
    ) -> int | None:
        """Read the current Tatsumiya Ore balance.

        Prefers live ``MazeTuneUpStoreController`` telemetry (``maze.tuneup_store.ore``)
        with zero OCR when available, falling back to OCR on the Ore pill and finally
        to ``maze.ore`` in MemoryDB.
        """
        st = live_state if live_state is not None else self._get_live_state()
        if isinstance(st, dict):
            tu_store = (st.get("maze") or {}).get("tuneup_store")
            if isinstance(tu_store, dict) and tu_store.get("active"):
                live_store_ore = tu_store.get("ore")
                if (
                    isinstance(live_store_ore, int)
                    and not isinstance(live_store_ore, bool)
                    and live_store_ore >= 0
                ):
                    self._ore_source = "MemoryDB"
                    return live_store_ore

        if self.ocr is not None and bgr is not None:
            img = _validate_bgr(bgr)
            val = self.ocr.read_int(crop_canonical(img, ORE_PILL_BOX))
            if val is None:
                tight = crop_canonical(img, Box(1755, 48, 1850, 102))
                padded = cv2.copyMakeBorder(tight, 20, 20, 20, 20, cv2.BORDER_REPLICATE)
                val = self.ocr.read_int(padded)
            if val is not None:
                self._ore_source = "OCR"
                return val

        if isinstance(st, dict):
            maze_st = st.get("maze") or {}
            live_ore = maze_st.get("ore")
            if isinstance(live_ore, int) and not isinstance(live_ore, bool):
                self._ore_source = "MemoryDB"
                return live_ore
        return None

    def read_multiplier(
        self, bgr: np.ndarray | None, live_state: dict[str, Any] | None = None
    ) -> str:
        """Read and normalize the active Multiplier pill label (`x1`, `x10`, `Max`, etc.)."""
        st = live_state if live_state is not None else self._get_live_state()
        if isinstance(st, dict):
            tu_store = (st.get("maze") or {}).get("tuneup_store")
            if isinstance(tu_store, dict) and tu_store.get("active"):
                mag = str(tu_store.get("magnification") or "").strip().lower()
                mapped = _STORE_MAG_MAP.get(mag)
                if mapped is not None:
                    return mapped
        if self.input_ctrl is not None and hasattr(self.input_ctrl, "get_ui"):
            try:
                ui_payload = self.input_ctrl.get_ui()
            except Exception:
                ui_payload = None
            if isinstance(ui_payload, dict) and ui_payload.get("ok"):
                for btn in ui_payload.get("buttons") or []:
                    if not isinstance(btn, dict) or btn.get("active") is False:
                        continue
                    btn_name = str(btn.get("name") or "").lower()
                    btn_path = str(btn.get("path") or "").lower()
                    if "magnification" not in btn_name and "magnification" not in btn_path:
                        continue
                    raw_btn_text = str(btn.get("text") or "").strip()
                    if not raw_btn_text:
                        continue
                    norm = _normalize_multiplier(raw_btn_text)
                    if re.fullmatch(r"x\d+", norm) or norm == "Max":
                        return norm
        if bgr is None or self.ocr is None:
            return ""
        img = _validate_bgr(bgr)
        raw = self.ocr.read_text(crop_canonical(img, TUNEUP_MULT_TEXT_BOX))
        return _normalize_multiplier(raw)

    def read_daily_limit(self, bgr: np.ndarray) -> tuple[int, int] | None:
        """Read `Today's Limit: X/Y` from the Daily footer, or `None` if absent."""
        img = _validate_bgr(bgr)
        raw = self.ocr.read_text(crop_canonical(img, TUNEUP_DAILY_LIMIT_BOX))
        ratio = parse_ratio(raw)
        if ratio is None:
            return None
        left_str, right_str = ratio.split("/", maxsplit=1)
        return (int(left_str), int(right_str))

    def _read_card_cost(
        self,
        bgr: np.ndarray,
        cost_box: Box,
        btn_text: str,
    ) -> int | None:
        cost = self.ocr.read_int(crop_canonical(bgr, cost_box))
        if cost is not None:
            return cost
        return parse_int(btn_text)

    def _classify_card_button(
        self,
        bgr: np.ndarray,
        btn_box: Box,
        cost_box: Box,
        level_text: str,
    ) -> tuple[ButtonState, int | None]:
        btn_crop = crop_canonical(bgr, btn_box)
        btn_color = classify_button_color(bgr, btn_box)
        btn_text = self.ocr.read_text(btn_crop).strip()
        btn_lower = btn_text.lower()

        if btn_color == "orange" or "lvmax" in btn_lower or "lv max" in btn_lower:
            return ("lvmax", None)

        if btn_color == "disabled" or "disabled" in btn_lower:
            return ("disabled", self._read_card_cost(bgr, cost_box, btn_text))

        if "enough" in btn_lower or "material" in btn_lower:
            return ("not_enough", None)

        if "use" in btn_lower and btn_color in ("white", "pink", "cyan"):
            cost = self._read_card_cost(bgr, cost_box, btn_text)
            if cost is None or cost > 0:
                return ("action", cost)

        if (
            btn_color == "cyan"
            or _is_cyan_under_toast(btn_crop)
        ):
            return ("not_enough", None)

        lvl_lower = level_text.lower()
        if "stock" in lvl_lower and parse_int(level_text) == 0:
            return ("disabled", self._read_card_cost(bgr, cost_box, btn_text))

        if (
            btn_color == "pink"
            or "power-up" in btn_lower
            or "power up" in btn_lower
            or "purchase" in btn_lower
        ):
            return ("action", self._read_card_cost(bgr, cost_box, btn_text))

        return ("disabled", self._read_card_cost(bgr, cost_box, btn_text))

    def inspect_cards(self, bgr: np.ndarray) -> list[TuneUpCard]:
        """Inspect visible Tune-up cards across the 6 canonical card slots."""
        img = _validate_bgr(bgr)
        cards: list[TuneUpCard] = []
        for slot in TUNEUP_CARD_SLOTS:
            title_box = Box(slot.x1 + 170, slot.y1 + 8, slot.x2 - 15, slot.y1 + 58)
            title_crop = crop_canonical(img, title_box)
            if not _has_white_card_header(title_crop):
                continue

            title = self.ocr.read_text(title_crop).strip()
            if not title:
                title = self.ocr.read_text(title_crop, enhance=False).strip()
            if not title:
                continue

            lvl_box = Box(slot.x1 + 170, slot.y1 + 52, slot.x1 + 430, slot.y1 + 98)
            btn_box = Box(slot.x1 + 435, slot.y1 + 52, slot.x2 - 12, slot.y2 - 14)
            cost_box = Box(slot.x1 + 490, slot.y1 + 106, slot.x2 - 22, slot.y2 - 20)

            level_text = self.ocr.read_text(crop_canonical(img, lvl_box)).strip()
            button_state, cost = self._classify_card_button(
                img, btn_box, cost_box, level_text
            )
            cards.append(
                TuneUpCard(
                    title=title,
                    level_text=level_text,
                    button_state=button_state,
                    button_xy=btn_box.center,
                    cost=cost,
                )
            )
        return cards

    def _mode_to_label(self, spend_mode: str) -> str:
        mode = spend_mode.strip().lower()
        if mode == "single":
            return "x1"
        if mode == "multiple":
            return self.cfg.multiple_label
        if mode == "maximal":
            return self.cfg.maximal_label
        return "x1"

    def _click(
        self,
        hwnd: int,
        canonical_xy: tuple[int, int],
        client_size: tuple[int, int],
    ) -> bool:
        if self.input_ctrl.click_client(hwnd, canonical_xy, client_size):
            return True
        cooldown_sec = float(getattr(self.input_ctrl, "cooldown_sec", 0.0) or 0.0)
        if self._settle_sec > 0.0 or cooldown_sec > 0.0:
            retry_wait = max(0.25, self._settle_sec, cooldown_sec + 0.05)
            self._sleep(retry_wait)
            return self.input_ctrl.click_client(hwnd, canonical_xy, client_size)
        return False

    def _capture(self, capture_fn: Callable[[], np.ndarray | None]) -> np.ndarray | None:
        frame = capture_fn()
        if frame is None:
            return None
        if self._settle_sec > 0.0 and is_transition_frame(frame):
            self._sleep(self._settle_sec)
            frame = capture_fn()
        if frame is not None:
            self._last_capture = frame
        return frame

    def _click_ui_button_by_texts(
        self,
        hwnd: int,
        client_size: tuple[int, int],
        candidate_texts: set[str],
        *,
        name_substrings: tuple[str, ...] = (),
        normalize_fn: Callable[[str], str] = _normalize_text,
    ) -> bool:
        """Click an active UI button matching `candidate_texts` or `name_substrings` via Bridge."""
        del hwnd  # symmetric with _click(hwnd, ...)
        if (
            self.input_ctrl is None
            or not hasattr(self.input_ctrl, "get_ui")
            or not hasattr(self.input_ctrl, "click_button")
        ):
            return False

        try:
            ui_payload = self.input_ctrl.get_ui()
        except Exception:
            return False
        if not isinstance(ui_payload, dict) or not ui_payload.get("ok"):
            return False

        sw = ui_payload.get("screen_width") or ui_payload.get("width")
        sh = ui_payload.get("screen_height") or ui_payload.get("height")
        norm_candidates = {normalize_fn(t) for t in candidate_texts if t}
        lower_substrings = tuple(s.lower() for s in name_substrings if s)

        for btn in ui_payload.get("buttons") or []:
            if not isinstance(btn, dict):
                continue
            if btn.get("interactable") is False or btn.get("active") is False:
                continue

            raw_text = str(btn.get("text") or "").strip()
            norm_text = normalize_fn(raw_text) if raw_text else ""
            btn_name = str(btn.get("name") or "").strip().lower()
            btn_path = str(btn.get("path") or "").strip()
            btn_path_lower = btn_path.lower()

            text_matched = bool(norm_text and norm_text in norm_candidates)
            name_matched = bool(
                lower_substrings
                and any(sub in btn_name or sub in btn_path_lower for sub in lower_substrings)
            )
            if not (text_matched or name_matched):
                continue

            bx = btn.get("x")
            by = btn.get("y")
            fallback_xy: tuple[int, int] | None = None
            if (
                isinstance(bx, int)
                and not isinstance(bx, bool)
                and isinstance(by, int)
                and not isinstance(by, bool)
            ):
                if (
                    isinstance(sw, int)
                    and not isinstance(sw, bool)
                    and isinstance(sh, int)
                    and not isinstance(sh, bool)
                    and sw > 0
                    and sh > 0
                    and (sw, sh) != CANONICAL_SIZE
                ):
                    bx = int(round(bx * CANONICAL_SIZE[0] / float(sw)))
                    by = int(round(by * CANONICAL_SIZE[1] / float(sh)))
                fallback_xy = (bx, by)

            self.logger.debug(
                f"[Tune-up] Clicking UI button {btn_path!r} (text={raw_text!r})"
            )
            try:
                clicked = bool(
                    self.input_ctrl.click_button(
                        btn_path, fallback_xy, client_size, text=raw_text
                    )
                )
                if not clicked:
                    cooldown_sec = float(
                        getattr(self.input_ctrl, "cooldown_sec", 0.0) or 0.0
                    )
                    if self._settle_sec > 0.0 or cooldown_sec > 0.0:
                        self._sleep(max(0.25, self._settle_sec, cooldown_sec + 0.05))
                        clicked = bool(
                            self.input_ctrl.click_button(
                                btn_path, fallback_xy, client_size, text=raw_text
                            )
                        )
                return clicked
            except (OSError, RuntimeError):
                return False
            except Exception:
                return False

        return False

    def _click_and_capture(
        self,
        hwnd: int,
        canonical_xy: tuple[int, int],
        client_size: tuple[int, int],
        capture_fn: Callable[[], np.ndarray | None],
    ) -> tuple[bool, np.ndarray | None]:
        if not self._click(hwnd, canonical_xy, client_size):
            return (False, None)
        if self._settle_sec > 0.0:
            self._sleep(self._settle_sec)
        return (True, self._capture(capture_fn))

    def ensure_multiplier(
        self,
        target_label: str,
        hwnd: int,
        client_size: tuple[int, int],
        capture_fn: Callable[[], np.ndarray | None],
        max_cycles: int = 6,
    ) -> bool:
        """Cycle the Multiplier pill until `target_label` matches or `max_cycles` is reached."""
        self._last_mult_unreadable = False
        frame = self._capture(capture_fn)
        if frame is None:
            return False

        current = self._read_live_multiplier(frame)
        if _multiplier_matches(current, target_label):
            return True

        initial_norm = _normalize_multiplier(current).lower()
        prev_norm = initial_norm
        seen_distinct: set[str] = {initial_norm} if initial_norm else set()
        unchanged_streak = 0
        empty_streak = 0

        for cycle in range(max_cycles):
            self.logger.debug(
                f"[Tune-up] Multiplier {current or '?'} != {target_label}; "
                f"cycling ({cycle + 1}/{max_cycles})"
            )
            if self._click_ui_button_by_texts(
                hwnd,
                client_size,
                {"x1", "x10", "max", "\u00d71", "\u00d710"},
                name_substrings=("magnification",),
            ):
                if self._settle_sec > 0.0:
                    self._sleep(self._settle_sec)
                clicked = True
                frame = self._capture(capture_fn)
            else:
                clicked, frame = self._click_and_capture(
                    hwnd, TUNEUP_MULT_CYCLE_PT, client_size, capture_fn
                )
            if not clicked or frame is None:
                return False
            current = self._read_live_multiplier(frame)
            if _multiplier_matches(current, target_label):
                return True

            cur_norm = _normalize_multiplier(current).lower()
            if cur_norm:
                empty_streak = 0
                if cur_norm == prev_norm:
                    unchanged_streak += 1
                    if unchanged_streak >= 2:
                        self._log_warning(
                            f"[Tune-up] Multiplier stayed at '{current}' after "
                            f"{cycle + 1} cycle(s); cannot match '{target_label}'"
                        )
                        return False
                else:
                    unchanged_streak = 0
                    if initial_norm and cur_norm == initial_norm and len(seen_distinct) >= 2:
                        self._log_warning(
                            f"[Tune-up] Multiplier cycled back to '{current}' "
                            f"without matching '{target_label}'"
                        )
                        return False
                seen_distinct.add(cur_norm)
            else:
                unchanged_streak = 0
                empty_streak += 1
                if empty_streak >= 2:
                    self._last_mult_unreadable = True
                    self._log_warning(
                        f"[Tune-up] Multiplier unreadable ('?') after "
                        f"{cycle + 1} cycle(s); cannot match '{target_label}'"
                    )
                    return False
            prev_norm = cur_norm

        self._log_warning(
            f"[Tune-up] Could not match Multiplier '{target_label}' after "
            f"{max_cycles} cycles (last={current or '?'})"
        )
        return False

    def _navigate_tab(
        self,
        tab_name: str,
        frame: np.ndarray,
        assumed_tab: str | None,
        hwnd: int,
        client_size: tuple[int, int],
        capture_fn: Callable[[], np.ndarray | None],
    ) -> tuple[np.ndarray | None, str | None, bool]:
        canonical_tab = _canonical_tab_name(tab_name)
        if canonical_tab is None or canonical_tab not in TUNEUP_TAB_PTS:
            self.logger.debug(f"[Tune-up] Unknown tab {tab_name!r}; skipping rule")
            return (frame, assumed_tab, False)

        detected_tab = _detect_active_tab(frame, live_state=self._get_live_state())
        current_tab = detected_tab if detected_tab is not None else assumed_tab
        if current_tab == canonical_tab:
            return (frame, canonical_tab, False)

        tab_texts = {
            "Daily": {"daily"},
            "Type Gear": {"type gear", "type equipment"},
            "Mining": {"mining"},
            "Artifacts": {"artifacts", "artifact"},
        }.get(canonical_tab, {_normalize_text(canonical_tab)})
        tab_xy = TUNEUP_TAB_PTS[canonical_tab]
        for _attempt in range(2):
            self.logger.debug(f"[Tune-up] Selecting tab '{canonical_tab}' at {tab_xy}")
            if self._click_ui_button_by_texts(hwnd, client_size, tab_texts):
                if self._settle_sec > 0.0:
                    self._sleep(self._settle_sec)
                clicked = True
                next_frame = self._capture(capture_fn)
            else:
                clicked, next_frame = self._click_and_capture(
                    hwnd, tab_xy, client_size, capture_fn
                )
            if not clicked:
                return (frame, current_tab, False)
            if next_frame is None:
                return (None, canonical_tab, True)
            frame = next_frame
            detected_after = _detect_active_tab(frame, live_state=self._get_live_state())
            if detected_after is None or detected_after == canonical_tab:
                return (frame, canonical_tab, True)

        active = _detect_active_tab(frame, live_state=self._get_live_state())
        if active is not None and active != canonical_tab:
            self.logger.debug(
                f"[Tune-up] Failed to switch to tab '{canonical_tab}' (active='{active}')"
            )
            return (frame, active, False)
        return (frame, canonical_tab, True)

    def _navigate_subtab(
        self,
        sub_tab: str | None,
        frame: np.ndarray,
        assumed_subtab: str | None,
        hwnd: int,
        client_size: tuple[int, int],
        capture_fn: Callable[[], np.ndarray | None],
    ) -> tuple[np.ndarray | None, str | None]:
        if sub_tab is None or not sub_tab.strip():
            return (frame, assumed_subtab)

        target_norm = _normalize_subtab(sub_tab)
        if self._click_ui_button_by_texts(
            hwnd, client_size, {target_norm}, normalize_fn=_normalize_subtab
        ):
            if self._settle_sec > 0.0:
                self._sleep(self._settle_sec)
            return (self._capture(capture_fn), target_norm)

        labels: list[tuple[int, str, np.ndarray]] = []
        for idx, (sx, sy) in enumerate(TUNEUP_SUBTAB_PTS):
            box = Box(
                sx - _SUBTAB_HALF_W,
                sy - _SUBTAB_HALF_H,
                sx + _SUBTAB_HALF_W,
                sy + _SUBTAB_HALF_H,
            )
            crop = crop_canonical(frame, box)
            labels.append((idx, self.ocr.read_text(crop).strip(), crop))

        target_xy: tuple[int, int] | None = None
        for idx, label, crop in labels:
            if label and _normalize_subtab(label) == target_norm:
                if _is_active_subtab(crop):
                    return (frame, target_norm)
                target_xy = TUNEUP_SUBTAB_PTS[idx]
                break

        # Fallback only when all sub-tab crops are empty (e.g. minimal synthetic frames).
        if target_xy is None and all(not label for _, label, _ in labels):
            if assumed_subtab == target_norm:
                return (frame, assumed_subtab)
            fallback_idx = _KNOWN_SUBTAB_INDEX.get(target_norm)
            if fallback_idx is not None:
                target_xy = TUNEUP_SUBTAB_PTS[fallback_idx]

        if target_xy is None:
            visible = [label for _, label, _ in labels if label]
            self.logger.debug(
                f"[Tune-up] Could not resolve sub-tab '{sub_tab}' from visible labels {visible}"
            )
            return (frame, assumed_subtab)

        self.logger.debug(f"[Tune-up] Selecting sub-tab '{sub_tab}' at {target_xy}")
        clicked, next_frame = self._click_and_capture(
            hwnd, target_xy, client_size, capture_fn
        )
        if not clicked:
            self.logger.debug(
                f"[Tune-up] Sub-tab click suppressed for '{sub_tab}' at {target_xy}"
            )
            return (frame, assumed_subtab)
        return (next_frame, target_norm)

    def _ensure_rule_multiplier(
        self,
        target_label: str,
        frame: np.ndarray,
        hwnd: int,
        client_size: tuple[int, int],
        capture_fn: Callable[[], np.ndarray | None],
    ) -> tuple[bool, np.ndarray | None]:
        current = self._read_live_multiplier(frame)
        if _multiplier_matches(current, target_label):
            return (True, frame)

        self._last_capture = None
        ok = self.ensure_multiplier(target_label, hwnd, client_size, capture_fn)
        updated_frame = self._last_capture if self._last_capture is not None else frame
        return (ok, updated_frame)

    def _prepare_rule_multiplier(
        self,
        canonical_tab: str,
        effective_mode: str,
        frame: np.ndarray,
        hwnd: int,
        client_size: tuple[int, int],
        capture_fn: Callable[[], np.ndarray | None],
        unavailable_mult_tabs: set[tuple[str, str]],
    ) -> tuple[bool, np.ndarray | None, str]:
        """Resolve multiplier for a rule, skipping already-known unreachable multipliers on the tab."""
        target_mult = self._mode_to_label(effective_mode)
        global_unreadable_key = ("__unreadable__", "*")
        if global_unreadable_key in unavailable_mult_tabs:
            if _normalize_multiplier(self._read_live_multiplier(frame)):
                unavailable_mult_tabs.discard(global_unreadable_key)
            else:
                return (False, frame, target_mult)

        mult_key = (canonical_tab, _normalize_multiplier(target_mult).lower())
        if mult_key in unavailable_mult_tabs:
            mult_ok = False
        else:
            mult_ok, frame = self._ensure_rule_multiplier(
                target_mult, frame, hwnd, client_size, capture_fn
            )
            if frame is None:
                return (False, None, target_mult)
            if not mult_ok:
                unavailable_mult_tabs.add(mult_key)
                if self._last_mult_unreadable:
                    unavailable_mult_tabs.add((canonical_tab, "x1"))
                    unavailable_mult_tabs.add(global_unreadable_key)
                    return (False, frame, target_mult)

        if not mult_ok:
            if effective_mode != "single" and self.cfg.step_down_to_x1:
                x1_key = (canonical_tab, "x1")
                if x1_key in unavailable_mult_tabs:
                    return (False, frame, target_mult)
                mult_ok, frame = self._ensure_rule_multiplier(
                    "x1", frame, hwnd, client_size, capture_fn
                )
                if frame is None:
                    return (False, None, "x1")
                if mult_ok:
                    return (True, frame, "x1")
                unavailable_mult_tabs.add(x1_key)
                if self._last_mult_unreadable:
                    unavailable_mult_tabs.add(global_unreadable_key)
            return (False, frame, target_mult)

        return (True, frame, target_mult)

    def _finish_with_done(
        self,
        ore: int | None,
        hwnd: int,
        client_size: tuple[int, int],
        reason: str | None = None,
        return_value: int | None = None,
    ) -> int:
        ore_label = "?" if ore is None else str(ore)
        prefix = reason or f"[Tune-up | Ore: {ore_label}]"
        if self._click_ui_button_by_texts(
            hwnd, client_size, {"done"}
        ) or self._click(hwnd, TUNEUP_DONE_PT, client_size):
            self.logger.status(f"{prefix} Clicking Done")
        else:
            self.logger.status(
                f"{prefix} Failed to click Done (suppressed by input cooldown)"
            )
        if return_value is not None:
            return return_value
        return ore if ore is not None else 0

    def _read_live_ore(self, frame: np.ndarray, live_state: dict[str, Any] | None = None) -> int | None:
        """Read Ore preferring live MemoryDB telemetry while preserving 1-arg test mocks."""
        state = live_state if live_state is not None else self._get_live_state()
        if (
            state is None
            or getattr(self.read_ore, "__func__", None) is not TuneUpSpender.read_ore
        ):
            return self.read_ore(frame)
        return self.read_ore(frame, live_state=state)

    def _read_live_multiplier(
        self, frame: np.ndarray, live_state: dict[str, Any] | None = None
    ) -> str:
        """Read multiplier preferring live MemoryDB telemetry while preserving 1-arg test mocks."""
        state = live_state if live_state is not None else self._get_live_state()
        if (
            state is None
            or getattr(self.read_multiplier, "__func__", None) is not TuneUpSpender.read_multiplier
        ):
            return self.read_multiplier(frame)
        return self.read_multiplier(frame, live_state=state)

    @staticmethod
    def _inspect_live_cards(
        live_state: dict[str, Any] | None,
        screen_size: tuple[int, int] | None = None,
    ) -> list[TuneUpCard]:
        """Parse active TuneUpStoreCardComponent snapshots from MemoryDB with Zero OCR."""
        if not isinstance(live_state, dict):
            return []
        tu_store = (live_state.get("maze") or {}).get("tuneup_store")
        if not isinstance(tu_store, dict) or not tu_store.get("active"):
            return []
        raw_cards = tu_store.get("cards")
        if not isinstance(raw_cards, list) or not raw_cards:
            return []

        scale_x = 1.0
        scale_y = 1.0
        if (
            screen_size is not None
            and screen_size[0] > 0
            and screen_size[1] > 0
            and screen_size != CANONICAL_SIZE
        ):
            scale_x = CANONICAL_SIZE[0] / float(screen_size[0])
            scale_y = CANONICAL_SIZE[1] / float(screen_size[1])

        cards: list[TuneUpCard] = []
        for raw in raw_cards:
            if not isinstance(raw, dict):
                continue
            title = str(raw.get("name") or "").strip()
            if not title:
                continue
            cur_lv = raw.get("current_level")
            status_text = str(raw.get("status_text") or "").strip()
            level_text = status_text or (
                f"Lv{cur_lv}" if isinstance(cur_lv, int) and not isinstance(cur_lv, bool) else ""
            )
            is_max = bool(raw.get("is_max"))
            disable_reason = str(raw.get("disable_reason") or "").strip().lower()
            interactable = raw.get("interactable")

            if is_max or disable_reason == "maxlevel":
                button_state: ButtonState = "lvmax"
            elif disable_reason == "shortage":
                button_state = "not_enough"
            elif disable_reason in ("overcost", "overstock"):
                button_state = "disabled"
            elif disable_reason in ("", "none") and interactable is not False:
                button_state = "action"
            else:
                button_state = "disabled"

            raw_cost = raw.get("cost")
            cost = (
                raw_cost
                if isinstance(raw_cost, int) and not isinstance(raw_cost, bool) and raw_cost > 0
                else None
            )
            button_path = str(raw.get("button_path") or "").strip()
            bx = raw.get("x")
            by = raw.get("y")
            if (
                isinstance(bx, int)
                and not isinstance(bx, bool)
                and isinstance(by, int)
                and not isinstance(by, bool)
            ):
                if scale_x != 1.0 or scale_y != 1.0:
                    bx = int(round(bx * scale_x))
                    by = int(round(by * scale_y))
                button_xy = (bx, by)
            else:
                button_xy = (0, 0)

            cards.append(
                TuneUpCard(
                    title=title,
                    level_text=level_text,
                    button_state=button_state,
                    button_xy=button_xy,
                    cost=cost,
                    button_path=button_path,
                )
            )
        return cards

    @staticmethod
    def _match_live_option(
        rule: TuneUpRule,
        canonical_tab: str,
        live_options: list[dict[str, Any]] | None,
    ) -> dict[str, Any] | None:
        """Flexibly match a user ``TuneUpRule`` against live ``TuneupPhaseData.Options``."""
        if not live_options:
            return None
        want_kind = {
            "Daily": "daily",
            "Type Gear": "type_gear",
            "Mining": "mining",
            "Artifacts": "artifact",
        }.get(canonical_tab)
        want_item = _normalize_text(rule.item)
        _SUB_ALIASES = {"energy": "en", "agility": "agile", "phys": "physical", "phys.": "physical"}

        def _norm_sub(val: str) -> str:
            s = _normalize_subtab(val)
            return _SUB_ALIASES.get(s, s)

        want_sub = _norm_sub(rule.sub_tab or "") if rule.sub_tab else ""
        if not want_item:
            return None
        want_aliases = _DAILY_ITEM_ALIASES.get(want_item, (want_item,))

        best: dict[str, Any] | None = None
        for opt in live_options:
            if not isinstance(opt, dict):
                continue
            if want_kind and opt.get("kind") and opt.get("kind") != want_kind:
                continue
            opt_name = _normalize_text(str(opt.get("name") or ""))
            if not opt_name:
                continue
            is_exact = opt_name == want_item or opt_name in want_aliases
            if want_sub:
                opt_sub = _norm_sub(str(opt.get("sub_tab") or ""))
                if opt_sub:
                    if opt_sub != want_sub:
                        continue
                elif opt.get("kind") == "daily":
                    if not is_exact:
                        continue
                else:
                    continue
            if is_exact:
                return opt
            if any(alias in opt_name or opt_name in alias for alias in want_aliases):
                best = opt
        return best

    def _plan_spend_queue(
        self,
        ore: int,
        session_lvmax: set[tuple[str, str, str]],
        daily_exhausted: bool = False,
        live_options: list[dict[str, Any]] | None = None,
        exhausted_daily_subtabs: set[str] | None = None,
    ) -> tuple[list[tuple[TuneUpRule, str, tuple[str, str, str]]], int | None]:
        """Pre-validate the priority queue against live MemoryDB options, tracker & known costs.

        Preserves full user flexibility: respects ``target_mode`` (``skip``/``max``/``level``),
        ``target_level``, custom ``priority_queue`` order, and falls back gracefully whenever a
        rule is not matched in ``live_options``.
        """
        planned: list[tuple[TuneUpRule, str, tuple[str, str, str]]] = []
        min_unaffordable: int | None = None
        for rule in self.cfg.priority_queue:
            if rule.target_mode == "skip":
                continue
            canonical_tab = _canonical_tab_name(rule.tab)
            if canonical_tab is None:
                continue
            if canonical_tab == "Daily":
                sub_key = _normalize_subtab(rule.sub_tab or "")
                if daily_exhausted or (
                    exhausted_daily_subtabs is not None and sub_key in exhausted_daily_subtabs
                ):
                    continue
            rule_key = (
                canonical_tab.lower(),
                (rule.sub_tab or "").strip().lower(),
                _normalize_text(rule.item),
            )
            if rule_key in session_lvmax:
                continue

            live_opt = self._match_live_option(rule, canonical_tab, live_options)
            if live_opt is not None:
                cur_lv = live_opt.get("current_level")
                max_lv = live_opt.get("max_level")
                cost_x1 = live_opt.get("cost_x1")
                rem_lim = live_opt.get("remaining_limit")
                is_maxed = (
                    isinstance(cur_lv, int)
                    and isinstance(max_lv, int)
                    and max_lv > 0
                    and cur_lv >= max_lv
                )
                if self.tracker is not None and self.cfg.use_tracker:
                    self.tracker.record_item(
                        canonical_tab,
                        rule.sub_tab,
                        rule.item,
                        current_lv=cur_lv if isinstance(cur_lv, int) else None,
                        max_lv=max_lv if isinstance(max_lv, int) else None,
                        is_maxed=is_maxed,
                        last_cost=cost_x1 if isinstance(cost_x1, int) and cost_x1 > 0 else None,
                    )
                if is_maxed:
                    session_lvmax.add(rule_key)
                    self.logger.debug(
                        f"[Tune-up] [MemoryDB] Pre-skipping LvMAX {rule.item!r} ({cur_lv}/{max_lv})"
                    )
                    continue
                if (
                    rule.target_mode == "level"
                    and rule.target_level > 0
                    and isinstance(cur_lv, int)
                    and cur_lv >= rule.target_level
                ):
                    self.logger.debug(
                        f"[Tune-up] [MemoryDB] Pre-skipping {rule.item!r} (Lv{cur_lv} >= target Lv{rule.target_level})"
                    )
                    continue
                if isinstance(rem_lim, int) and rem_lim <= 0:
                    self.logger.debug(
                        f"[Tune-up] [MemoryDB] Pre-skipping {rule.item!r} (remaining_limit=0)"
                    )
                    continue
                min_spend_cost = _option_min_spend_cost(live_opt)
                if min_spend_cost is not None and min_spend_cost > ore:
                    if min_unaffordable is None or min_spend_cost < min_unaffordable:
                        min_unaffordable = min_spend_cost
                    self.logger.debug(
                        f"[Tune-up] [MemoryDB] Pre-skipping {rule.item!r} (min_cost={min_spend_cost} > Ore={ore})"
                    )
                    continue
            elif self.tracker is not None and self.cfg.use_tracker:
                if self.tracker.is_item_done(
                    canonical_tab,
                    rule.sub_tab,
                    rule.item,
                    target_mode=rule.target_mode,
                    target_level=rule.target_level,
                ):
                    continue
                if not _is_partial_ore_tab(canonical_tab):
                    known_cost = self.tracker.get_known_cost(canonical_tab, rule.sub_tab, rule.item)
                    if known_cost is not None and known_cost > ore:
                        if min_unaffordable is None or known_cost < min_unaffordable:
                            min_unaffordable = known_cost
                        continue

            planned.append((rule, canonical_tab, rule_key))
        return (planned, min_unaffordable)

    def _record_daily_exhaustion(
        self,
        ore: int,
        rule: TuneUpRule,
        sub_key: str,
        limit: tuple[int, int],
        exhausted_daily_subtabs: set[str],
    ) -> bool:
        """Record a Daily limit 0/Y on a sub-tab (or whole tab when un-subtabbed)."""
        if sub_key:
            exhausted_daily_subtabs.add(sub_key)
            self.logger.status(
                f"[Tune-up | Ore: {ore}] Daily limit {limit[0]}/{limit[1]} on '{rule.sub_tab}' -> skipping remaining '{rule.sub_tab}' rules"
            )
            all_exhausted = False
        else:
            self.logger.status(
                f"[Tune-up | Ore: {ore}] Daily limit {limit[0]}/{limit[1]} -> skipping Daily rules"
            )
            all_exhausted = True
        if self.tracker is not None and self.cfg.use_tracker:
            self.tracker.mark_daily_exhausted(rule.sub_tab)
        return all_exhausted

    def run_spend_session(
        self,
        hwnd: int,
        client_size: tuple[int, int],
        capture_fn: Callable[[], np.ndarray | None],
    ) -> int:
        """Execute pre-validated priority Tune-up spending until Ore is exhausted, then click Done."""
        frame = self._capture(capture_fn)
        if frame is None:
            return -1

        live_state = self._get_live_state()
        maze_state = (live_state.get("maze") or {}) if isinstance(live_state, dict) else {}
        if not isinstance(maze_state, dict):
            maze_state = {}
        tu_store = maze_state.get("tuneup_store")
        if not isinstance(tu_store, dict):
            tu_store = {}
        tu_phase = maze_state.get("tuneup_phase")
        if not isinstance(tu_phase, dict):
            tu_phase = None
        live_options = tu_phase.get("options") if isinstance(tu_phase, dict) else None
        if not isinstance(live_options, list):
            live_options = None
        limit_was_increased = bool(tu_store.get("limit_was_increased"))

        if self.tracker is not None and (live_options is not None or limit_was_increased):
            self.tracker.sync_from_live_options(
                live_options or [],
                self.cfg.priority_queue,
                limit_was_increased=limit_was_increased,
            )

        ore = self._read_live_ore(frame, live_state=live_state)
        if not self.cfg.enabled:
            return self._finish_with_done(
                ore,
                hwnd,
                client_size,
                reason="[Tune-up] Disabled in config ->",
                return_value=ore if ore is not None else 0,
            )

        if ore is None:
            return self._finish_with_done(
                None,
                hwnd,
                client_size,
                reason="[Tune-up] Failed to read Ore balance ->",
                return_value=-1,
            )

        if ore <= 0:
            return self._finish_with_done(
                0,
                hwnd,
                client_size,
                reason="[Tune-up | Ore: 0] Ore=0, skipping Tune-up ->",
                return_value=0,
            )

        if (
            self.tracker is not None
            and self.cfg.use_tracker
            and not self._has_live_unmaxed_target(live_options, ore)
            and self._all_targets_done_in_tracker()
        ):
            return self._finish_with_done(
                ore,
                hwnd,
                client_size,
                reason=f"[Tune-up | Ore: {ore}] All Tune-up targets already maxed/claimed in tracker ->",
                return_value=ore,
            )

        assumed_tab: str | None = _detect_active_tab(frame, live_state=live_state)
        assumed_subtab: str | None = None
        all_daily_exhausted = False
        exhausted_daily_subtabs: set[str] = set()
        session_lvmax: set[tuple[str, str, str]] = set()
        unavailable_mult_tabs: set[tuple[str, str]] = set()

        # Zero-OCR TuneupPhaseData check (Daily limits + live affordability)
        if isinstance(tu_phase, dict):
            ex_limits = tu_phase.get("exchange_limits")
            if isinstance(ex_limits, list) and ex_limits:
                for lim in ex_limits:
                    if isinstance(lim, dict) and int(lim.get("remaining_limit", 1) or 0) <= 0:
                        grp = _normalize_subtab(str(lim.get("group_name") or ""))
                        if grp:
                            exhausted_daily_subtabs.add(grp)
                if all(
                    isinstance(lim, dict) and int(lim.get("remaining_limit", 1) or 0) <= 0
                    for lim in ex_limits
                ):
                    all_daily_exhausted = True
                    self.logger.status(
                        f"[Tune-up | Ore: {ore}] [MemoryDB] Daily limits exhausted -> skipping Daily tab"
                    )
            min_opt_cost = tu_phase.get("min_option_cost")
            if isinstance(live_options, list) and live_options:
                dict_options = [o for o in live_options if isinstance(o, dict)]
                live_costs: list[int] = []
                all_options_done = bool(dict_options)
                for opt in dict_options:
                    rem_lim = opt.get("remaining_limit")
                    cur_lv = opt.get("current_level")
                    max_lv = opt.get("max_level")
                    opt_daily_done = opt.get("kind") == "daily" and (
                        all_daily_exhausted
                        or _normalize_subtab(str(opt.get("sub_tab") or ""))
                        in exhausted_daily_subtabs
                    )
                    is_exhausted = (
                        isinstance(rem_lim, int)
                        and not isinstance(rem_lim, bool)
                        and rem_lim <= 0
                    ) or opt_daily_done
                    is_maxed = (
                        isinstance(cur_lv, int)
                        and not isinstance(cur_lv, bool)
                        and isinstance(max_lv, int)
                        and not isinstance(max_lv, bool)
                        and max_lv > 0
                        and cur_lv >= max_lv
                    )
                    if not (is_exhausted or is_maxed):
                        all_options_done = False
                        opt_min_cost = _option_min_spend_cost(opt)
                        if opt_min_cost is not None:
                            live_costs.append(opt_min_cost)
                if live_costs and min(live_costs) > ore:
                    return self._finish_with_done(
                        ore,
                        hwnd,
                        client_size,
                        reason=(
                            f"[Tune-up | Ore: {ore}] [MemoryDB] No affordable Tune-up options "
                            f"(min cost={min(live_costs)}) ->"
                        ),
                        return_value=ore,
                    )
                if not live_costs and all_options_done:
                    return self._finish_with_done(
                        ore,
                        hwnd,
                        client_size,
                        reason=(
                            f"[Tune-up | Ore: {ore}] [MemoryDB] All Tune-up options are LvMAX "
                            "or daily-exhausted ->"
                        ),
                        return_value=ore,
                    )
            elif (
                isinstance(min_opt_cost, int)
                and not isinstance(min_opt_cost, bool)
                and min_opt_cost > ore
            ):
                return self._finish_with_done(
                    ore,
                    hwnd,
                    client_size,
                    reason=(
                        f"[Tune-up | Ore: {ore}] [MemoryDB] No affordable Tune-up options "
                        f"(min cost={min_opt_cost}) ->"
                    ),
                    return_value=ore,
                )

        planned_queue, min_unaffordable = self._plan_spend_queue(
            ore,
            session_lvmax,
            all_daily_exhausted,
            live_options=live_options,
            exhausted_daily_subtabs=exhausted_daily_subtabs,
        )
        if not planned_queue and not self.cfg.sweep_type_gear_fallback:
            note = f" (min known cost={min_unaffordable} > {ore})" if min_unaffordable is not None else ""
            return self._finish_with_done(
                ore,
                hwnd,
                client_size,
                reason=f"[Tune-up | Ore: {ore}] Pre-validation found 0 affordable rules{note} ->",
                return_value=ore,
            )

        for idx, (rule, canonical_tab, rule_key) in enumerate(planned_queue):
            if ore <= 0:
                break

            if rule_key in session_lvmax:
                self.logger.debug(f"[Tune-up] Skipping cached LvMAX item {rule.item!r}")
                continue

            sub_key = _normalize_subtab(rule.sub_tab or "")
            if canonical_tab == "Daily" and (
                all_daily_exhausted or sub_key in exhausted_daily_subtabs
            ):
                self.logger.debug(
                    f"[Tune-up] Skipping Daily rule {rule.item!r} (Today's Limit exhausted)"
                )
                continue

            if (
                not _is_partial_ore_tab(canonical_tab)
                and self.tracker is not None
                and self.cfg.use_tracker
            ):
                known_cost = self.tracker.get_known_cost(canonical_tab, rule.sub_tab, rule.item)
                if known_cost is not None and known_cost > ore:
                    self.logger.debug(
                        f"[Tune-up | Ore: {ore}] Pre-skipping {rule.item!r} (known cost={known_cost} > {ore})"
                    )
                    continue

            prev_tab = assumed_tab
            frame, assumed_tab, tab_changed = self._navigate_tab(
                canonical_tab, frame, assumed_tab, hwnd, client_size, capture_fn
            )
            if frame is None:
                return -1
            if tab_changed or assumed_tab != prev_tab:
                assumed_subtab = None
            if assumed_tab != canonical_tab:
                continue

            if rule.sub_tab is not None:
                frame, assumed_subtab = self._navigate_subtab(
                    rule.sub_tab, frame, assumed_subtab, hwnd, client_size, capture_fn
                )
                if frame is None:
                    return -1

            if canonical_tab == "Daily":
                limit = self.read_daily_limit(frame)
                if limit is not None and limit[0] <= 0:
                    if self._record_daily_exhaustion(
                        ore, rule, sub_key, limit, exhausted_daily_subtabs
                    ):
                        all_daily_exhausted = True
                    continue

            effective_mode = rule.spend_mode if rule.spend_mode is not None else self.cfg.spend_mode
            mult_ok, frame, target_mult = self._prepare_rule_multiplier(
                canonical_tab,
                effective_mode,
                frame,
                hwnd,
                client_size,
                capture_fn,
                unavailable_mult_tabs,
            )
            if frame is None:
                return -1
            if not mult_ok:
                continue

            ore = self._spend_rule_loop(
                rule=rule,
                rule_key=rule_key,
                canonical_tab=canonical_tab,
                target_mult=target_mult,
                initial_ore=ore,
                initial_frame=frame,
                hwnd=hwnd,
                client_size=client_size,
                capture_fn=capture_fn,
                session_lvmax=session_lvmax,
            )
            if ore < 0:
                return -1
            if self._last_capture is not None:
                frame = self._last_capture
            if canonical_tab == "Daily":
                limit = self.read_daily_limit(frame)
                if limit is not None and limit[0] <= 0:
                    if self._record_daily_exhaustion(
                        ore, rule, sub_key, limit, exhausted_daily_subtabs
                    ):
                        all_daily_exhausted = True

        if ore > 0 and self.cfg.sweep_type_gear_fallback:
            ore = self._sweep_remaining_ore(
                ore=ore,
                frame=frame,
                assumed_tab=assumed_tab,
                assumed_subtab=assumed_subtab,
                hwnd=hwnd,
                client_size=client_size,
                capture_fn=capture_fn,
                session_lvmax=session_lvmax,
                unavailable_mult_tabs=unavailable_mult_tabs,
            )
            if ore < 0:
                return -1

        return self._finish_with_done(ore, hwnd, client_size)

    def _sweep_remaining_ore(
        self,
        *,
        ore: int,
        frame: np.ndarray,
        assumed_tab: str | None,
        assumed_subtab: str | None,
        hwnd: int,
        client_size: tuple[int, int],
        capture_fn: Callable[[], np.ndarray | None],
        session_lvmax: set[tuple[str, str, str]],
        unavailable_mult_tabs: set[tuple[str, str]],
    ) -> int:
        """Fallback sweep across Type Gear sub-tabs so zero Ore is left unspent."""
        self.logger.status(
            f"[Tune-up | Ore: {ore}] Priority queue finished with Ore={ore} -> sweeping Type Gear"
        )
        for sub_tab in ("Physical", "EN", "Agile"):
            if ore <= 0:
                break
            prev_tab = assumed_tab
            frame, assumed_tab, tab_changed = self._navigate_tab(
                "Type Gear", frame, assumed_tab, hwnd, client_size, capture_fn
            )
            if frame is None:
                return -1
            if tab_changed or assumed_tab != prev_tab:
                assumed_subtab = None
            if assumed_tab != "Type Gear":
                break

            frame, assumed_subtab = self._navigate_subtab(
                sub_tab, frame, assumed_subtab, hwnd, client_size, capture_fn
            )
            if frame is None:
                return -1

            mult_ok, frame, target_mult = self._prepare_rule_multiplier(
                "Type Gear",
                self.cfg.spend_mode,
                frame,
                hwnd,
                client_size,
                capture_fn,
                unavailable_mult_tabs,
            )
            if frame is None:
                return -1
            if not mult_ok:
                continue

            live_cards = self._inspect_live_cards(self._get_live_state(), screen_size=client_size)
            cards = live_cards if live_cards else self.inspect_cards(frame)
            for card in cards:
                if ore <= 0:
                    break
                if card.button_state != "action" or "type " not in card.title.lower():
                    continue
                fallback_rule = TuneUpRule(tab="Type Gear", sub_tab=sub_tab, item=card.title)
                rule_key = ("type gear", sub_tab.lower(), _normalize_text(card.title))
                if rule_key in session_lvmax:
                    continue
                ore = self._spend_rule_loop(
                    rule=fallback_rule,
                    rule_key=rule_key,
                    canonical_tab="Type Gear",
                    target_mult=target_mult,
                    initial_ore=ore,
                    initial_frame=frame,
                    hwnd=hwnd,
                    client_size=client_size,
                    capture_fn=capture_fn,
                    session_lvmax=session_lvmax,
                )
                if ore < 0:
                    return -1
                if self._last_capture is not None:
                    frame = self._last_capture

        if ore > 0:
            self.logger.status(
                f"[Tune-up | Ore: {ore}] Nothing left to spend (all items maxed or Daily claimed) -> skipping remaining Ore={ore}"
            )
        return ore

    def _has_live_unmaxed_target(
        self,
        live_options: list[dict[str, Any]] | None,
        ore: int,
    ) -> bool:
        """Return True when live MemoryDB options show an unmaxed/available configured target."""
        if not live_options:
            return False
        for rule in self.cfg.priority_queue:
            if rule.target_mode == "skip":
                continue
            canon = _canonical_tab_name(rule.tab)
            if canon is None:
                continue
            opt = self._match_live_option(rule, canon, live_options)
            if opt is None:
                continue
            cur_lv = opt.get("current_level")
            max_lv = opt.get("max_level")
            rem_lim = opt.get("remaining_limit")
            cost_x1 = opt.get("cost_x1")
            if isinstance(rem_lim, int) and not isinstance(rem_lim, bool) and rem_lim <= 0:
                continue
            if (
                isinstance(cur_lv, int)
                and not isinstance(cur_lv, bool)
                and isinstance(max_lv, int)
                and not isinstance(max_lv, bool)
                and max_lv > 0
                and cur_lv >= max_lv
            ):
                continue
            if (
                rule.target_mode == "level"
                and rule.target_level > 0
                and isinstance(cur_lv, int)
                and not isinstance(cur_lv, bool)
                and cur_lv >= rule.target_level
            ):
                continue
            min_spend_cost = _option_min_spend_cost(opt)
            if min_spend_cost is not None and min_spend_cost > ore:
                continue
            return True

        if self.cfg.sweep_type_gear_fallback:
            for opt in live_options:
                if not isinstance(opt, dict) or opt.get("kind") != "type_gear":
                    continue
                cur_lv = opt.get("current_level")
                max_lv = opt.get("max_level")
                min_spend_cost = _option_min_spend_cost(opt)
                if (
                    isinstance(cur_lv, int)
                    and not isinstance(cur_lv, bool)
                    and isinstance(max_lv, int)
                    and not isinstance(max_lv, bool)
                    and max_lv > 0
                    and cur_lv < max_lv
                    and not (min_spend_cost is not None and min_spend_cost > ore)
                ):
                    return True
        return False

    def _all_targets_done_in_tracker(self) -> bool:
        if self.tracker is None:
            return False
        for rule in self.cfg.priority_queue:
            canon = _canonical_tab_name(rule.tab)
            if canon is None:
                continue
            if not self.tracker.is_item_done(
                canon,
                rule.sub_tab,
                rule.item,
                target_mode=rule.target_mode,
                target_level=rule.target_level,
            ):
                return False
        if self.cfg.sweep_type_gear_fallback:
            for sub_tab in ("Physical", "EN", "Agile"):
                prefix = "Phys." if sub_tab == "Physical" else sub_tab
                for suffix in ("Sensor", "Actuator", "Battery", "Jet Engine"):
                    if not self.tracker.is_item_done(
                        "Type Gear", sub_tab, f"{prefix} Type {suffix}"
                    ):
                        return False
        return True

    def _spend_rule_loop(
        self,
        *,
        rule: TuneUpRule,
        rule_key: tuple[str, str, str],
        canonical_tab: str,
        target_mult: str,
        initial_ore: int,
        initial_frame: np.ndarray,
        hwnd: int,
        client_size: tuple[int, int],
        capture_fn: Callable[[], np.ndarray | None],
        session_lvmax: set[tuple[str, str, str]],
    ) -> int:
        ore = initial_ore
        start_ore = initial_ore
        frame = initial_frame
        self._last_capture = frame
        clicks_on_item = 0
        stepped_down = False
        first_level: str | None = None
        last_level: str | None = None

        while clicks_on_item < self.cfg.max_clicks_per_item and ore > 0:
            live_state = self._get_live_state()
            live_cards = self._inspect_live_cards(live_state, screen_size=client_size)
            cards = live_cards if live_cards else self.inspect_cards(frame)
            latest_ore = self._read_live_ore(frame, live_state=live_state)
            if latest_ore is not None:
                ore = latest_ore
            if ore <= 0:
                break

            card = _match_card_rule(cards, rule.item)
            if (
                card is None
                and canonical_tab == "Daily"
                and _normalize_subtab(rule.sub_tab or "") in ("disk", "unit")
                and len(cards) == 1
            ):
                card = cards[0]
            if card is None:
                self.logger.debug(
                    f"[Tune-up] Card {rule.item!r} not visible on tab '{canonical_tab}' "
                    f"(visible={[c.title for c in cards]})"
                )
                break

            if first_level is None:
                first_level = card.level_text
            last_level = card.level_text

            cur_lv, max_lv = parse_level_ratio(card.level_text)
            is_x1 = stepped_down or _normalize_multiplier(target_mult).lower() == "x1"
            recorded_cost = (
                card.cost
                if (card.cost is not None and card.cost > 0 and is_x1)
                else None
            )
            if self.tracker is not None and self.cfg.use_tracker:
                self.tracker.record_item(
                    canonical_tab,
                    rule.sub_tab,
                    rule.item,
                    current_lv=cur_lv,
                    max_lv=max_lv,
                    is_maxed=(card.button_state == "lvmax"),
                    last_cost=recorded_cost,
                )

            if (
                rule.target_mode == "level"
                and rule.target_level > 0
                and cur_lv is not None
                and cur_lv >= rule.target_level
            ):
                self.logger.status(
                    f"[Tune-up | Ore: {ore}] {rule.item} reached target Lv{rule.target_level} -> advancing"
                )
                break

            if card.button_state == "lvmax":
                session_lvmax.add(rule_key)
                self.logger.status(
                    f"[Tune-up | Ore: {ore}] {card.title} is LvMAX -> advancing"
                )
                break

            if card.button_state == "disabled":
                self.logger.status(
                    f"[Tune-up | Ore: {ore}] {card.title} is disabled ({card.level_text}) -> advancing"
                )
                break

            insufficient_cost = (
                not _is_partial_ore_tab(canonical_tab)
                and card.cost is not None
                and card.cost > ore
            )
            if card.button_state == "not_enough" or insufficient_cost:
                cur_mult = self._read_live_multiplier(frame)
                can_step_down = (
                    self.cfg.step_down_to_x1
                    and not stepped_down
                    and _normalize_multiplier(cur_mult).lower() != "x1"
                    and ore > 0
                )
                if can_step_down:
                    self.logger.status(
                        f"[Tune-up | Ore: {ore}] {card.title} insufficient at "
                        f"{cur_mult or target_mult} -> stepping down to x1"
                    )
                    stepped_down = True
                    ok, next_frame = self._ensure_rule_multiplier(
                        "x1", frame, hwnd, client_size, capture_fn
                    )
                    if next_frame is None:
                        return -1
                    frame = next_frame
                    self._last_capture = frame
                    if ok:
                        continue
                cost_note = f" (cost={card.cost} > {ore})" if insufficient_cost else ""
                self.logger.status(
                    f"[Tune-up | Ore: {ore}] Insufficient Ore for {card.title}{cost_note} -> advancing"
                )
                break

            if card.button_path and hasattr(self.input_ctrl, "click_button"):
                clicked = bool(
                    self.input_ctrl.click_button(
                        card.button_path, card.button_xy, client_size
                    )
                )
                if not clicked:
                    cooldown_sec = float(
                        getattr(self.input_ctrl, "cooldown_sec", 0.0) or 0.0
                    )
                    if self._settle_sec > 0.0 or cooldown_sec > 0.0:
                        self._sleep(max(0.25, self._settle_sec, cooldown_sec + 0.05))
                        clicked = bool(
                            self.input_ctrl.click_button(
                                card.button_path, card.button_xy, client_size
                            )
                        )
                if clicked:
                    if self._settle_sec > 0.0:
                        self._sleep(self._settle_sec)
                    next_frame = self._capture(capture_fn)
                else:
                    next_frame = None
            else:
                clicked, next_frame = self._click_and_capture(
                    hwnd, card.button_xy, client_size, capture_fn
                )
            if not clicked:
                self.logger.debug(
                    f"[Tune-up] Click suppressed on {card.title} at {card.button_xy}"
                )
                break
            if next_frame is None:
                return -1

            clicks_on_item += 1
            frame = next_frame

            if _has_insufficient_ore_toast(frame):
                self.logger.debug(
                    "[Tune-up] 'Not enough Tatsumiya Ore' toast detected -> waiting briefly"
                )
                if self._toast_wait_sec > 0.0:
                    self._sleep(self._toast_wait_sec)
                refreshed = self._capture(capture_fn)
                if refreshed is None:
                    return -1
                frame = refreshed

            post_ore = self._read_live_ore(frame)
            if post_ore is not None:
                ore = post_ore

        if clicks_on_item > 0 and (ore <= 0 or clicks_on_item >= self.cfg.max_clicks_per_item):
            final_cards = (
                self._inspect_live_cards(self._get_live_state(), screen_size=client_size)
                or self.inspect_cards(frame)
            )
            final_card = _match_card_rule(final_cards, rule.item)
            if final_card is not None and final_card.level_text:
                last_level = final_card.level_text

        if clicks_on_item > 0:
            lvl_span = (
                f" ({first_level} -> {last_level})"
                if first_level and last_level and first_level != last_level
                else (f" ({last_level})" if last_level else "")
            )
            self.logger.status(
                f"[Tune-up | Ore: {start_ore} -> {ore}] Upgraded {rule.item}"
                f"{lvl_span} in {clicks_on_item} click(s)"
            )
        if clicks_on_item >= self.cfg.max_clicks_per_item and (ore is None or ore > 0):
            self.logger.status(
                f"[Tune-up | Ore: {ore}] Hit max_clicks_per_item={self.cfg.max_clicks_per_item} "
                f"on {rule.item} -> advancing"
            )
        return ore


__all__ = ["ButtonState", "TuneUpCard", "TuneUpSpender"]
