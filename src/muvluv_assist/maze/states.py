"""Maze Dive screen state definitions and cropped OpenCV/RapidOCR classifier."""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum

import cv2
import numpy as np

from muvluv_assist.vision.matcher import (
    classify_button_color,
    has_close_x_top_right,
    has_pink_cta_bottom_right,
    has_skip_button,
    is_transition_frame,
)
from muvluv_assist.vision.ocr import OcrEngine, parse_int, parse_ratio
from muvluv_assist.vision.roi import (
    BOTTOM_RIGHT_CTA_BOX,
    EVENT_CHOICE_BOXES,
    HEADER_TITLE_BOX,
    ORE_PILL_BOX,
    PROGRESS_BOX,
    SIM_READY_BTN_BOX,
    SIM_STAGE_BOX,
    START_AREA_DIGITS_BOX,
    TOP_LEFT_BADGE_BOX,
    Box,
    crop_canonical,
)

# Secondary canonical ROIs used strictly for fast state disambiguation & summary extraction.
_RIGHT_VEIL_BOX = Box(550, 120, 1880, 880)
_PROMO_TITLE_BOX = Box(740, 185, 1180, 260)
_ACHIEVEMENTS_TITLE_BOX = Box(620, 40, 1300, 120)
_LEVEL_UP_BOX = Box(600, 175, 1320, 270)
_COMBAT_TOP_BOX = Box(1320, 5, 1780, 60)
_CAVE_ORE_BOX = Box(1585, 50, 1710, 105)
_SEARCH_PROGRESS_BOX = Box(740, 250, 1180, 360)
_SEARCH_ORE_BOX = Box(170, 480, 1180, 590)
_SPLIT_DARK_BOX = Box(1400, 10, 1860, 150)
_SPLIT_TITLE_BOX = Box(880, 165, 1300, 380)
_SHOP_TRANSMISSION_BOX = Box(130, 540, 440, 625)
_SUPPORT_TYPE_TITLE_BOX = Box(880, 220, 1480, 315)
_SUPPORT_CARD_JOIN_BOX = Box(960, 315, 1130, 390)
_VICTORY_BANNER_BOX = Box(50, 0, 1860, 350)
_VICTORY_REPORT_BOX = Box(380, 880, 720, 975)
_DEFEAT_CENTER_BOX = Box(450, 150, 1470, 650)
_DEFEAT_TOP_BANNER_BOX = Box(200, 10, 1720, 270)
_DEFEAT_RETRY_BOX = Box(1530, 880, 1890, 980)
_SIGNIN_ERROR_TITLE_BOX = Box(620, 190, 1300, 275)
_TITLE_TOUCH_BOX = Box(540, 810, 1380, 930)
_TITLE_LOGO_BOX = Box(180, 15, 620, 145)
_HOME_PROFILE_BOX = Box(135, 15, 630, 125)
_MAZE_MODE_NORMAL_BOX = Box(485, 690, 945, 815)

_OUTSIDE_BADGES = frozenset(
    {"group", "quest", "home", "episodes", "students", "items", "recruit", "shop"}
)
_VICTORY_RE = re.compile(r"\b(?:VI)?C?TORY\b")
_FINISH_RE = re.compile(r"\bFINISH\b")
_DEFEAT_KEYWORDS = ("DEFEAT", "DEFERT", "FAILED", "TRY AGAIN", "RETIRE")
_SEARCH_AREA_RE = re.compile(r"Area\s*(\d+)", re.IGNORECASE)
_OUTSIDE_BADGE_NODE_IDS: tuple[tuple[str, str], ...] = (
    ("home", "Home"),
    ("quest", "QuestTop"),
    ("episodes", "Episode"),
    ("students", "CharacterTopWindow"),
    ("items", "ItemList"),
    ("recruit", "Gacha"),
    ("shop", "ShopTopWindow"),
)


class ScreenState(str, Enum):
    """All recognized Maze Dive and outer-menu screen states."""

    TITLE_SCREEN = "TITLE_SCREEN"
    PROMO_POPUP = "PROMO_POPUP"
    OUTSIDE_MAZE = "OUTSIDE_MAZE"
    SIM_HUB = "SIM_HUB"
    SIM_STAGE = "SIM_STAGE"
    EXTRACURRICULAR = "EXTRACURRICULAR"
    IDLE_ACTIVITY = "IDLE_ACTIVITY"
    EXERCISES = "EXERCISES"
    LOBBY = "LOBBY"
    QUEST_PREP = "QUEST_PREP"
    COMBAT = "COMBAT"
    VICTORY = "VICTORY"
    DEFEAT = "DEFEAT"
    SELECT_RELIC = "SELECT_RELIC"
    SELECT_ROUTE = "SELECT_ROUTE"
    EVENT = "EVENT"
    REST = "REST"
    SHOP = "SHOP"
    WORKSHOP = "WORKSHOP"
    SUPPORT_TYPE = "SUPPORT_TYPE"
    SUPPORT_LIST = "SUPPORT_LIST"
    SELECT_HELPER = "SELECT_HELPER"
    SEARCH_RESULTS = "SEARCH_RESULTS"
    TUNE_UP = "TUNE_UP"
    TRANSITION = "TRANSITION"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class ScreenObservation:
    """Classified screen state paired with extracted area/progress/ore metadata."""

    state: ScreenState
    area: int | None = None
    progress: str | None = None
    ore: int | None = None
    header_text: str = ""
    node_id: str | None = None


def _is_right_veil_transition(bgr: np.ndarray) -> bool:
    """Detect polka-dot wipe transitions covering the right two-thirds of the viewport."""
    crop = crop_canonical(bgr, _RIGHT_VEIL_BOX)[:, :, :3]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(gray.mean()) > 215.0 and float(gray.std()) < 18.0


def _is_split_scene(bgr: np.ndarray) -> bool:
    """Return True for EVENT/REST split screens with a solid black right background."""
    dark_strip = crop_canonical(bgr, _SPLIT_DARK_BOX)[:, :, :3]
    if float(dark_strip.mean()) >= 18.0 or float(dark_strip.std()) >= 5.0:
        return False
    return has_pink_cta_bottom_right(bgr) or (
        classify_button_color(bgr, EVENT_CHOICE_BOXES[0]) == "white"
    )


def _has_defeat_keyword(text_upper: str) -> bool:
    if "SIGN IN FAILED" in text_upper or "CONNECTION FAILED" in text_upper:
        return False
    return any(keyword in text_upper for keyword in _DEFEAT_KEYWORDS)


def _parse_search_area(prog_text: str) -> int | None:
    match = _SEARCH_AREA_RE.search(prog_text)
    if match is not None:
        return int(match.group(1))
    stripped_ratio = re.sub(r"\d+\s*/\s*\d+", "", prog_text)
    return parse_int(stripped_ratio)


def _has_explore_cta(
    bgr: np.ndarray,
    read_text_cached: Callable[[Box], str],
) -> bool:
    """Return True when the bottom-right CTA displays `Explore` (Maze Party Setup)."""
    if "explore" in read_text_cached(SIM_READY_BTN_BOX).lower():
        return True
    if has_pink_cta_bottom_right(bgr):
        return "explore" in read_text_cached(BOTTOM_RIGHT_CTA_BOX).lower()
    return False


def _outside_badge_node_id(badge_tokens: set[str]) -> str | None:
    if "main" in badge_tokens and "quest" in badge_tokens:
        return "MainQuest"
    for token, node_id in _OUTSIDE_BADGE_NODE_IDS:
        if token in badge_tokens:
            return node_id
    return None


def _classify_victory_banner(
    bgr: np.ndarray,
    read_text_cached: Callable[[Box], str],
) -> ScreenObservation | None:
    if not has_pink_cta_bottom_right(bgr):
        return None
    victory_banner = read_text_cached(_VICTORY_BANNER_BOX)
    banner_upper = victory_banner.upper()
    if _FINISH_RE.search(banner_upper):
        return ScreenObservation(
            state=ScreenState.VICTORY,
            header_text=victory_banner,
            node_id="ResultFinish",
        )
    if _VICTORY_RE.search(banner_upper):
        return ScreenObservation(
            state=ScreenState.VICTORY,
            header_text=victory_banner,
            node_id="ResultVictory",
        )
    if "battle report" in read_text_cached(_VICTORY_REPORT_BOX).lower():
        return ScreenObservation(
            state=ScreenState.VICTORY,
            header_text="VICTORY",
            node_id="ResultVictory",
        )
    return None


def _classify_banner_state(
    bgr: np.ndarray,
    read_text_cached: Callable[[Box], str],
) -> ScreenObservation | None:
    """Check full-width victory/defeat banners before falling back to EVENT or UNKNOWN."""
    victory_obs = _classify_victory_banner(bgr, read_text_cached)
    if victory_obs is not None:
        return victory_obs

    defeat_banner = read_text_cached(_DEFEAT_CENTER_BOX)
    if _has_defeat_keyword(defeat_banner.upper()):
        return ScreenObservation(
            state=ScreenState.DEFEAT,
            header_text=defeat_banner,
            node_id="ResultDefeat",
        )
    defeat_top = read_text_cached(_DEFEAT_TOP_BANNER_BOX)
    if _has_defeat_keyword(defeat_top.upper()):
        return ScreenObservation(
            state=ScreenState.DEFEAT,
            header_text=defeat_top,
            node_id="ResultDefeat",
        )
    if (
        "RETRY" in read_text_cached(_DEFEAT_RETRY_BOX).upper()
        and "BATTLE REPORT" in read_text_cached(_VICTORY_REPORT_BOX).upper()
    ):
        return ScreenObservation(
            state=ScreenState.DEFEAT,
            header_text="DEFEAT",
            node_id="ResultDefeat",
        )
    return None


def classify_screen(
    bgr: np.ndarray,
    ocr: OcrEngine,
    prev_bgr: np.ndarray | None = None,
) -> ScreenObservation:
    """Classify the current game screenshot using OpenCV guards and cached cropped OCR."""
    if is_transition_frame(bgr, prev_bgr=prev_bgr) or _is_right_veil_transition(bgr):
        return ScreenObservation(state=ScreenState.TRANSITION)

    text_cache: dict[tuple[Box, bool], str] = {}
    int_cache: dict[Box, int | None] = {}

    def read_text_cached(box: Box, enhance: bool = True) -> str:
        key = (box, enhance)
        if key not in text_cache:
            text_cache[key] = ocr.read_text(crop_canonical(bgr, box), enhance=enhance)
        return text_cache[key]

    def read_int_cached(box: Box) -> int | None:
        if box not in int_cache:
            int_cache[box] = ocr.read_int(crop_canonical(bgr, box))
        return int_cache[box]

    # Promo overlays can sit on top of Lobby ("Maze Dive" badge still visible behind them).
    if has_close_x_top_right(bgr):
        if "normal" in read_text_cached(_MAZE_MODE_NORMAL_BOX).lower():
            return ScreenObservation(
                state=ScreenState.OUTSIDE_MAZE,
                header_text="Maze Mode",
                node_id="MazeTopWindow",
            )
        promo_title = read_text_cached(_PROMO_TITLE_BOX)
        return ScreenObservation(
            state=ScreenState.PROMO_POPUP,
            header_text=promo_title or "PROMO",
        )

    ach_title = read_text_cached(_ACHIEVEMENTS_TITLE_BOX).strip().lower()
    if "achievements unlocked" in ach_title:
        return ScreenObservation(
            state=ScreenState.PROMO_POPUP,
            header_text="Achievements Unlocked",
        )
    if ach_title == "info":
        return ScreenObservation(
            state=ScreenState.PROMO_POPUP,
            header_text="Info",
        )

    header = read_text_cached(HEADER_TITLE_BOX)
    header_upper = header.upper()
    if "PURCHASED" in header_upper:
        return ScreenObservation(state=ScreenState.PROMO_POPUP, header_text="Purchased")

    if has_skip_button(bgr):
        combat_hdr = read_text_cached(_COMBAT_TOP_BOX)
        return ScreenObservation(
            state=ScreenState.COMBAT,
            header_text=combat_hdr or "SKIP",
            node_id="Combat",
        )

    badge = read_text_cached(TOP_LEFT_BADGE_BOX)
    badge_lower = badge.lower()
    badge_tokens = set(re.findall(r"[a-z]+", badge_lower))
    if "select helper" in badge_lower:
        return ScreenObservation(state=ScreenState.SELECT_HELPER, header_text=badge)
    if "tune-up" in badge_lower or "tune up" in badge_lower:
        return ScreenObservation(
            state=ScreenState.TUNE_UP,
            ore=read_int_cached(ORE_PILL_BOX),
            header_text=badge,
            node_id="MazeTuneUp",
        )
    if "battle simulation" in badge_lower:
        ready_text = read_text_cached(SIM_READY_BTN_BOX).lower()
        if "ready" in ready_text:
            return ScreenObservation(
                state=ScreenState.SIM_STAGE,
                area=read_int_cached(SIM_STAGE_BOX),
                header_text=badge,
                node_id="SimulateStageSelection",
            )
        return ScreenObservation(
            state=ScreenState.SIM_HUB,
            header_text=badge,
            node_id="Simulate",
        )
    if (
        "quest preparation" in badge_lower
        or ("quest" in badge_tokens and ("prep" in badge_lower or "party" in badge_lower))
    ):
        return ScreenObservation(
            state=ScreenState.QUEST_PREP,
            header_text=badge,
            node_id="QuestPreparation",
        )
    if "maze dive" in badge_lower:
        if has_pink_cta_bottom_right(bgr) and _has_explore_cta(bgr, read_text_cached):
            return ScreenObservation(
                state=ScreenState.QUEST_PREP,
                header_text=badge,
                node_id="QuestPreparation",
            )
        return ScreenObservation(
            state=ScreenState.LOBBY,
            area=read_int_cached(START_AREA_DIGITS_BOX),
            header_text=badge,
            node_id="MazeTop",
        )
    if "extracurricular" in badge_lower:
        return ScreenObservation(
            state=ScreenState.EXTRACURRICULAR,
            header_text=badge,
            node_id="VolunteerWindow",
        )
    if "tactical exercises" in badge_lower or "exercises" in badge_lower:
        if has_pink_cta_bottom_right(bgr) and (
            _FINISH_RE.search(header_upper)
            or _FINISH_RE.search(read_text_cached(_VICTORY_BANNER_BOX).upper())
        ):
            return ScreenObservation(
                state=ScreenState.VICTORY,
                header_text="FINISH",
                node_id="ResultFinish",
            )
        return ScreenObservation(
            state=ScreenState.EXERCISES,
            header_text=badge,
            node_id="SchoolTacticalExercise",
        )
    if badge_tokens & _OUTSIDE_BADGES:
        # Never classify Maze Party Setup (`Explore` CTA visible) as Quest Hub / OUTSIDE_MAZE.
        if ("quest" in badge_tokens or has_pink_cta_bottom_right(bgr)) and _has_explore_cta(
            bgr, read_text_cached
        ):
            return ScreenObservation(
                state=ScreenState.QUEST_PREP,
                header_text=badge,
                node_id="QuestPreparation",
            )
        return ScreenObservation(
            state=ScreenState.OUTSIDE_MAZE,
            header_text=badge,
            node_id=_outside_badge_node_id(badge_tokens),
        )

    for title, cave_state, cave_node_id in (
        ("SELECT RELIC", ScreenState.SELECT_RELIC, "MazeRelicSelection"),
        ("SELECT ROUTE", ScreenState.SELECT_ROUTE, "MazeRouteSelection"),
    ):
        if title in header_upper:
            return ScreenObservation(
                state=cave_state,
                progress=parse_ratio(read_text_cached(PROGRESS_BOX)),
                ore=read_int_cached(_CAVE_ORE_BOX),
                header_text=title,
                node_id=cave_node_id,
            )
    if "SEARCH RESULTS" in header_upper:
        prog_text = read_text_cached(_SEARCH_PROGRESS_BOX)
        ore_text = read_text_cached(_SEARCH_ORE_BOX, enhance=False)
        return ScreenObservation(
            state=ScreenState.SEARCH_RESULTS,
            area=_parse_search_area(prog_text),
            progress=parse_ratio(prog_text),
            ore=parse_int(ore_text),
            header_text="SEARCH RESULTS",
            node_id="MazeSearchResults",
        )

    home_profile = read_text_cached(_HOME_PROFILE_BOX).lower()
    if "rank" in home_profile and ("power" in home_profile or "total" in home_profile):
        return ScreenObservation(
            state=ScreenState.OUTSIDE_MAZE,
            header_text="Home",
            node_id="Home",
        )

    signin_err = read_text_cached(_SIGNIN_ERROR_TITLE_BOX).lower()
    if "sign in failed" in signin_err or "connection failed" in signin_err:
        return ScreenObservation(
            state=ScreenState.TITLE_SCREEN,
            header_text="Sign in failed",
            node_id="Title",
        )
    if _has_defeat_keyword(header_upper):
        return ScreenObservation(
            state=ScreenState.DEFEAT,
            header_text=header,
            node_id="ResultDefeat",
        )
    if _FINISH_RE.search(header_upper) and (
        has_pink_cta_bottom_right(bgr)
        or "battle report" in read_text_cached(_VICTORY_REPORT_BOX).lower()
    ):
        return ScreenObservation(
            state=ScreenState.VICTORY,
            header_text=header,
            node_id="ResultFinish",
        )
    if "VICTORY" in header_upper:
        return ScreenObservation(
            state=ScreenState.VICTORY,
            header_text=header,
            node_id="ResultVictory",
        )

    if _is_split_scene(bgr):
        split_title = read_text_cached(_SPLIT_TITLE_BOX)
        split_lower = split_title.lower()
        if "breather" in split_lower or "rest" in split_lower:
            return ScreenObservation(
                state=ScreenState.REST,
                header_text=split_title,
                node_id="MazeRest",
            )
        if not split_title:
            choice1 = read_text_cached(EVENT_CHOICE_BOXES[0])
            if "rest" in choice1.lower():
                return ScreenObservation(
                    state=ScreenState.REST,
                    header_text=choice1,
                    node_id="MazeRest",
                )
        # Guard against dark-backed DEFEAT/VICTORY banners shadowing EVENT.
        banner_obs = _classify_banner_state(bgr, read_text_cached)
        if banner_obs is not None:
            return banner_obs
        return ScreenObservation(
            state=ScreenState.EVENT,
            header_text=split_title,
            node_id="MazeEvent",
        )

    victory_obs = _classify_victory_banner(bgr, read_text_cached)
    if victory_obs is not None:
        return victory_obs

    if "transmission" in read_text_cached(_SHOP_TRANSMISSION_BOX).lower():
        return ScreenObservation(
            state=ScreenState.SHOP,
            ore=read_int_cached(ORE_PILL_BOX),
            header_text="TRANSMISSION",
            node_id="MazeShop",
        )

    if "join" in read_text_cached(_SUPPORT_CARD_JOIN_BOX).lower():
        return ScreenObservation(
            state=ScreenState.SUPPORT_LIST,
            ore=read_int_cached(ORE_PILL_BOX),
            header_text="SUPPORT",
        )

    support_title = read_text_cached(_SUPPORT_TYPE_TITLE_BOX)
    support_lower = support_title.lower()
    if "select type" in support_lower or "for support" in support_lower:
        return ScreenObservation(
            state=ScreenState.SUPPORT_TYPE,
            ore=read_int_cached(ORE_PILL_BOX),
            header_text=support_title,
        )

    banner_obs = _classify_banner_state(bgr, read_text_cached)
    if banner_obs is not None:
        return banner_obs

    combat_hdr = read_text_cached(_COMBAT_TOP_BOX)
    if "TURN" in combat_hdr.upper() or "QUEST" in combat_hdr.upper():
        return ScreenObservation(
            state=ScreenState.COMBAT,
            header_text=combat_hdr,
            node_id="Combat",
        )

    title_touch = read_text_cached(_TITLE_TOUCH_BOX).lower()
    if "touch to start" in title_touch:
        return ScreenObservation(
            state=ScreenState.TITLE_SCREEN,
            header_text="TOUCH TO START",
            node_id="Title",
        )
    title_logo = read_text_cached(_TITLE_LOGO_BOX).lower()
    if "girls" in title_logo and "garden" in title_logo:
        return ScreenObservation(
            state=ScreenState.TITLE_SCREEN,
            header_text="TOUCH TO START",
            node_id="Title",
        )

    level_up_text = read_text_cached(_LEVEL_UP_BOX)
    if "LEVELUP" in level_up_text.replace(" ", "").upper():
        return ScreenObservation(state=ScreenState.PROMO_POPUP, header_text="LEVEL UP")

    if has_pink_cta_bottom_right(bgr) and _has_explore_cta(bgr, read_text_cached):
        return ScreenObservation(
            state=ScreenState.QUEST_PREP,
            header_text=badge or "Explore",
            node_id="QuestPreparation",
        )

    return ScreenObservation(state=ScreenState.UNKNOWN, header_text=header or badge)
