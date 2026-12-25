"""Direct-Bridge Unity UI Navigation Graph & live button resolver."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from muvluv_assist.maze.states import ScreenState
from muvluv_assist.vision.roi import CANONICAL_SIZE


_SIM_TOWER_BUTTON_NAMES: dict[str, str] = {
    "button variant attribute all": "all_attributes",
    "button variant attribute aggressive": "aggressive",
    "button variant attribute smart": "smart",
    "button variant attribute shy": "shy",
    "button variant attribute cute": "cute",
}

_VOLUNTEER_CARD_RE = re.compile(r"volunteerscrollview[^/]*/content/[^/]+/button$")

_NAV_KEY_ALIASES: dict[str, str] = {
    "Start": "Title",
    "Battle": "Combat",
}

_NON_BATTLE_SKIP_TOKENS: tuple[str, ...] = (
    "episode",
    "story",
    "scenario",
    "gacha",
    "idleactivity",
    "timesaving",
    "cutscene",
    "dialogue",
)
_NON_BATTLE_SKIP_NODES: frozenset[str] = frozenset(
    {"Episode", "Gacha", "IdleActivityWindow", "Home", "QuestTop", "Scenario"}
)
_NON_VOLUNTEER_TOKENS: tuple[str, ...] = ("mission", "present", "mail", "gift")
_NON_VOLUNTEER_NODES: frozenset[str] = frozenset({"Mission", "EventMission", "PresentBox"})

_NODE_TO_SCREEN_STATE: dict[str, ScreenState] = {
    "Title": ScreenState.TITLE_SCREEN,
    "Home": ScreenState.OUTSIDE_MAZE,
    "QuestTop": ScreenState.OUTSIDE_MAZE,
    "MainQuest": ScreenState.OUTSIDE_MAZE,
    "Scenario": ScreenState.OUTSIDE_MAZE,
    "Episode": ScreenState.OUTSIDE_MAZE,
    "Friend": ScreenState.OUTSIDE_MAZE,
    "Gacha": ScreenState.OUTSIDE_MAZE,
    "ItemList": ScreenState.OUTSIDE_MAZE,
    "Mission": ScreenState.OUTSIDE_MAZE,
    "EventMission": ScreenState.OUTSIDE_MAZE,
    "ChallengeEvent": ScreenState.OUTSIDE_MAZE,
    "MazeTopWindow": ScreenState.OUTSIDE_MAZE,
    "ShopTopWindow": ScreenState.OUTSIDE_MAZE,
    "MenuWindow": ScreenState.OUTSIDE_MAZE,
    "SystemSettingWindow": ScreenState.OUTSIDE_MAZE,
    "CharacterTopWindow": ScreenState.OUTSIDE_MAZE,
    "VolunteerWindow": ScreenState.EXTRACURRICULAR,
    "VolunteerBulkActivityWindow": ScreenState.EXTRACURRICULAR,
    "IdleActivityWindow": ScreenState.IDLE_ACTIVITY,
    "Simulate": ScreenState.SIM_HUB,
    "SimulateStageSelection": ScreenState.SIM_STAGE,
    "SchoolTacticalExercise": ScreenState.EXERCISES,
    "MazeTop": ScreenState.LOBBY,
    "QuestPreparation": ScreenState.QUEST_PREP,
    "AutoPartyWindow": ScreenState.QUEST_PREP,
    "PartyBuffDetailWindow": ScreenState.QUEST_PREP,
    "Combat": ScreenState.COMBAT,
    "ResultVictory": ScreenState.VICTORY,
    "ResultDefeat": ScreenState.DEFEAT,
    "ResultFinish": ScreenState.VICTORY,
    "MazeRelicSelection": ScreenState.SELECT_RELIC,
    "MazeRouteSelection": ScreenState.SELECT_ROUTE,
    "MazeEvent": ScreenState.EVENT,
    "MazeRest": ScreenState.REST,
    "MazeShop": ScreenState.SHOP,
    "MazeWorkshop": ScreenState.SHOP,
    "MazeItemSelection": ScreenState.SELECT_RELIC,
    "MazeTuneUp": ScreenState.TUNE_UP,
    "MazeSearchResults": ScreenState.SEARCH_RESULTS,
    "RewardModalWindow": ScreenState.PROMO_POPUP,
    "TextModalWindow": ScreenState.PROMO_POPUP,
    "News": ScreenState.PROMO_POPUP,
    "NewsPopWindow": ScreenState.PROMO_POPUP,
    "JointTacticTopWindow": ScreenState.OUTSIDE_MAZE,
    "HelpWindow": ScreenState.PROMO_POPUP,
    "TipsTextureWindow": ScreenState.PROMO_POPUP,
    "UserProfileWindow": ScreenState.PROMO_POPUP,
    "ClearPlayerWindow": ScreenState.PROMO_POPUP,
    "ItemDetailWindow": ScreenState.PROMO_POPUP,
    "SearchWindow": ScreenState.PROMO_POPUP,
    "SortFilterWindow": ScreenState.PROMO_POPUP,
    "CharacterRoleTipsWindow": ScreenState.PROMO_POPUP,
    "OrganizationListWindow": ScreenState.PROMO_POPUP,
}

_MAZE_PHASE_NODES: dict[str, tuple[ScreenState, str]] = {
    "RelicSelection": (ScreenState.SELECT_RELIC, "MazeRelicSelection"),
    "RouteSelection": (ScreenState.SELECT_ROUTE, "MazeRouteSelection"),
    "SearchResults": (ScreenState.SEARCH_RESULTS, "MazeSearchResults"),
    "TuneUp": (ScreenState.TUNE_UP, "MazeTuneUp"),
    "EncounterDecision": (ScreenState.EVENT, "MazeEvent"),
    "EncounterOutcome": (ScreenState.EVENT, "MazeEvent"),
    "Shop": (ScreenState.SHOP, "MazeShop"),
    "ItemSelection": (ScreenState.SELECT_RELIC, "MazeItemSelection"),
    "Workshop": (ScreenState.SHOP, "MazeWorkshop"),
}


def normalize_nav_key(raw_key: str | None) -> str | None:
    """Normalize a Unity GameNavigator key into a canonical `ui_graph_map.json` node ID."""
    if raw_key is None or not isinstance(raw_key, str):
        return None
    key = raw_key.strip()
    if not key:
        return None
    if key.lower().startswith("gameui/"):
        key = key[7:].strip()
    if not key:
        return None
    return _NAV_KEY_ALIASES.get(key, key)


@dataclass(frozen=True)
class UiNodeMatch:
    """Resolved screen state and live Unity button coordinates from `GET /ui`."""

    state: ScreenState | None
    buttons: dict[str, tuple[int, int]] = field(default_factory=dict)
    raw_by_text: dict[str, tuple[int, int]] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    button_paths: dict[str, str] = field(default_factory=dict)
    node_id: str | None = None
    nav_stack: tuple[str, ...] = ()
    window_stack: tuple[str, ...] = ()
    in_transition: bool = False
    battle_type: str | None = None


@dataclass(frozen=True)
class _UiContext:
    """Order-independent window flags extracted before mapping button roles."""

    has_auto_party: bool
    has_volunteer_window: bool
    has_volunteer_bulk: bool
    has_idle_activity: bool
    has_reward_modal: bool
    has_modal: bool
    has_result_nav: bool
    has_exercises_ui: bool
    has_maze_mode_window: bool
    has_outcome_container: bool
    has_main_quest_ui: bool
    has_scenario_ui: bool
    has_news_pop: bool = False
    has_joint_tactic: bool = False


def _parse_int_text(txt: str) -> int | None:
    digits = txt.replace(",", "")
    return int(digits) if digits.isdigit() else None


def _canvas_order(btn: dict[str, Any]) -> int:
    val = btn.get("canvas_order")
    return val if isinstance(val, int) and not isinstance(val, bool) else 0


def _extract_nav_stack(items: Any) -> tuple[str, ...]:
    if not isinstance(items, list):
        return ()
    out: list[str] = []
    for item in items:
        raw = item.get("key") if isinstance(item, dict) else item
        norm = normalize_nav_key(raw if isinstance(raw, str) else None)
        if norm:
            out.append(norm)
    return tuple(out)


def _resolve_maze_phase(
    maze_phase: str,
    mapped: dict[str, tuple[int, int]],
    *,
    has_outcome_container: bool = False,
) -> tuple[ScreenState, str]:
    if has_outcome_container or maze_phase == "EncounterOutcome":
        return ScreenState.EVENT, "MazeEvent"
    if maze_phase == "EncounterDecision" and "rest" in mapped:
        return ScreenState.REST, "MazeRest"
    return _MAZE_PHASE_NODES[maze_phase]


def _resolve_maze_buttons_fallback(
    mapped: dict[str, tuple[int, int]],
) -> tuple[ScreenState, str] | None:
    if "rest" in mapped:
        return ScreenState.REST, "MazeRest"
    if "take_ore" in mapped:
        return ScreenState.EVENT, "MazeEvent"
    if "leave" in mapped:
        return ScreenState.SHOP, "MazeShop"
    if "select_route" in mapped:
        return ScreenState.SELECT_ROUTE, "MazeRouteSelection"
    return None


def _extract_entries_and_context(
    btns: list[Any],
    screen_size: tuple[int, int] | None = None,
) -> tuple[list[tuple[int, int, str, str, str, str]], _UiContext]:
    entries: list[tuple[int, int, str, str, str, str]] = []
    has_auto_party = False
    has_volunteer_window = False
    has_volunteer_bulk = False
    has_idle_activity = False
    has_reward_modal = False
    has_raw_modal = False
    has_result_nav = False
    has_exercises_ui = False
    has_maze_mode_window = False
    has_outcome_container = False
    has_main_quest_ui = False
    has_scenario_ui = False
    has_news_pop = False
    has_joint_tactic = False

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

    ordered_btns = sorted(
        (b for b in btns if isinstance(b, dict)),
        key=lambda b: -_canvas_order(b),
    )

    for b in ordered_btns:
        x = b.get("x")
        y = b.get("y")
        if not isinstance(x, int) or not isinstance(y, int):
            continue
        if scale_x != 1.0 or scale_y != 1.0:
            x = int(round(x * scale_x))
            y = int(round(y * scale_y))
        txt = str(b.get("text") or "").strip().lower()
        name = str(b.get("name") or "").strip().lower()
        raw_path = str(b.get("path") or "").strip()
        path = raw_path.lower()
        entries.append((x, y, txt, name, path, raw_path))

        if "autopartywindow" in path or "autopartymodalframe" in path:
            has_auto_party = True
        if "volunteerbulkactivitywindow" in path:
            has_volunteer_bulk = True
        elif "volunteerwindow" in path or "volunteerscrollview" in path:
            has_volunteer_window = True
        if "idleactivitywindow" in path or "idleactivitymodalframe" in path:
            has_idle_activity = True
        if "mazetopwindow" in path:
            has_maze_mode_window = True
        if "rewardmodalwindow" in path:
            has_reward_modal = True
        elif "modalframe" in path or "dialogclosebutton" in name:
            has_raw_modal = True
        if "result navigation" in path:
            has_result_nav = True
        if "newspopwindow" in path:
            has_news_pop = True
        if "jointtactictopwindow" in path:
            has_joint_tactic = True
        if "outcomecontainer" in path:
            has_outcome_container = True
        if "schooltacticalexercise" in path or name in (
            "scale button variant preparation",
            "scale button variant exchange",
            "scale button variant ranking",
        ):
            has_exercises_ui = True
        if (
            "scale button variant mainqueststandby" in path
            or "change difficulity button container" in path
            or "normalmapcomponent" in path
            or "hardmapcomponent" in path
            or "hardrankingbutton" in path
        ):
            has_main_quest_ui = True
        if (
            "gameui/scenario/" in path
            or "menu/menubuttons/container/skipbutton" in path
            or "ui/choce/container/choiceelement" in path
        ):
            has_scenario_ui = True

    # Volunteer, VolunteerBulk, IdleActivity, AutoParty, and MazeTopWindow all contain
    # ModalFrame / DialogCloseButton nodes; never classify them as PROMO_POPUP
    # unless an actual RewardModalWindow sits on top.
    is_non_promo_window = (
        has_auto_party
        or has_volunteer_window
        or has_volunteer_bulk
        or has_idle_activity
        or has_maze_mode_window
        or has_joint_tactic
    )
    ctx = _UiContext(
        has_auto_party=has_auto_party,
        has_volunteer_window=has_volunteer_window,
        has_volunteer_bulk=has_volunteer_bulk,
        has_idle_activity=has_idle_activity,
        has_reward_modal=has_reward_modal,
        has_modal=has_reward_modal or (has_raw_modal and not is_non_promo_window),
        has_result_nav=has_result_nav,
        has_exercises_ui=has_exercises_ui,
        has_maze_mode_window=has_maze_mode_window,
        has_outcome_container=has_outcome_container,
        has_main_quest_ui=has_main_quest_ui,
        has_scenario_ui=has_scenario_ui,
        has_news_pop=has_news_pop,
        has_joint_tactic=has_joint_tactic,
    )
    return entries, ctx


def resolve_ui_graph(
    ui_payload: dict[str, Any] | None,
    state_payload: dict[str, Any] | None = None,
) -> UiNodeMatch:
    """Map a live `GET /ui` (+ optional `GET /state`) snapshot onto UI nodes."""
    if not isinstance(ui_payload, dict) or not ui_payload.get("ok"):
        return UiNodeMatch(state=None)

    btns = ui_payload.get("buttons") or []
    sw = ui_payload.get("screen_width") or ui_payload.get("width")
    sh = ui_payload.get("screen_height") or ui_payload.get("height")
    screen_size = (
        (int(sw), int(sh))
        if isinstance(sw, int)
        and not isinstance(sw, bool)
        and isinstance(sh, int)
        and not isinstance(sh, bool)
        and sw > 0
        and sh > 0
        else None
    )
    entries, ctx = _extract_entries_and_context(btns, screen_size=screen_size)

    raw_nav = ui_payload.get("nav")
    if not isinstance(raw_nav, dict) and isinstance(state_payload, dict):
        raw_nav = state_payload.get("nav")
    nav = raw_nav if isinstance(raw_nav, dict) else None
    nav_in_transition = bool(nav and nav.get("in_transition") is True)
    nav_stack = _extract_nav_stack(nav.get("ui_stack")) if nav else ()
    window_stack = _extract_nav_stack(nav.get("window_stack")) if nav else ()
    norm_active_window = normalize_nav_key(nav.get("active_window")) if nav else None
    norm_active_node = normalize_nav_key(nav.get("active_node")) if nav else None
    has_result_nav_active = ctx.has_result_nav or (ui_payload.get("has_result_nav") is True)

    by_text: dict[str, tuple[int, int]] = {}
    mapped: dict[str, tuple[int, int]] = {}
    button_paths: dict[str, str] = {}

    def _set_btn(key: str, pt: tuple[int, int], raw_path: str) -> None:
        mapped[key] = pt
        if raw_path:
            button_paths[key] = raw_path
        else:
            button_paths.pop(key, None)

    def _setdefault_btn(key: str, pt: tuple[int, int], raw_path: str) -> None:
        if key not in mapped:
            mapped[key] = pt
            if raw_path:
                button_paths[key] = raw_path

    sim_tower_stages: dict[str, int] = {}
    sim_stages: list[int] = []
    volunteer_cards_count = 0
    volunteer_refresh_cost: int | None = None
    idle_time_saving_cost: int | None = None
    is_scenario_ctx = norm_active_node == "Scenario" or ctx.has_scenario_ui
    scenario_choices: list[tuple[int, int, int, str]] = []
    has_mq_hard_marker = False
    has_mq_normal_marker = False
    mq_standby_txt: str | None = None

    for x, y, txt, name, path, raw_path in entries:
        if txt and txt not in by_text:
            by_text[txt] = (x, y)

        if _VOLUNTEER_CARD_RE.search(path):
            volunteer_cards_count += 1

        is_reward_btn = "rewardmodalwindow" in path
        is_bulk_btn = "volunteerbulkactivitywindow" in path
        is_volunteer_btn = (not is_bulk_btn) and (
            "volunteerwindow" in path or "volunteerscrollview" in path
        )
        is_idle_btn = "idleactivitywindow" in path or "idleactivitymodalframe" in path
        in_joint_tactic = (
            norm_active_window == "JointTacticTopWindow" or "jointtactictopwindow" in path
        )
        is_text_modal_btn = (
            "textmodal" in path
            or "modalframe" in path
            or norm_active_window == "TextModalWindow"
            or norm_active_node == "TextModalWindow"
        )

        if (
            is_text_modal_btn
            and not is_reward_btn
            and not is_volunteer_btn
            and not is_bulk_btn
            and not is_idle_btn
            and (
                name == "ok button variant"
                or "frame/undercenter/buttons/ok button variant" in path
                or txt in ("end dive", "ok", "yes", "confirm", "give up")
            )
            and "cancel" not in name
            and "close" not in name
            and "cancel" not in txt
            and "close" not in txt
            and "suspend" not in txt
        ):
            _setdefault_btn("modal_ok", (x, y), raw_path)

        if "hardbattle/hardrankingbutton" in path or "mapcontainer/hardmapcomponent" in path:
            has_mq_hard_marker = True
        if "mapcontainer/normalmapcomponent" in path or "iconbase variant next reward" in path:
            has_mq_normal_marker = True

        if name in _SIM_TOWER_BUTTON_NAMES:
            tower_key = _SIM_TOWER_BUTTON_NAMES[name]
            _setdefault_btn(f"sim_tower_{tower_key}", (x, y), raw_path)
            if txt.isdigit():
                sim_tower_stages[tower_key] = int(txt)
        elif "simulatestageselectioncell" in name and txt.isdigit():
            sim_stages.append(int(txt))
        elif name == "scale button variant preparation" or (
            ctx.has_exercises_ui and txt == "ready"
        ):
            _setdefault_btn("exercises_ready", (x, y), raw_path)
        elif name == "scale button variant exchange" or (
            ctx.has_exercises_ui and txt == "exchange"
        ):
            _setdefault_btn("exercises_exchange", (x, y), raw_path)
        elif name == "scale button variant ranking" or "scale button variant ranking" in path:
            _setdefault_btn("exercises_ranking", (x, y), raw_path)
        elif "center/middleright/container/rightarrow" in path or (
            ctx.has_exercises_ui and name == "rightarrow"
        ):
            _setdefault_btn("exercises_right_arrow", (x, y), raw_path)
        elif "preparation scale button" in name or (txt == "ready" and not ctx.has_exercises_ui):
            _setdefault_btn("sim_ready", (x, y), raw_path)
        elif txt == "explore":
            _setdefault_btn("explore", (x, y), raw_path)
        elif txt == "deploy" or "sortie scale button" in name:
            _setdefault_btn("sim_deploy", (x, y), raw_path)
        elif txt == "auto" or "autopartybutton" in name:
            _setdefault_btn("sim_auto", (x, y), raw_path)
        elif "iconcontainer/image (1)/scale button" in path:
            _setdefault_btn("auto_attack", (x, y), raw_path)
        elif "iconcontainer/image (2)/scale button" in path:
            _setdefault_btn("auto_defense", (x, y), raw_path)
        elif "iconcontainer/image (3)/scale button" in path:
            _setdefault_btn("auto_balance", (x, y), raw_path)
        elif "autopartywindow" in path and "checkboxbutton" in name:
            _setdefault_btn("auto_memory_checkbox", (x, y), raw_path)
        elif txt == "cancel" and "cancel button variant" in name:
            _setdefault_btn("auto_cancel", (x, y), raw_path)
        elif name == "mining" or "questtop/container/mining" in path:
            _setdefault_btn("quest_extracurricular", (x, y), raw_path)
        elif name == "tacticexercises" or "questtop/container/tacticexercises" in path:
            _setdefault_btn("quest_exercises", (x, y), raw_path)
        elif name == "mainquest" or "questtop/container/mainquest" in path:
            _setdefault_btn("quest_main", (x, y), raw_path)
        elif (
            "scale button variant mainqueststandby" in name
            or "scale button variant mainqueststandby" in path
        ):
            _setdefault_btn("main_quest_start", (x, y), raw_path)
            if mq_standby_txt is None:
                mq_standby_txt = txt
        elif (
            "scale button variant change difficulty" in name
            or "change difficulity button container" in path
        ):
            _setdefault_btn("main_quest_difficulty", (x, y), raw_path)
        elif (
            "scale button variant home" in name
            or "homebuttonconatiner/scale button variant home" in path
        ):
            _setdefault_btn("home_header", (x, y), raw_path)
        elif is_scenario_ctx and "righttop/menu/container/menubutton" in path:
            _setdefault_btn("scenario_menu", (x, y), raw_path)
        elif is_scenario_ctx and (
            "menu/menubuttons/container/skipbutton" in path or name == "skipbutton"
        ):
            _setdefault_btn("scenario_skip", (x, y), raw_path)
        elif "ui/choce/container/choiceelement" in path:
            choice_rank = 0 if name == "choiceelement" else 1
            scenario_choices.append((choice_rank, y, x, raw_path))
        elif (
            name == "idleactivitybutton variant"
            or "idleactivitybuttoncontainer/idleactivitybutton" in path
        ):
            _setdefault_btn("home_idle_activity", (x, y), raw_path)
        elif "result navigation/home button" in path:
            _setdefault_btn("result_home", (x, y), raw_path)
        elif (
            "result navigation/replay button" in path
            or name in ("replay button", "replaybutton")
            or (txt == "retry" and has_result_nav_active)
        ):
            _setdefault_btn("result_retry", (x, y), raw_path)
        elif name == "homebutton" or "footerframe/homebuttoncontainer/homebutton" in path:
            _setdefault_btn("home_tab", (x, y), raw_path)
        elif (is_volunteer_btn and name == "ok button variant") or (
            txt == "collect all"
            and not any(tok in path for tok in _NON_VOLUNTEER_TOKENS)
            and norm_active_node not in _NON_VOLUNTEER_NODES
        ):
            _setdefault_btn("volunteer_collect_all", (x, y), raw_path)
        elif (is_volunteer_btn and name == "custom first button") or (
            txt == "do all"
            and not any(tok in path for tok in _NON_VOLUNTEER_TOKENS)
            and norm_active_node not in _NON_VOLUNTEER_NODES
        ):
            _setdefault_btn("volunteer_do_all", (x, y), raw_path)
        elif (
            name == "scale button variant update"
            or "updatecontainer/scale button variant update" in path
        ):
            _setdefault_btn("volunteer_refresh", (x, y), raw_path)
            parsed = _parse_int_text(txt)
            if parsed is not None:
                volunteer_refresh_cost = parsed
        elif is_bulk_btn and txt == "ok":
            _set_btn("volunteer_bulk_ok", (x, y), raw_path)
        elif is_bulk_btn and txt == "close":
            _set_btn("volunteer_bulk_cancel", (x, y), raw_path)
        elif ctx.has_volunteer_bulk and not is_reward_btn and not is_volunteer_btn and txt == "ok":
            _setdefault_btn("volunteer_bulk_ok", (x, y), raw_path)
        elif (
            ctx.has_volunteer_bulk and not is_reward_btn and not is_volunteer_btn and txt == "close"
        ):
            _setdefault_btn("volunteer_bulk_cancel", (x, y), raw_path)
        elif (
            is_volunteer_btn
            or (
                ctx.has_volunteer_window
                and not ctx.has_volunteer_bulk
                and not ctx.has_reward_modal
                and not is_reward_btn
            )
        ) and txt == "close":
            _setdefault_btn("volunteer_close", (x, y), raw_path)
        elif name == "receive button variant" or (
            (is_idle_btn or (ctx.has_idle_activity and not is_reward_btn)) and txt == "collect"
        ):
            _setdefault_btn("idle_collect", (x, y), raw_path)
        elif name == "timesaving button variant" or "timesaving button variant" in path:
            _setdefault_btn("idle_time_saving", (x, y), raw_path)
            parsed = _parse_int_text(txt)
            if parsed is not None:
                idle_time_saving_cost = parsed
        elif (
            is_idle_btn
            or (ctx.has_idle_activity and not ctx.has_reward_modal and not is_reward_btn)
        ) and txt == "close":
            _setdefault_btn("idle_close", (x, y), raw_path)
        elif txt == "prepare" or "preparationbutton" in path:
            _setdefault_btn("prepare", (x, y), raw_path)
        elif "navigation hud/skip button" in path or (
            (txt == "skip" or name == "skip button")
            and "menu/menubuttons/container/skipbutton" not in path
            and not is_scenario_ctx
            and not any(tok in path for tok in _NON_BATTLE_SKIP_TOKENS)
            and norm_active_node not in _NON_BATTLE_SKIP_NODES
        ):
            _setdefault_btn("skip", (x, y), raw_path)
        elif txt == "select route":
            _setdefault_btn("select_route", (x, y), raw_path)
        elif (
            "stopsearch" in name
            or "stopsearch" in path
            or ("header/cancelbuttoncontainer/button variant cancel" in path and not is_text_modal_btn)
            or (
                txt == "suspend"
                and not is_text_modal_btn
                and (norm_active_node == "Maze" or "maze" in path or "mazeheader" in path)
            )
        ):
            _setdefault_btn("maze_give_up", (x, y), raw_path)
        elif txt == "take ore":
            _setdefault_btn("take_ore", (x, y), raw_path)
        elif txt == "rest" and ("rest" in name or "rest" in path):
            _setdefault_btn("rest", (x, y), raw_path)
        elif (
            "mazecraft/container/leave button" in path
            or "mazeshop/container/leave button" in path
            or ("mazecraft" in path and txt == "finish crafting")
            or (txt == "leave" and "selection" not in path and "decisionlayout" not in path)
        ):
            _setdefault_btn("leave", (x, y), raw_path)
        elif txt == "done":
            _setdefault_btn("done", (x, y), raw_path)
        elif "outcomecontainer" in path and (txt == "next" or "next" in name):
            _set_btn("next", (x, y), raw_path)
        elif txt == "next" or name == "next button":
            _setdefault_btn("next", (x, y), raw_path)
        elif name == "backbutton" or "headerui/lefttop/title/backbutton" in path:
            _setdefault_btn("back", (x, y), raw_path)
        elif txt == "quest" or "questbutton" in name:
            _setdefault_btn("quest_tab", (x, y), raw_path)
        elif (
            txt == "simulate battle"
            or name == "simulate"
            or "questtop/container/simulate" in path
        ):
            _setdefault_btn("simulate_battle", (x, y), raw_path)
        elif (
            txt == "maze dive"
            or "mazedive" in name
            or name == "maze"
            or "questtop/container/maze" in path
        ):
            _setdefault_btn("maze_dive", (x, y), raw_path)
        elif (
            "mazetopwindow" in path
            and ("normal" in txt or "normal" in name or "normal" in path)
        ) or (ctx.has_maze_mode_window and txt == "normal"):
            _setdefault_btn("maze_mode_normal", (x, y), raw_path)
        elif "newspopwindow" in path and (
            "nextbuttoncontainer" in path or name == "button variant next" or txt == "next"
        ):
            _setdefault_btn("next", (x, y), raw_path)
        elif "newspopwindow" in path and (
            "closebuttoncontainer" in path or name == "button variant close" or txt == "close"
        ):
            _setdefault_btn("popup_close", (x, y), raw_path)
        elif in_joint_tactic and ("schooltacticbutton" in path or name == "schooltacticbutton"):
            _setdefault_btn("school_tactics", (x, y), raw_path)
        elif in_joint_tactic and ("jointtacticbutton" in path or name == "jointtacticbutton"):
            _setdefault_btn("joint_tactics", (x, y), raw_path)
        elif "jointtactictopwindow/closebutton" in path or (
            in_joint_tactic and name == "closebutton"
        ):
            _setdefault_btn("popup_close", (x, y), raw_path)
        elif is_reward_btn and txt in ("close", "ok"):
            _set_btn("popup_close", (x, y), raw_path)
        elif txt in ("close", "ok"):
            _setdefault_btn("popup_close", (x, y), raw_path)
        elif "dialogclosebutton" in name or name in ("closebutton", "close scale button"):
            _setdefault_btn("close_x", (x, y), raw_path)
        elif ("left" in name or "prev" in name) and (
            "arrow" in name or "area" in path or "lobby" in path or "select" in path
        ):
            _setdefault_btn("arrow_left", (x, y), raw_path)
        elif "right" in name and (
            "arrow" in name or "area" in path or "lobby" in path or "select" in path
        ):
            _setdefault_btn("arrow_right", (x, y), raw_path)

    if scenario_choices:
        scenario_choices.sort(key=lambda item: (item[0], item[1]))
        _rank, cy, cx, c_path = scenario_choices[0]
        _set_btn("scenario_choice", (cx, cy), c_path)

    if "close_x" in mapped:
        close_pt = mapped["close_x"]
        close_path = button_paths.get("close_x", "")
        if ctx.has_reward_modal:
            _setdefault_btn("popup_close", close_pt, close_path)
        elif ctx.has_volunteer_window or ctx.has_volunteer_bulk:
            _setdefault_btn("volunteer_close", close_pt, close_path)
        elif ctx.has_idle_activity:
            _setdefault_btn("idle_close", close_pt, close_path)
        elif not ctx.has_auto_party:
            _setdefault_btn("popup_close", close_pt, close_path)

    metadata: dict[str, Any] = {}
    if sim_tower_stages:
        metadata["sim_tower_stages"] = sim_tower_stages
    if sim_stages:
        metadata["sim_stages"] = sorted(sim_stages)
    if ctx.has_volunteer_window:
        metadata["volunteer_cards_count"] = volunteer_cards_count
    if volunteer_refresh_cost is not None:
        metadata["volunteer_refresh_cost"] = volunteer_refresh_cost
    if idle_time_saving_cost is not None:
        metadata["idle_time_saving_cost"] = idle_time_saving_cost
    if norm_active_node == "MainQuest" or ctx.has_main_quest_ui:
        if has_mq_hard_marker:
            metadata["main_quest_difficulty"] = "hard"
        elif has_mq_normal_marker:
            metadata["main_quest_difficulty"] = "normal"
        if mq_standby_txt is not None:
            metadata["main_quest_action"] = (
                "play_scenario" if "scenario" in mq_standby_txt else "start_quest"
            )

    in_battle = bool((state_payload or {}).get("in_battle", False))
    active_screen = str(ui_payload.get("active_screen") or "").lower()
    active_screen_norm = normalize_nav_key(ui_payload.get("active_screen"))
    maze_state = (state_payload or {}).get("maze") or {}
    maze_phase = str(maze_state.get("phase") or "")
    tu_store = maze_state.get("tuneup_store") if isinstance(maze_state, dict) else None
    stale_tuneup = maze_phase == "TuneUp" and (
        "prepare" in mapped
        or (
            isinstance(tu_store, dict)
            and tu_store.get("active") is False
            and "done" not in mapped
        )
    )

    raw_outcome = (state_payload or {}).get("last_battle_outcome")
    if raw_outcome is None:
        raw_outcome = ui_payload.get("last_battle_outcome")
    outcome = str(raw_outcome or "").strip().lower()

    raw_battle_type = (state_payload or {}).get("last_battle_type")
    if raw_battle_type is None:
        raw_battle_type = ui_payload.get("last_battle_type")
    battle_type = (
        str(raw_battle_type).strip()
        if isinstance(raw_battle_type, str) and raw_battle_type.strip()
        else None
    )
    battle_type_norm = (battle_type or "").lower()

    has_result_signals = (
        "next" in mapped
        or "result_retry" in mapped
        or "result_home" in mapped
        or bool(outcome)
    )

    inferred_state: ScreenState | None = None
    inferred_node_id: str | None = None

    if nav_in_transition:
        inferred_state = ScreenState.TRANSITION
        inferred_node_id = None
    elif has_result_nav_active and has_result_signals:
        if battle_type_norm == "scoreattack" or norm_active_node == "ResultFinish":
            inferred_state = ScreenState.VICTORY
            inferred_node_id = "ResultFinish"
        elif (
            "result_retry" in mapped
            or outcome == "defeat"
            or norm_active_node == "ResultDefeat"
        ):
            inferred_state = ScreenState.DEFEAT
            inferred_node_id = "ResultDefeat"
        elif outcome == "victory" or norm_active_node == "ResultVictory":
            inferred_state = ScreenState.VICTORY
            inferred_node_id = "ResultVictory"
        else:
            inferred_state = None
            inferred_node_id = None
    elif norm_active_window is not None:
        if norm_active_window in _NODE_TO_SCREEN_STATE:
            inferred_state = _NODE_TO_SCREEN_STATE[norm_active_window]
        elif "popup_close" in mapped or "close_x" in mapped or "modal_ok" in mapped:
            inferred_state = ScreenState.PROMO_POPUP
        else:
            inferred_state = ScreenState.OUTSIDE_MAZE
        inferred_node_id = norm_active_window
    elif ctx.has_reward_modal and ("popup_close" in mapped or "close_x" in mapped):
        inferred_state = ScreenState.PROMO_POPUP
        inferred_node_id = "RewardModalWindow"
    elif ctx.has_news_pop and ("popup_close" in mapped or "next" in mapped):
        inferred_state = ScreenState.PROMO_POPUP
        inferred_node_id = "NewsPopWindow"
    elif ctx.has_modal and "modal_ok" in mapped:
        inferred_state = ScreenState.PROMO_POPUP
        inferred_node_id = (
            "TextModalWindow"
            if norm_active_node == "TextModalWindow"
            or any("textmodal" in p.lower() for p in button_paths.values())
            else None
        )
    elif norm_active_node == "Maze" or (
        norm_active_node is not None and norm_active_node in _NODE_TO_SCREEN_STATE
    ):
        if norm_active_node == "Maze":
            if "prepare" in mapped and (maze_phase in ("", "NoActiveMaze") or stale_tuneup):
                inferred_state, inferred_node_id = ScreenState.LOBBY, "MazeTop"
            elif (
                "skip" not in mapped
                and not stale_tuneup
                and (ctx.has_outcome_container or maze_phase in _MAZE_PHASE_NODES)
            ):
                inferred_state, inferred_node_id = _resolve_maze_phase(
                    maze_phase,
                    mapped,
                    has_outcome_container=ctx.has_outcome_container,
                )
            elif "skip" in mapped or ((in_battle or maze_phase == "Battle") and not outcome):
                inferred_state, inferred_node_id = ScreenState.COMBAT, "Combat"
            else:
                btn_match = _resolve_maze_buttons_fallback(mapped)
                if btn_match is not None:
                    inferred_state, inferred_node_id = btn_match
        elif norm_active_node == "Combat":
            if "skip" not in mapped and (ctx.has_outcome_container or maze_phase in _MAZE_PHASE_NODES):
                inferred_state, inferred_node_id = _resolve_maze_phase(
                    maze_phase,
                    mapped,
                    has_outcome_container=ctx.has_outcome_container,
                )
            elif "skip" not in mapped:
                btn_match = _resolve_maze_buttons_fallback(mapped)
                if btn_match is not None:
                    inferred_state, inferred_node_id = btn_match
                elif (
                    state_payload is not None
                    and state_payload.get("in_battle") is False
                    and bool(outcome)
                ):
                    inferred_state, inferred_node_id = None, None
                else:
                    inferred_state, inferred_node_id = ScreenState.COMBAT, "Combat"
            else:
                inferred_state, inferred_node_id = ScreenState.COMBAT, "Combat"
        else:
            inferred_state = _NODE_TO_SCREEN_STATE[norm_active_node]
            inferred_node_id = norm_active_node
    elif ctx.has_modal and ("popup_close" in mapped or "close_x" in mapped or "modal_ok" in mapped):
        inferred_state = ScreenState.PROMO_POPUP
        if ctx.has_reward_modal:
            inferred_node_id = "RewardModalWindow"
    elif (
        ctx.has_volunteer_bulk
        or ctx.has_volunteer_window
        or "volunteer_collect_all" in mapped
        or "volunteer_do_all" in mapped
        or "volunteer_bulk_ok" in mapped
    ):
        inferred_state = ScreenState.EXTRACURRICULAR
        if ctx.has_volunteer_bulk or "volunteer_bulk_ok" in mapped:
            inferred_node_id = "VolunteerBulkActivityWindow"
        else:
            inferred_node_id = "VolunteerWindow"
    elif ctx.has_idle_activity or "idle_collect" in mapped or "idle_time_saving" in mapped:
        inferred_state = ScreenState.IDLE_ACTIVITY
        inferred_node_id = "IdleActivityWindow"
    elif ctx.has_exercises_ui or "exercises_ready" in mapped or "exercises_exchange" in mapped:
        inferred_state = ScreenState.EXERCISES
        inferred_node_id = "SchoolTacticalExercise"
    elif any(k.startswith("sim_tower_") for k in mapped):
        inferred_state = ScreenState.SIM_HUB
        inferred_node_id = "Simulate"
    elif "sim_ready" in mapped:
        inferred_state = ScreenState.SIM_STAGE
        inferred_node_id = "SimulateStageSelection"
    elif "prepare" in mapped:
        inferred_state = ScreenState.LOBBY
        inferred_node_id = "MazeTop"
    elif "explore" in mapped or "sim_deploy" in mapped or ctx.has_auto_party:
        inferred_state = ScreenState.QUEST_PREP
        inferred_node_id = "AutoPartyWindow" if ctx.has_auto_party else "QuestPreparation"
    elif not stale_tuneup and (ctx.has_outcome_container or maze_phase in _MAZE_PHASE_NODES):
        inferred_state, inferred_node_id = _resolve_maze_phase(
            maze_phase,
            mapped,
            has_outcome_container=ctx.has_outcome_container,
        )
    elif "select_route" in mapped:
        inferred_state = ScreenState.SELECT_ROUTE
        inferred_node_id = "MazeRouteSelection"
    elif "done" in mapped and any(t in by_text for t in ("daily", "mining", "artifacts", "type gear")):
        inferred_state = ScreenState.TUNE_UP
        inferred_node_id = "MazeTuneUp"
    elif "take_ore" in mapped:
        inferred_state = ScreenState.EVENT
        inferred_node_id = "MazeEvent"
    elif "rest" in mapped:
        inferred_state = ScreenState.REST
        inferred_node_id = "MazeRest"
    elif "leave" in mapped:
        inferred_state = ScreenState.SHOP
        inferred_node_id = "MazeShop"
    elif "skip" in mapped or ((in_battle or active_screen == "battle") and not outcome):
        inferred_state = ScreenState.COMBAT
        inferred_node_id = "Combat"
    elif ctx.has_scenario_ui:
        inferred_state = ScreenState.OUTSIDE_MAZE
        inferred_node_id = "Scenario"
    elif ctx.has_main_quest_ui:
        inferred_state = ScreenState.OUTSIDE_MAZE
        inferred_node_id = "MainQuest"
    elif (
        "quest_extracurricular" in mapped
        or "quest_exercises" in mapped
        or "quest_main" in mapped
        or "home_idle_activity" in mapped
        or "simulate_battle" in mapped
        or "maze_dive" in mapped
        or ctx.has_maze_mode_window
        or "maze_mode_normal" in mapped
        or ctx.has_joint_tactic
        or "school_tactics" in mapped
        or "joint_tactics" in mapped
    ):
        inferred_state = ScreenState.OUTSIDE_MAZE
        if ctx.has_joint_tactic or "school_tactics" in mapped or "joint_tactics" in mapped:
            inferred_node_id = "JointTacticTopWindow"
        elif ctx.has_maze_mode_window or "maze_mode_normal" in mapped:
            inferred_node_id = "MazeTopWindow"
        elif (
            "quest_extracurricular" in mapped
            or "quest_exercises" in mapped
            or "quest_main" in mapped
            or "simulate_battle" in mapped
            or "maze_dive" in mapped
            or active_screen == "questtop"
        ):
            inferred_node_id = "QuestTop"
        elif "home_idle_activity" in mapped or active_screen == "home":
            inferred_node_id = "Home"
        elif active_screen_norm in _NODE_TO_SCREEN_STATE:
            inferred_node_id = active_screen_norm
    elif "popup_close" in mapped and "next" not in mapped:
        inferred_state = ScreenState.PROMO_POPUP
        if ctx.has_reward_modal:
            inferred_node_id = "RewardModalWindow"

    if inferred_state is not None and inferred_node_id is None and norm_active_node is not None:
        inferred_node_id = norm_active_node

    if (
        inferred_node_id == "NewsPopWindow" or norm_active_window == "NewsPopWindow"
    ) and "next" in mapped:
        _set_btn("popup_close", mapped["next"], button_paths.get("next", ""))

    return UiNodeMatch(
        state=inferred_state,
        buttons=mapped,
        raw_by_text=by_text,
        metadata=metadata,
        button_paths=button_paths,
        node_id=inferred_node_id,
        nav_stack=nav_stack,
        window_stack=window_stack,
        in_transition=nav_in_transition,
        battle_type=battle_type,
    )
