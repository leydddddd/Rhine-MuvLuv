"""Tests for NavigationGraph, EgoGraph, and ScreenNavigator (Task 5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from muvluv_assist.logging_setup import AssistLogger
from muvluv_assist.maze.states import ScreenObservation, ScreenState
from muvluv_assist.maze.ui_graph import UiNodeMatch, resolve_ui_graph
from muvluv_assist.nav import (
    ACTIVE_RUN_BARRIER_NODES,
    ActionCycleDetector,
    EgoGraph,
    NavEdge,
    NavigationGraph,
    NavNode,
    NavStatus,
    NavStepResult,
    ResolvedLocation,
    ScreenNavigator,
)
from muvluv_assist.vision.roi import CANONICAL_SIZE


class SpyBridgeInput:
    """Fake input controller supporting both `click_button` and `click_client`."""

    def __init__(self) -> None:
        self.button_clicks: list[tuple[str, tuple[int, int] | None, tuple[int, int] | None]] = []
        self.client_clicks: list[tuple[int, tuple[int, int], tuple[int, int]]] = []

    def click_button(
        self,
        path: str,
        fallback_canonical_xy: tuple[int, int] | None = None,
        client_size: tuple[int, int] | None = None,
        text: str = "",
    ) -> bool:
        self.button_clicks.append((path, fallback_canonical_xy, client_size))
        return True

    def click_client(
        self,
        hwnd: int,
        canonical_xy: tuple[int, int],
        client_size: tuple[int, int],
    ) -> bool:
        self.client_clicks.append((hwnd, canonical_xy, client_size))
        return True


class SpyClientOnlyInput:
    """Fake input controller supporting only `click_client`."""

    def __init__(self) -> None:
        self.client_clicks: list[tuple[int, tuple[int, int], tuple[int, int]]] = []

    def click_client(
        self,
        hwnd: int,
        canonical_xy: tuple[int, int],
        client_size: tuple[int, int],
    ) -> bool:
        self.client_clicks.append((hwnd, canonical_xy, client_size))
        return True


def _make_logger(tmp_path: Path) -> AssistLogger:
    return AssistLogger(log_dir=tmp_path)


def test_load_default_graph_and_shortest_path_between_daily_hubs() -> None:
    graph = NavigationGraph.load_default()
    assert len(graph.nodes) == 52
    assert len(graph.edges) == 141
    assert isinstance(graph.nodes["Home"], NavNode)
    assert isinstance(graph.edges[0], NavEdge)

    expected_routes = [
        ("Home", "VolunteerWindow"),
        ("VolunteerWindow", "IdleActivityWindow"),
        ("IdleActivityWindow", "Simulate"),
        ("SimulateStageSelection", "SchoolTacticalExercise"),
        ("ResultDefeat", "SchoolTacticalExercise"),
        ("SystemSettingWindow", "MazeTop"),
        ("Episode", "QuestTop"),
        ("ShopTopWindow", "Simulate"),
    ]
    for src, dst in expected_routes:
        path = graph.shortest_path(src, dst)
        assert path is not None and len(path) >= 1, f"Expected path for {src} -> {dst}"
        assert path[0].src == src
        assert path[-1].dst == dst
        for left, right in zip(path, path[1:]):
            assert left.dst == right.src

    assert graph.shortest_path("Home", "Home") == []
    assert graph.shortest_path("Home", {"QuestTop", "Home"}) == []

    # Active-run barrier nodes cannot be routed out unless target includes current node.
    assert graph.shortest_path("Combat", "Home") is None
    assert graph.shortest_path("Combat", "Combat") == []

    # allowed_kinds filters out close_modal when requested.
    assert (
        graph.shortest_path(
            "RewardModalWindow",
            "Home",
            allowed_kinds={"forward", "tab", "back", "result_exit"},
        )
        is None
    )


def test_ego_graph_around_focal_nodes_and_mermaid_export() -> None:
    graph = NavigationGraph.load_default()
    ego = graph.ego_graph("QuestTop", radius=1)
    assert isinstance(ego, EgoGraph)
    assert ego.focal_node == "QuestTop"
    assert ego.radius == 1
    assert "QuestTop" in ego.nodes
    assert ego.distances_from_focal["QuestTop"] == 0
    assert ego.distances_to_focal["QuestTop"] == 0

    for expected_out in ("Home", "VolunteerWindow", "Simulate", "SchoolTacticalExercise", "MazeTopWindow"):
        assert expected_out in ego.distances_from_focal
        assert ego.distances_from_focal[expected_out] == 1
        assert expected_out in ego.nodes

    for expected_in in ("Home", "ResultVictory", "Episode"):
        assert expected_in in ego.distances_to_focal
        assert ego.distances_to_focal[expected_in] == 1
        assert expected_in in ego.nodes

    assert ego.incoming
    assert all(edge.dst == "QuestTop" for edge in ego.incoming)
    assert ego.outgoing
    assert all(edge.src == "QuestTop" for edge in ego.outgoing)
    assert ego.edges
    assert all(edge.src in ego.nodes and edge.dst in ego.nodes for edge in ego.edges)

    mermaid = ego.to_mermaid()
    assert mermaid.startswith("flowchart LR")
    assert "QuestTop" in mermaid
    assert "quest_tab" in mermaid

    with pytest.raises(KeyError):
        graph.ego_graph("NonExistentNode")


def test_resolve_location_falls_back_when_nav_is_null() -> None:
    graph = NavigationGraph.load_default()

    # 1. nav=None with QuestTop buttons resolves via resolve_ui_graph.
    quest_ui = {
        "ok": True,
        "nav": None,
        "buttons": [
            {
                "name": "TacticExercises",
                "path": "GameUi/QuestTop/Container/TacticExercises/TacticExercises",
                "text": "",
                "x": 1477,
                "y": 602,
                "canvas_order": 0,
            }
        ],
    }
    quest_loc = graph.resolve_location(quest_ui)
    assert isinstance(quest_loc, ResolvedLocation)
    assert quest_loc.node_id == "QuestTop"
    assert quest_loc.screen_state == ScreenState.OUTSIDE_MAZE
    assert quest_loc.in_transition is False

    # 2. nav=None where resolve_ui_graph returns node_id=None:
    #    ShopTopWindow at canvas_order=20 wins over Home at canvas_order=0.
    shop_over_home_ui = {
        "ok": True,
        "nav": None,
        "buttons": [
            {
                "name": "QuestButton",
                "path": "FooterUi/FooterFrame/QuestButtonContainer/QuestButton",
                "text": "Quest",
                "x": 1147,
                "y": 946,
                "canvas_order": 0,
            },
            {
                "name": "ExchangeButton",
                "path": "Layout/Container/Button/ExchangeButton",
                "text": "Exchange",
                "x": 500,
                "y": 400,
                "canvas_order": 20,
            },
            {
                "name": "CloseButton",
                "path": "Overlay Canvas/SafeArea/GameUi/ShopTopWindow/CloseButton",
                "text": "",
                "x": 1800,
                "y": 60,
                "canvas_order": 20,
            },
        ],
    }
    shop_loc = graph.resolve_location(shop_over_home_ui)
    assert shop_loc.node_id == "ShopTopWindow"
    assert shop_loc.screen_state == ScreenState.OUTSIDE_MAZE

    # 3. Prefix signature path (MenuWindow) with nav=None.
    menu_ui = {
        "ok": True,
        "nav": None,
        "buttons": [
            {
                "name": "Settings",
                "path": "SafeArea/GameUi/MenuWindow/Container/Settings",
                "text": "Settings",
                "x": 1000,
                "y": 500,
                "canvas_order": 10,
            }
        ],
    }
    menu_loc = graph.resolve_location(menu_ui)
    assert menu_loc.node_id == "MenuWindow"
    assert menu_loc.screen_state == ScreenState.OUTSIDE_MAZE

    # 3b. Episode captured buttons with nav=None (must not be confused with Friend via HeaderUi canvas_order=11).
    episode_loc = graph.resolve_location(
        {
            "ok": True,
            "nav": None,
            "buttons": list(graph.nodes["Episode"].buttons),
        }
    )
    assert episode_loc.node_id == "Episode"
    assert episode_loc.screen_state == ScreenState.OUTSIDE_MAZE

    # 3c. News captured buttons with nav=None (must not be confused with ItemDetailWindow).
    news_loc = graph.resolve_location(
        {
            "ok": True,
            "nav": None,
            "buttons": list(graph.nodes["News"].buttons),
        }
    )
    assert news_loc.node_id == "News"
    assert news_loc.screen_state == ScreenState.PROMO_POPUP

    # 4. No UI payload -> falls back to ocr_obs.node_id / ocr_obs.state.
    ocr_loc = graph.resolve_location(
        None,
        ocr_obs=ScreenObservation(
            state=ScreenState.EXERCISES,
            node_id="SchoolTacticalExercise",
        ),
    )
    assert ocr_loc.node_id == "SchoolTacticalExercise"
    assert ocr_loc.screen_state == ScreenState.EXERCISES

    # 4b. ui_match with UNKNOWN state still falls back to valid ocr_obs.state.
    unknown_ui_loc = graph.resolve_location(
        None,
        ocr_obs=ScreenObservation(state=ScreenState.COMBAT),
        ui_match=UiNodeMatch(state=ScreenState.UNKNOWN, node_id=None),
    )
    assert unknown_ui_loc.screen_state == ScreenState.COMBAT

    # 5. Transition via nav.in_transition=True.
    trans_loc = graph.resolve_location(
        {
            "ok": True,
            "nav": {"in_transition": True, "active_node": "GameUi/Home", "ui_stack": [], "window_stack": []},
            "buttons": [],
        }
    )
    assert trans_loc.in_transition is True
    assert trans_loc.screen_state == ScreenState.TRANSITION
    assert trans_loc.node_id is None


def test_screen_navigator_blocks_active_run_barriers_without_clicking(tmp_path: Path) -> None:
    graph = NavigationGraph.load_default()
    logger = _make_logger(tmp_path)
    try:
        spy = SpyBridgeInput()
        nav = ScreenNavigator(graph, spy, logger)

        for barrier_node, state in (
            ("Combat", ScreenState.COMBAT),
            ("MazeRouteSelection", ScreenState.SELECT_ROUTE),
            ("MazeRelicSelection", ScreenState.SELECT_RELIC),
            ("MazeItemSelection", ScreenState.SELECT_RELIC),
            ("MazeWorkshop", ScreenState.SHOP),
        ):
            assert barrier_node in ACTIVE_RUN_BARRIER_NODES
            loc = ResolvedLocation(
                node_id=barrier_node,
                screen_state=state,
                ui_match=UiNodeMatch(
                    state=state,
                    node_id=barrier_node,
                    buttons={"home_tab": (682, 946), "back": (70, 50), "popup_close": (960, 900)},
                ),
            )
            res = nav.step_toward("Home", loc, hwnd=101, client_size=CANONICAL_SIZE)
            assert isinstance(res, NavStepResult)
            assert res.status == NavStatus.BLOCKED_IN_ACTIVE_RUN
            assert res.node_id == barrier_node

        assert spy.button_clicks == []
        assert spy.client_clicks == []

        # Targeting the barrier node itself arrives without clicking.
        combat_loc = ResolvedLocation(node_id="Combat", screen_state=ScreenState.COMBAT)
        arrived = nav.step_toward("Combat", combat_loc, hwnd=101, client_size=CANONICAL_SIZE)
        assert arrived.status == NavStatus.ARRIVED

        # Unresolved node_id=None with active-run ScreenState is ALWAYS blocked,
        # even when targets includes a barrier node.
        unresolved_combat = ResolvedLocation(
            node_id=None,
            screen_state=ScreenState.COMBAT,
            ui_match=UiNodeMatch(
                state=ScreenState.COMBAT,
                node_id=None,
                buttons={"home_tab": (682, 946), "back": (70, 50)},
            ),
        )
        blocked_even_with_barrier_target = nav.step_toward(
            {"Combat", "Home"},
            unresolved_combat,
            hwnd=101,
            client_size=CANONICAL_SIZE,
        )
        assert blocked_even_with_barrier_target.status == NavStatus.BLOCKED_IN_ACTIVE_RUN
        assert spy.button_clicks == []
        assert spy.client_clicks == []
    finally:
        logger.close()


def test_screen_navigator_unwinds_unexpected_modal_and_follows_shortest_path(tmp_path: Path) -> None:
    graph = NavigationGraph.load_default()
    logger = _make_logger(tmp_path)
    try:
        spy = SpyBridgeInput()
        nav = ScreenNavigator(graph, spy, logger)
        target = "SchoolTacticalExercise"

        # Step 0: In-transition returns WAIT without clicking.
        wait_res = nav.step_toward(
            target,
            ResolvedLocation(node_id=None, screen_state=ScreenState.TRANSITION, in_transition=True),
            hwnd=101,
            client_size=CANONICAL_SIZE,
        )
        assert wait_res.status == NavStatus.WAIT
        assert spy.button_clicks == []

        # Step 0b: Unexpected modal on window_stack over ResultDefeat still unwinds via popup_close.
        stacked_modal_loc = ResolvedLocation(
            node_id="ResultDefeat",
            screen_state=ScreenState.DEFEAT,
            window_stack=("RewardModalWindow",),
            ui_match=UiNodeMatch(
                state=ScreenState.DEFEAT,
                node_id="ResultDefeat",
                window_stack=("RewardModalWindow",),
                buttons={"popup_close": (960, 900), "result_home": (238, 943)},
                button_paths={
                    "popup_close": "SafeArea/GameUi/RewardModalWindow/ModalFrame Reward Variant/Frame/UnderCenter/Buttons/Ok Button Variant",
                    "result_home": "Safe Area/Center Anchor/Result Navigation/Home Button",
                },
            ),
        )
        res0b = nav.step_toward(target, stacked_modal_loc, hwnd=101, client_size=CANONICAL_SIZE)
        assert res0b.status == NavStatus.STEPPED
        assert "Ok Button Variant" in spy.button_clicks[-1][0]

        # Step 1: RewardModalWindow sits on window_stack -> unwinds via popup_close.
        modal_ui = {
            "ok": True,
            "nav": {
                "in_transition": False,
                "active_node": "GameUi/RewardModalWindow",
                "active_window": "GameUi/RewardModalWindow",
                "ui_stack": [{"type": "Scene", "key": "Home"}],
                "window_stack": [{"type": "Window", "key": "GameUi/RewardModalWindow"}],
            },
            "buttons": [
                {
                    "name": "Ok Button Variant",
                    "path": "SafeArea/GameUi/RewardModalWindow/ModalFrame Reward Variant/Frame/UnderCenter/Buttons/Ok Button Variant",
                    "text": "OK",
                    "x": 960,
                    "y": 900,
                    "canvas_order": 20,
                }
            ],
        }
        loc1 = graph.resolve_location(modal_ui)
        res1 = nav.step_toward(target, loc1, hwnd=101, client_size=CANONICAL_SIZE)
        assert res1.status == NavStatus.STEPPED
        assert "Ok Button Variant" in spy.button_clicks[-1][0]

        # Step 2: ResultDefeat -> Home via result_home.
        defeat_ui = {
            "ok": True,
            "has_result_nav": True,
            "buttons": [
                {
                    "name": "Home Button",
                    "path": "Safe Area/Center Anchor/Result Navigation/Home Button",
                    "text": "Home",
                    "x": 238,
                    "y": 943,
                    "canvas_order": 20,
                },
                {
                    "name": "Replay Button",
                    "path": "Safe Area/Center Anchor/Result Navigation/Replay Button",
                    "text": "Retry",
                    "x": 1720,
                    "y": 935,
                    "canvas_order": 20,
                },
            ],
        }
        loc2 = graph.resolve_location(defeat_ui, {"ok": True, "in_battle": False, "last_battle_outcome": "Defeat"})
        assert loc2.node_id == "ResultDefeat"
        res2 = nav.step_toward(target, loc2, hwnd=101, client_size=CANONICAL_SIZE)
        assert res2.status == NavStatus.STEPPED
        assert res2.edge is not None and res2.edge.dst == "Home"
        assert spy.button_clicks[-1][0] == "Safe Area/Center Anchor/Result Navigation/Home Button"

        # Step 3: Home -> QuestTop via quest_tab.
        home_ui = {
            "ok": True,
            "nav": {
                "in_transition": False,
                "active_node": "Home",
                "active_window": None,
                "ui_stack": [{"type": "Scene", "key": "Home"}],
                "window_stack": [],
            },
            "buttons": [
                {
                    "name": "QuestButton",
                    "path": "FooterUi/FooterFrame/QuestButtonContainer/QuestButton",
                    "text": "Quest",
                    "x": 1147,
                    "y": 946,
                    "canvas_order": 0,
                }
            ],
        }
        loc3 = graph.resolve_location(home_ui)
        res3 = nav.step_toward(target, loc3, hwnd=101, client_size=CANONICAL_SIZE)
        assert res3.status == NavStatus.STEPPED
        assert res3.edge is not None and res3.edge.dst == "QuestTop"
        assert spy.button_clicks[-1][0] == "FooterUi/FooterFrame/QuestButtonContainer/QuestButton"

        # Step 4: QuestTop -> SchoolTacticalExercise via quest_exercises.
        quest_ui = {
            "ok": True,
            "nav": {
                "in_transition": False,
                "active_node": "GameUi/QuestTop",
                "active_window": None,
                "ui_stack": [{"type": "Scene", "key": "Home"}, {"type": "Component", "key": "GameUi/QuestTop"}],
                "window_stack": [],
            },
            "buttons": [
                {
                    "name": "TacticExercises",
                    "path": "GameUi/QuestTop/Container/TacticExercises/TacticExercises",
                    "text": "",
                    "x": 1477,
                    "y": 602,
                    "canvas_order": 0,
                }
            ],
        }
        loc4 = graph.resolve_location(quest_ui)
        res4 = nav.step_toward(target, loc4, hwnd=101, client_size=CANONICAL_SIZE)
        assert res4.status == NavStatus.STEPPED
        assert res4.edge is not None and res4.edge.dst == target
        assert spy.button_clicks[-1][0] == "GameUi/QuestTop/Container/TacticExercises/TacticExercises"

        # Step 5: Arrived at SchoolTacticalExercise.
        arrived_loc = ResolvedLocation(node_id=target, screen_state=ScreenState.EXERCISES)
        res5 = nav.step_toward(target, arrived_loc, hwnd=101, client_size=CANONICAL_SIZE)
        assert res5.status == NavStatus.ARRIVED

        # Also verify fallback to click_client when input_ctrl has no click_button.
        client_spy = SpyClientOnlyInput()
        client_nav = ScreenNavigator(graph, client_spy, logger)
        res_client = client_nav.step_toward(target, loc3, hwnd=101, client_size=CANONICAL_SIZE)
        assert res_client.status == NavStatus.STEPPED
        assert len(client_spy.client_clicks) == 1
        assert client_spy.client_clicks[0] == (101, (1147, 946), CANONICAL_SIZE)
    finally:
        logger.close()


def test_screen_navigator_reports_stuck_after_repeated_edge_failures(tmp_path: Path) -> None:
    graph = NavigationGraph.load_default()
    logger = _make_logger(tmp_path)
    try:
        spy = SpyBridgeInput()
        nav = ScreenNavigator(graph, spy, logger, max_same_edge_retries=3)

        stuck_loc = ResolvedLocation(
            node_id="Home",
            screen_state=ScreenState.OUTSIDE_MAZE,
            ui_match=UiNodeMatch(
                state=ScreenState.OUTSIDE_MAZE,
                node_id="Home",
                buttons={"quest_tab": (1147, 946)},
                button_paths={"quest_tab": "FooterUi/FooterFrame/QuestButtonContainer/QuestButton"},
            ),
        )

        for _ in range(3):
            res = nav.step_toward("SchoolTacticalExercise", stuck_loc, hwnd=101, client_size=CANONICAL_SIZE)
            assert res.status == NavStatus.STEPPED

        stuck_res = nav.step_toward("SchoolTacticalExercise", stuck_loc, hwnd=101, client_size=CANONICAL_SIZE)
        assert stuck_res.status == NavStatus.STUCK
        assert len(spy.button_clicks) == 3

        # reset() clears the retry streak.
        nav.reset()
        after_reset = nav.step_toward("SchoolTacticalExercise", stuck_loc, hwnd=101, client_size=CANONICAL_SIZE)
        assert after_reset.status == NavStatus.STEPPED

        # Unmapped node without unwind buttons returns UNREACHABLE.
        unmapped_loc = ResolvedLocation(node_id=None, screen_state=ScreenState.UNKNOWN)
        unreach_res = nav.step_toward("SchoolTacticalExercise", unmapped_loc, hwnd=101, client_size=CANONICAL_SIZE)
        assert unreach_res.status == NavStatus.UNREACHABLE

        # Transient click failure (e.g. cooldown) returns WAIT instead of STEPPED.
        class _FalseClickInput:
            def click_button(self, *_args: Any, **_kwargs: Any) -> bool:
                return False

            def click_client(self, *_args: Any, **_kwargs: Any) -> bool:
                return False

        wait_nav = ScreenNavigator(graph, _FalseClickInput(), logger)
        wait_step = wait_nav.step_toward("SchoolTacticalExercise", stuck_loc, hwnd=101, client_size=CANONICAL_SIZE)
        assert wait_step.status == NavStatus.WAIT
    finally:
        logger.close()


def test_screen_navigator_prefers_exact_edge_button_path_over_generic_role(tmp_path: Path) -> None:
    graph = NavigationGraph.load_default()
    logger = _make_logger(tmp_path)
    try:
        spy = SpyBridgeInput()
        nav = ScreenNavigator(graph, spy, logger)

        # Edge from ShopTopWindow -> Home has role="closebutton" (or if another edge had role="popup_close")
        # and button_path="Overlay Canvas/SafeArea/GameUi/ShopTopWindow/CloseButton".
        # Simulate a graph with an edge whose generic role points to a wrong button in ui_match.buttons,
        # while the exact/suffix edge.button_path is present under a different key ("close_x") in button_paths.
        custom_graph = NavigationGraph(
            nodes={
                "ShopTopWindow": graph.nodes["ShopTopWindow"],
                "Home": graph.nodes["Home"],
            },
            edges=(
                NavEdge(
                    src="ShopTopWindow",
                    dst="Home",
                    role="popup_close",
                    button_path="Overlay Canvas/SafeArea/GameUi/ShopTopWindow/CloseButton",
                    fallback_xy=(1800, 60),
                    cost=1,
                    kind="close_modal",
                ),
            ),
        )
        custom_nav = ScreenNavigator(custom_graph, spy, logger)

        # Avoid modal unwind branch by testing a forward edge from Home -> QuestTop
        # where ui_match.buttons["quest_tab"] points to a stale/wrong path, while
        # button_paths["alt_role"] has the exact edge.button_path.
        forward_graph = NavigationGraph(
            nodes={
                "Home": graph.nodes["Home"],
                "QuestTop": graph.nodes["QuestTop"],
            },
            edges=(
                NavEdge(
                    src="Home",
                    dst="QuestTop",
                    role="quest_tab",
                    button_path="FooterUi/FooterFrame/QuestButtonContainer/QuestButton",
                    fallback_xy=(1147, 946),
                    cost=1,
                    kind="tab",
                ),
            ),
        )
        fwd_nav = ScreenNavigator(forward_graph, spy, logger)
        loc = ResolvedLocation(
            node_id="Home",
            screen_state=ScreenState.OUTSIDE_MAZE,
            ui_match=UiNodeMatch(
                state=ScreenState.OUTSIDE_MAZE,
                node_id="Home",
                buttons={
                    "quest_tab": (100, 100),
                    "exact_match_key": (1147, 946),
                },
                button_paths={
                    "quest_tab": "WrongPanel/QuestButton",
                    "exact_match_key": "FooterUi/FooterFrame/QuestButtonContainer/QuestButton",
                },
            ),
        )
        res = fwd_nav.step_toward("QuestTop", loc, hwnd=101, client_size=CANONICAL_SIZE)
        assert res.status == NavStatus.STEPPED
        assert spy.button_clicks[-1] == (
            "FooterUi/FooterFrame/QuestButtonContainer/QuestButton",
            (1147, 946),
            CANONICAL_SIZE,
        )

        # Also test close_modal edge target resolution directly via _resolve_edge_target
        close_loc = ResolvedLocation(
            node_id="ShopTopWindow",
            screen_state=ScreenState.OUTSIDE_MAZE,
            ui_match=UiNodeMatch(
                state=ScreenState.OUTSIDE_MAZE,
                node_id="ShopTopWindow",
                buttons={
                    "popup_close": (50, 50),
                    "close_x": (1800, 60),
                },
                button_paths={
                    "popup_close": "Other/WrongClose",
                    "close_x": "Overlay Canvas/SafeArea/GameUi/ShopTopWindow/CloseButton",
                },
            ),
        )
        resolved_path, resolved_pt = custom_nav._resolve_edge_target(
            custom_graph.edges[0],
            close_loc,
        )
        assert resolved_path == "Overlay Canvas/SafeArea/GameUi/ShopTopWindow/CloseButton"
        assert resolved_pt == (1800, 60)

        # Fallback to edge.role when no exact/suffix path matches
        fallback_loc = ResolvedLocation(
            node_id="Home",
            screen_state=ScreenState.OUTSIDE_MAZE,
            ui_match=UiNodeMatch(
                state=ScreenState.OUTSIDE_MAZE,
                node_id="Home",
                buttons={"quest_tab": (1140, 940)},
                button_paths={"quest_tab": "DifferentLayout/QuestTab"},
            ),
        )
        fb_path, fb_pt = nav._resolve_edge_target(forward_graph.edges[0], fallback_loc)
        assert fb_path == "DifferentLayout/QuestTab"
        assert fb_pt == (1140, 940)
    finally:
        logger.close()


def test_main_quest_and_scenario_graph_edges() -> None:
    graph = NavigationGraph.load_default()

    path_to_mq = graph.shortest_path("Home", "MainQuest")
    assert path_to_mq is not None
    assert [(e.src, e.dst, e.role) for e in path_to_mq] == [
        ("Home", "QuestTop", "quest_tab"),
        ("QuestTop", "MainQuest", "quest_main"),
    ]

    path_back = graph.shortest_path("MainQuest", "QuestTop")
    assert path_back is not None
    assert [(e.src, e.dst, e.role) for e in path_back] == [
        ("MainQuest", "QuestTop", "back"),
    ]

    path_home = graph.shortest_path("MainQuest", "Home")
    assert path_home is not None
    assert [(e.src, e.dst, e.role) for e in path_home] == [
        ("MainQuest", "Home", "home_header"),
    ]

    assert "Scenario" in graph.nodes
    scenario_node = graph.nodes["Scenario"]
    assert scenario_node.screen_state == ScreenState.OUTSIDE_MAZE
    assert scenario_node.nav_key == "GameUi/Scenario"

    mq_out = {(e.dst, e.role) for e in graph.edges if e.src == "MainQuest"}
    assert ("QuestPreparation", "main_quest_start") in mq_out
    assert ("Scenario", "main_quest_start") in mq_out
    assert ("QuestTop", "quest_tab") not in mq_out


def test_simulate_stage_selection_back_path_and_live_ui_gated_exclusion(tmp_path: Path) -> None:
    graph = NavigationGraph.load_default()

    # SimulateStageSelection has NO FooterUi tabs; back -> Simulate -> back -> QuestTop (cost 2)
    # is preferred over home_header -> Home -> quest_tab -> QuestTop (cost 3).
    path_to_quest = graph.shortest_path("SimulateStageSelection", "QuestTop")
    assert path_to_quest is not None
    assert [(e.src, e.dst, e.role) for e in path_to_quest] == [
        ("SimulateStageSelection", "Simulate", "back"),
        ("Simulate", "QuestTop", "back"),
    ]
    sim_stage_out_roles = {e.role for e in graph.edges if e.src == "SimulateStageSelection"}
    assert "home_tab" not in sim_stage_out_roles
    assert "quest_tab" not in sim_stage_out_roles
    assert {"back", "home_header", "sim_ready"} <= sim_stage_out_roles

    # Simulate, SchoolTacticalExercise, and MazeTop also expose home_header -> Home
    for hub in ("Simulate", "SchoolTacticalExercise", "MazeTop"):
        assert any(
            e.src == hub and e.dst == "Home" and e.role == "home_header" and e.cost == 2
            for e in graph.edges
        )

    # MazeTop supports both PreparationButtonContainer/Button Variant Preparation (1) and PreparationButton
    maze_top_node = graph.nodes["MazeTop"]
    assert "Panel/Buttons/PreparationButtonContainer/Button Variant Preparation (1)" in maze_top_node.signature_paths
    assert "Panel/Buttons/PreparationButton" in maze_top_node.signature_paths

    # NavigationGraph.shortest_path respects excluded_first_edges
    alt_path = graph.shortest_path(
        "SimulateStageSelection",
        "QuestTop",
        excluded_first_edges={
            ("SimulateStageSelection", "Simulate", "back"),
            ("SimulateStageSelection", "QuestPreparation", "sim_ready"),
        },
    )
    assert alt_path is not None
    assert [(e.src, e.dst, e.role) for e in alt_path] == [
        ("SimulateStageSelection", "Home", "home_header"),
        ("Home", "QuestTop", "quest_tab"),
    ]

    # Live-UI-gated edge exclusion in ScreenNavigator:
    # Even if a custom graph still had a phantom quest_tab edge on SimulateStageSelection,
    # live /ui without QuestButton excludes it and uses real BackButton / home_header.
    custom_graph = NavigationGraph(
        nodes={
            "SimulateStageSelection": graph.nodes["SimulateStageSelection"],
            "Simulate": graph.nodes["Simulate"],
            "Home": graph.nodes["Home"],
            "QuestTop": graph.nodes["QuestTop"],
        },
        edges=(
            NavEdge(
                src="SimulateStageSelection",
                dst="QuestTop",
                role="quest_tab",
                button_path="FooterUi/FooterFrame/QuestButtonContainer/QuestButton",
                fallback_xy=(1147, 946),
                cost=1,
                kind="tab",
            ),
            NavEdge(
                src="SimulateStageSelection",
                dst="Home",
                role="home_header",
                button_path="Layout/Menu/HomeButtonConatiner/Scale Button Variant Home",
                fallback_xy=(1652, 51),
                cost=2,
                kind="tab",
            ),
            NavEdge(
                src="Home",
                dst="QuestTop",
                role="quest_tab",
                button_path="FooterUi/FooterFrame/QuestButtonContainer/QuestButton",
                fallback_xy=(1147, 946),
                cost=1,
                kind="tab",
            ),
        ),
    )
    logger = _make_logger(tmp_path)
    try:
        spy = SpyBridgeInput()
        nav = ScreenNavigator(custom_graph, spy, logger)
        loc_with_header = ResolvedLocation(
            node_id="SimulateStageSelection",
            screen_state=ScreenState.SIM_STAGE,
            ui_match=UiNodeMatch(
                state=ScreenState.SIM_STAGE,
                node_id="SimulateStageSelection",
                buttons={"back": (83, 56), "home_header": (1652, 51)},
                button_paths={
                    "back": "HeaderUi/LeftTop/Title/BackButton",
                    "home_header": "Layout/Menu/HomeButtonConatiner/Scale Button Variant Home",
                },
            ),
        )
        res = nav.step_toward("QuestTop", loc_with_header, hwnd=101, client_size=CANONICAL_SIZE)
        assert res.status == NavStatus.STEPPED
        assert res.edge is not None and res.edge.role == "home_header"
        assert spy.button_clicks[-1][0] == "Layout/Menu/HomeButtonConatiner/Scale Button Variant Home"

        # When ALL graph edges are absent in live UI while a safe unwind button (back) exists,
        # navigator unwinds via back instead of clicking empty phantom edge space.
        phantom_only_graph = NavigationGraph(
            nodes={
                "SimulateStageSelection": graph.nodes["SimulateStageSelection"],
                "QuestTop": graph.nodes["QuestTop"],
            },
            edges=(
                NavEdge(
                    src="SimulateStageSelection",
                    dst="QuestTop",
                    role="quest_tab",
                    button_path="FooterUi/FooterFrame/QuestButtonContainer/QuestButton",
                    fallback_xy=(1147, 946),
                    cost=1,
                    kind="tab",
                ),
            ),
        )
        spy2 = SpyBridgeInput()
        nav2 = ScreenNavigator(phantom_only_graph, spy2, logger)
        loc_back_only = ResolvedLocation(
            node_id="SimulateStageSelection",
            screen_state=ScreenState.SIM_STAGE,
            ui_match=UiNodeMatch(
                state=ScreenState.SIM_STAGE,
                node_id="SimulateStageSelection",
                buttons={"back": (83, 56)},
                button_paths={"back": "HeaderUi/LeftTop/Title/BackButton"},
            ),
        )
        res2 = nav2.step_toward("QuestTop", loc_back_only, hwnd=101, client_size=CANONICAL_SIZE)
        assert res2.status == NavStatus.STEPPED
        assert res2.action == "unwind:back"
        assert spy2.button_clicks[-1][0] == "HeaderUi/LeftTop/Title/BackButton"
    finally:
        logger.close()


def test_resolve_ui_graph_maze_lobby_and_stale_tuneup_guard() -> None:
    lobby_ui = {
        "ok": True,
        "nav": {"in_transition": False, "active_node": "GameUi/Maze"},
        "buttons": [
            {
                "name": "Button Variant Preparation (1)",
                "path": "Panel/Buttons/PreparationButtonContainer/Button Variant Preparation (1)",
                "text": "Prepare",
                "x": 1669,
                "y": 835,
                "interactable": True,
            }
        ],
    }

    # 1. GameUi/Maze + NoActiveMaze + prepare -> LOBBY / MazeTop
    m_lobby = resolve_ui_graph(lobby_ui, {"ok": True, "maze": {"phase": "NoActiveMaze"}})
    assert m_lobby.state == ScreenState.LOBBY
    assert m_lobby.node_id == "MazeTop"
    assert m_lobby.buttons["prepare"] == (1669, 835)

    # 2. Stale phase="TuneUp" while back on Maze Lobby (prepare button present, tuneup_store inactive/None)
    m_stale_prepare = resolve_ui_graph(
        lobby_ui,
        {"ok": True, "maze": {"phase": "TuneUp", "tuneup_store": None}},
    )
    assert m_stale_prepare.state == ScreenState.LOBBY
    assert m_stale_prepare.node_id == "MazeTop"

    # 3. Stale phase="TuneUp" with tuneup_store.active=False and no done button -> NOT TUNE_UP
    m_stale_inactive = resolve_ui_graph(
        {
            "ok": True,
            "nav": {"in_transition": False, "active_node": "GameUi/Maze"},
            "buttons": [],
        },
        {"ok": True, "maze": {"phase": "TuneUp", "tuneup_store": {"active": False}}},
    )
    assert m_stale_inactive.state != ScreenState.TUNE_UP

    # 4. Normal active MazeTuneUp still resolves to TUNE_UP / MazeTuneUp
    m_active_tu = resolve_ui_graph(
        {
            "ok": True,
            "nav": {"in_transition": False, "active_node": "GameUi/Maze"},
            "buttons": [
                {
                    "name": "DoneButton",
                    "path": "SafeArea/GameUi/Maze/TuneUp/DoneButton",
                    "text": "Done",
                    "x": 1755,
                    "y": 931,
                    "interactable": True,
                }
            ],
        },
        {"ok": True, "maze": {"phase": "TuneUp", "tuneup_store": {"active": True}}},
    )
    assert m_active_tu.state == ScreenState.TUNE_UP
    assert m_active_tu.node_id == "MazeTuneUp"

    # 5. Legacy unit tests with maze.phase == "TuneUp" and no prepare button still resolve to TUNE_UP
    m_legacy_tu = resolve_ui_graph(
        {
            "ok": True,
            "nav": {"in_transition": False, "active_node": "GameUi/Maze"},
            "buttons": [],
        },
        {"ok": True, "maze": {"phase": "TuneUp"}},
    )
    assert m_legacy_tu.state == ScreenState.TUNE_UP
    assert m_legacy_tu.node_id == "MazeTuneUp"


def test_screen_navigator_cooldown_wait_does_not_trigger_stuck(tmp_path: Path) -> None:
    graph = NavigationGraph.load_default()
    logger = _make_logger(tmp_path)
    try:
        class _CooldownToggleInput:
            def __init__(self) -> None:
                self.allow_click = False
                self.clicks: list[str] = []

            def click_button(
                self,
                path: str,
                _fallback_xy: tuple[int, int] | None = None,
                _client_size: tuple[int, int] | None = None,
            ) -> bool:
                if not self.allow_click:
                    return False
                self.clicks.append(path)
                return True

        inp = _CooldownToggleInput()
        nav = ScreenNavigator(graph, inp, logger, max_same_edge_retries=2)
        loc = ResolvedLocation(
            node_id="Home",
            screen_state=ScreenState.OUTSIDE_MAZE,
            ui_match=UiNodeMatch(
                state=ScreenState.OUTSIDE_MAZE,
                node_id="Home",
                buttons={"quest_tab": (1147, 946)},
                button_paths={"quest_tab": "FooterUi/FooterFrame/QuestButtonContainer/QuestButton"},
            ),
        )
        # 10 consecutive cooldown WAIT ticks must NEVER trigger STUCK
        for _ in range(10):
            res = nav.step_toward("QuestTop", loc, hwnd=101, client_size=CANONICAL_SIZE)
            assert res.status == NavStatus.WAIT
        assert inp.clicks == []

        # Subsequent real clicks succeed up to max_same_edge_retries=2, then 3rd reports STUCK without extra click
        inp.allow_click = True
        assert nav.step_toward("QuestTop", loc, hwnd=101, client_size=CANONICAL_SIZE).status == NavStatus.STEPPED
        assert nav.step_toward("QuestTop", loc, hwnd=101, client_size=CANONICAL_SIZE).status == NavStatus.STEPPED
        assert nav.step_toward("QuestTop", loc, hwnd=101, client_size=CANONICAL_SIZE).status == NavStatus.STUCK
        assert len(inp.clicks) == 2

        # Modal unwind WAIT ticks also do not count toward STUCK
        inp.allow_click = False
        nav.reset()
        modal_loc = ResolvedLocation(
            node_id="ResultDefeat",
            screen_state=ScreenState.DEFEAT,
            window_stack=("RewardModalWindow",),
            ui_match=UiNodeMatch(
                state=ScreenState.DEFEAT,
                node_id="ResultDefeat",
                window_stack=("RewardModalWindow",),
                buttons={"popup_close": (960, 900)},
                button_paths={"popup_close": "RewardModalWindow/OkButton"},
            ),
        )
        for _ in range(5):
            assert nav.step_toward("QuestTop", modal_loc, hwnd=101, client_size=CANONICAL_SIZE).status == NavStatus.WAIT
        inp.allow_click = True
        assert nav.step_toward("QuestTop", modal_loc, hwnd=101, client_size=CANONICAL_SIZE).status == NavStatus.STEPPED
    finally:
        logger.close()


def test_joint_tactic_top_window_navigation_both_directions(tmp_path: Path) -> None:
    graph = NavigationGraph.load_default()
    logger = _make_logger(tmp_path)
    try:
        jt_ui = {
            "ok": True,
            "nav": {
                "in_transition": False,
                "active_node": "GameUi/QuestTop",
                "active_window": "GameUi/JointTacticTopWindow",
                "window_stack": ["GameUi/JointTacticTopWindow"],
            },
            "buttons": [
                {
                    "name": "SchoolTacticButton",
                    "path": "GameUi/JointTacticTopWindow/Layout/Container/SchoolTacticButton",
                    "text": "",
                    "x": 640,
                    "y": 540,
                    "canvas_order": 20,
                },
                {
                    "name": "JointTacticButton",
                    "path": "GameUi/JointTacticTopWindow/Layout/Container/JointTacticButton",
                    "text": "Left: 10",
                    "x": 1280,
                    "y": 540,
                    "canvas_order": 20,
                },
                {
                    "name": "CloseButton",
                    "path": "Overlay Canvas/SafeArea/GameUi/JointTacticTopWindow/CloseButton",
                    "text": "",
                    "x": 1800,
                    "y": 60,
                    "canvas_order": 20,
                },
            ],
        }
        loc_stacked = graph.resolve_location(jt_ui)
        assert loc_stacked.node_id == "JointTacticTopWindow"
        assert loc_stacked.screen_state == ScreenState.OUTSIDE_MAZE

        # 1. Targeting SchoolTacticalExercise clicks SchoolTacticButton (does NOT close modal)
        spy_ex = SpyBridgeInput()
        nav_ex = ScreenNavigator(graph, spy_ex, logger)
        res_ex = nav_ex.step_toward(
            {"SchoolTacticalExercise"}, loc_stacked, hwnd=101, client_size=CANONICAL_SIZE
        )
        assert res_ex.status == NavStatus.STEPPED
        assert (
            spy_ex.button_clicks[-1][0]
            == "GameUi/JointTacticTopWindow/Layout/Container/SchoolTacticButton"
        )

        # 2. Targeting Home or QuestTop closes the modal via CloseButton
        spy_home = SpyBridgeInput()
        nav_home = ScreenNavigator(graph, spy_home, logger)
        res_home = nav_home.step_toward(
            {"Home"}, loc_stacked, hwnd=101, client_size=CANONICAL_SIZE
        )
        assert res_home.status == NavStatus.STEPPED
        assert (
            spy_home.button_clicks[-1][0]
            == "Overlay Canvas/SafeArea/GameUi/JointTacticTopWindow/CloseButton"
        )

        spy_quest = SpyBridgeInput()
        nav_quest = ScreenNavigator(graph, spy_quest, logger)
        res_quest = nav_quest.step_toward(
            {"QuestTop"}, loc_stacked, hwnd=101, client_size=CANONICAL_SIZE
        )
        assert res_quest.status == NavStatus.STEPPED
        assert (
            spy_quest.button_clicks[-1][0]
            == "Overlay Canvas/SafeArea/GameUi/JointTacticTopWindow/CloseButton"
        )
    finally:
        logger.close()


def test_action_cycle_detector_two_step_ping_pong_and_resets() -> None:
    det = ActionCycleDetector(repeat_limit=25, cycle_pairs=12)
    a = (ScreenState.OUTSIDE_MAZE, "Nav -> TacticExercises")
    b = (ScreenState.PROMO_POPUP, "Promo -> dismiss")

    for i in range(11):
        assert det.record(a) is None
        det.reset_streak()  # Intervening WAIT must not clear ping-pong history
        assert det.record(b) is None

    assert det.record(a) is None
    reason = det.record(b)
    assert reason is not None
    assert "2-step cycle" in reason

    # Exempt state reset clears history
    det.reset()
    assert det.record(a) is None
    assert det.record(b) is None

    # 1-step repeat does not fire early at 24 and stops at 25
    det2 = ActionCycleDetector(repeat_limit=25, cycle_pairs=12)
    for _ in range(24):
        assert det2.record(a) is None
    repeat_reason = det2.record(a)
    assert repeat_reason is not None
    assert "repeating" in repeat_reason


