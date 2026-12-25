"""Unit tests for MainQuestRunner (Task 3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from muvluv_assist.config import AppConfig, MainQuestConfig, RunnerConfig
from muvluv_assist.logging_setup import AssistLogger
from muvluv_assist.main_quest.runner import MainQuestRunner
from muvluv_assist.vision.roi import CANONICAL_SIZE
from muvluv_assist.win32.window import WindowInfo


class FakeClock:
    def __init__(self, start: float = 100.0) -> None:
        self.now = start

    def __call__(self) -> float:
        return self.now

    def sleep(self, sec: float) -> None:
        self.now += sec


class FakeWindowController:
    def __init__(self, client_size: tuple[int, int] = CANONICAL_SIZE) -> None:
        self.client_size = client_size
        self.capture_calls = 0

    def find_window(self) -> WindowInfo:
        return WindowInfo(
            hwnd=202,
            pid=4000,
            title="MUV-LUV GIRLS GARDEN X",
            iconic=False,
            foreground=False,
            client_size=self.client_size,
        )

    def capture_rgb(self, _hwnd: int) -> None:
        self.capture_calls += 1
        return None


class SpyBridgeInput:
    def __init__(
        self,
        ui_sequence: list[dict[str, Any]],
        state_sequence: list[dict[str, Any] | None] | None = None,
        *,
        skip_result: dict[str, Any] | None = None,
        advance_on_wait: bool = False,
    ) -> None:
        self.ui_sequence = ui_sequence
        self.state_sequence = state_sequence or [None]
        self.skip_result = skip_result
        self.advance_on_wait = advance_on_wait
        self.idx = 0
        self.button_clicks: list[str] = []
        self.client_clicks: list[tuple[int, int]] = []
        self.skip_calls = 0

    def get_ui(self) -> dict[str, Any]:
        val = self.ui_sequence[min(self.idx, len(self.ui_sequence) - 1)]
        if self.advance_on_wait:
            self.idx += 1
        return val

    def get_state(self) -> dict[str, Any] | None:
        return self.state_sequence[min(self.idx, len(self.state_sequence) - 1)]

    def click_button(
        self,
        path: str,
        fallback_canonical_xy: tuple[int, int] | None = None,
        client_size: tuple[int, int] | None = None,
        text: str = "",
    ) -> bool:
        self.button_clicks.append(path)
        self.idx += 1
        return True

    def click_client(
        self,
        hwnd: int,
        canonical_xy: tuple[int, int],
        client_size: tuple[int, int],
    ) -> bool:
        self.client_clicks.append(canonical_xy)
        self.idx += 1
        return True

    def trigger_battle_skip(self) -> dict[str, Any]:
        self.skip_calls += 1
        res = self.skip_result or {"ok": True, "skipped": True}
        if res.get("skipped"):
            self.idx += 1
        return res


def _home_ui() -> dict[str, Any]:
    return {
        "ok": True,
        "nav": {"in_transition": False, "active_node": "Home"},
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


def _quest_top_ui() -> dict[str, Any]:
    return {
        "ok": True,
        "nav": {"in_transition": False, "active_node": "GameUi/QuestTop"},
        "buttons": [
            {
                "name": "MainQuest",
                "path": "GameUi/QuestTop/Container/MainQuest/MainQuest",
                "text": "Ch4-110-2",
                "x": 1298,
                "y": 320,
                "canvas_order": 10,
            }
        ],
    }


def _main_quest_ui(
    *,
    difficulty: str | None = "normal",
    standby_text: str | None = "Start Quest",
) -> dict[str, Any]:
    buttons: list[dict[str, Any]] = [
        {
            "name": "Scale Button Variant Change Difficulty",
            "path": "CenterBottom/Buttons/Change Difficulity Button Container/Scale Button Variant Change Difficulty",
            "text": "Difficulty",
            "x": 1712,
            "y": 779,
            "canvas_order": 10,
        }
    ]
    if difficulty == "normal":
        buttons.append(
            {
                "name": "RightArrow",
                "path": "MapContainer/NormalMapComponent/Arrows/RightArrow",
                "text": "",
                "x": 1480,
                "y": 919,
                "canvas_order": 10,
            }
        )
    elif difficulty == "hard":
        buttons.append(
            {
                "name": "HardRankingButton",
                "path": "HardBattle/HardRankingButton",
                "text": "",
                "x": 1600,
                "y": 200,
                "canvas_order": 10,
            }
        )
    if standby_text is not None:
        buttons.append(
            {
                "name": "Scale Button Variant MainQuestStandby",
                "path": "MiddleDown/ButtonContainer/ButtonContainer/Scale Button Variant MainQuestStandby",
                "text": standby_text,
                "x": 1675,
                "y": 944,
                "canvas_order": 10,
            }
        )
    return {
        "ok": True,
        "nav": {"in_transition": False, "active_node": "GameUi/MainQuest"},
        "buttons": buttons,
    }


def _quest_prep_ui(*, auto_party_open: bool = False) -> dict[str, Any]:
    if auto_party_open:
        return {
            "ok": True,
            "nav": {"in_transition": False, "active_node": "GameUi/AutoPartyWindow"},
            "buttons": [
                {
                    "name": "Scale Button",
                    "path": "SafeArea/GameUi/AutoPartyWindow/IconContainer/Image (3)/Scale Button",
                    "text": "Balance",
                    "x": 1150,
                    "y": 540,
                    "canvas_order": 20,
                }
            ],
        }
    return {
        "ok": True,
        "nav": {"in_transition": False, "active_node": "GameUi/QuestPreparation"},
        "buttons": [
            {
                "name": "AutoPartyButton",
                "path": "SafeArea/GameUi/QuestPreparation/AutoPartyButton",
                "text": "Auto",
                "x": 1450,
                "y": 940,
                "canvas_order": 10,
            },
            {
                "name": "Sortie Scale Button",
                "path": "SafeArea/GameUi/QuestPreparation/Sortie Scale Button",
                "text": "Deploy",
                "x": 1730,
                "y": 940,
                "canvas_order": 10,
            },
        ],
    }


def _combat_ui() -> dict[str, Any]:
    return {
        "ok": True,
        "nav": {"in_transition": False, "active_node": "Combat"},
        "buttons": [
            {
                "name": "Skip Button",
                "path": "Safe Area/Right Top Anchor/Navigation Hud/Skip Button",
                "text": "",
                "x": 1807,
                "y": 94,
                "canvas_order": 10,
            }
        ],
    }


def _result_victory_ui() -> dict[str, Any]:
    return {
        "ok": True,
        "has_result_nav": True,
        "last_battle_outcome": "Victory",
        "buttons": [
            {
                "name": "Next Button",
                "path": "Safe Area/Center Anchor/Result Navigation/Next Button",
                "text": "Next",
                "x": 1720,
                "y": 935,
                "canvas_order": 20,
            }
        ],
    }


def _result_defeat_ui() -> dict[str, Any]:
    return {
        "ok": True,
        "has_result_nav": True,
        "last_battle_outcome": "Defeat",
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


def _scenario_ui(*, menu: bool = True, skip: bool = False, choice: bool = False) -> dict[str, Any]:
    buttons: list[dict[str, Any]] = []
    if menu:
        buttons.append(
            {
                "name": "MenuButton",
                "path": "RightTop/Menu/Container/MenuButton",
                "text": "",
                "x": 1860,
                "y": 60,
                "canvas_order": 10,
            }
        )
    if skip:
        buttons.append(
            {
                "name": "SkipButton",
                "path": "Menu/MenuButtons/Container/SkipButton",
                "text": "Skip",
                "x": 1297,
                "y": 60,
                "canvas_order": 10,
            }
        )
    if choice:
        buttons.append(
            {
                "name": "ChoiceElement",
                "path": "UI/Choce/Container/ChoiceElement",
                "text": "Answer A",
                "x": 1442,
                "y": 448,
                "canvas_order": 10,
            }
        )
    return {
        "ok": True,
        "nav": {"in_transition": False, "active_node": "GameUi/Scenario"},
        "buttons": buttons,
    }


def _reward_modal_ui() -> dict[str, Any]:
    return {
        "ok": True,
        "nav": {
            "in_transition": False,
            "active_node": "GameUi/MainQuest",
            "active_window": "GameUi/RewardModalWindow",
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


def _mq_state(
    *,
    normal_playable: bool = True,
    normal_kind: str = "battle",
    normal_cleared_all: bool = False,
    hard_playable: bool = True,
    hard_kind: str = "battle",
    hard_locked: bool = False,
    hard_cleared_all: bool = False,
) -> dict[str, Any]:
    return {
        "ok": True,
        "memory_db_ready": True,
        "in_battle": False,
        "main_quest": {
            "normal": {
                "location_master_id": 1001,
                "name": "Normal",
                "cleared_sequence": 120,
                "max_sequence": 150,
                "total_nodes": 150,
                "next_sequence": None if normal_cleared_all else 121,
                "next_node_name": None if normal_cleared_all else "Ch4-110-7",
                "next_node_kind": "none" if normal_cleared_all else normal_kind,
                "is_open": True,
                "is_locked_by_previous": False,
                "is_cleared_all": normal_cleared_all,
                "playable": normal_playable,
            },
            "hard": {
                "location_master_id": 1002,
                "name": "Hard",
                "cleared_sequence": 50,
                "max_sequence": 150,
                "total_nodes": 150,
                "next_sequence": None if hard_cleared_all else 51,
                "next_node_name": None if hard_cleared_all else "Ch2-50-3",
                "next_node_kind": "none" if hard_cleared_all else hard_kind,
                "is_open": True,
                "is_locked_by_previous": hard_locked,
                "is_cleared_all": hard_cleared_all,
                "playable": hard_playable,
            },
        },
    }


def test_main_quest_routes_from_home_and_completes_battle(tmp_path: Path) -> None:
    cfg = AppConfig(
        main_quest=MainQuestConfig(mode="normal", auto_formation="balance", equip_memory=False),
        runner=RunnerConfig(max_runs=1),
    )
    cfg.window.min_battle_interval_sec = 0.0
    clock = FakeClock()
    inp = SpyBridgeInput(
        ui_sequence=[
            _home_ui(),
            _quest_top_ui(),
            _main_quest_ui(difficulty="normal", standby_text="Start Quest"),
            _quest_prep_ui(auto_party_open=False),
            _quest_prep_ui(auto_party_open=True),
            _quest_prep_ui(auto_party_open=False),
            _combat_ui(),
            _result_victory_ui(),
        ],
        state_sequence=[_mq_state()] * 8,
    )
    logger = AssistLogger(log_dir=tmp_path)
    try:
        runner = MainQuestRunner(
            cfg,
            FakeWindowController(),  # type: ignore[arg-type]
            inp,  # type: ignore[arg-type]
            object(),  # type: ignore[arg-type]
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=clock.sleep,
            monotonic_fn=clock,
        )
        completed = runner.run(max_steps=15)
        assert completed == 1
        assert runner.stopped is True
        assert inp.button_clicks == [
            "FooterUi/FooterFrame/QuestButtonContainer/QuestButton",
            "GameUi/QuestTop/Container/MainQuest/MainQuest",
            "MiddleDown/ButtonContainer/ButtonContainer/Scale Button Variant MainQuestStandby",
            "SafeArea/GameUi/QuestPreparation/AutoPartyButton",
            "SafeArea/GameUi/AutoPartyWindow/IconContainer/Image (3)/Scale Button",
            "SafeArea/GameUi/QuestPreparation/Sortie Scale Button",
            "Safe Area/Right Top Anchor/Navigation Hud/Skip Button",
            "Safe Area/Center Anchor/Result Navigation/Next Button",
        ]
    finally:
        logger.close()


def test_main_quest_mid_swap_waits_without_double_toggle(tmp_path: Path) -> None:
    cfg = AppConfig(main_quest=MainQuestConfig(mode="hard"), runner=RunnerConfig(max_runs=1))
    cfg.window.min_battle_interval_sec = 0.0
    clock = FakeClock()
    # Normal -> click Difficulty -> 2 frames of mid-swap indeterminate (None) -> Hard -> Start Quest
    inp = SpyBridgeInput(
        ui_sequence=[
            _main_quest_ui(difficulty="normal"),
            _main_quest_ui(difficulty=None),
            _main_quest_ui(difficulty=None),
            _main_quest_ui(difficulty="hard"),
        ],
        state_sequence=[_mq_state()] * 4,
    )
    logger = AssistLogger(log_dir=tmp_path)
    try:
        runner = MainQuestRunner(
            cfg,
            FakeWindowController(),  # type: ignore[arg-type]
            inp,  # type: ignore[arg-type]
            object(),  # type: ignore[arg-type]
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=clock.sleep,
            monotonic_fn=clock,
        )
        assert runner.step_once() == "MainQuest -> switch difficulty (hard)"
        assert runner.step_once() == "WAIT"
        assert runner.step_once() == "WAIT"
        # Advance index manually since WAIT did not click
        inp.idx = 3
        assert runner.step_once() == "MainQuest -> start"
        assert inp.button_clicks == [
            "CenterBottom/Buttons/Change Difficulity Button Container/Scale Button Variant Change Difficulty",
            "MiddleDown/ButtonContainer/ButtonContainer/Scale Button Variant MainQuestStandby",
        ]
    finally:
        logger.close()


def test_main_quest_scenario_one_shot_skip_choices_and_reward_modal(tmp_path: Path) -> None:
    cfg = AppConfig(main_quest=MainQuestConfig(mode="normal", auto_skip_scenario=True))
    clock = FakeClock()
    inp = SpyBridgeInput(
        ui_sequence=[
            _main_quest_ui(difficulty="normal", standby_text="Play Scenario"),
            _scenario_ui(menu=True, skip=False, choice=False),
            _scenario_ui(menu=True, skip=True, choice=False),
            _scenario_ui(menu=True, skip=True, choice=False),  # fast-forwarding -> WAIT
            _scenario_ui(menu=True, skip=True, choice=True),   # choice visible -> click choice, NEVER skip
            _reward_modal_ui(),
            _main_quest_ui(difficulty="normal", standby_text="Start Quest"),
        ],
        state_sequence=[_mq_state(normal_kind="scenario")] * 6 + [_mq_state(normal_kind="battle")],
    )
    logger = AssistLogger(log_dir=tmp_path)
    try:
        runner = MainQuestRunner(
            cfg,
            FakeWindowController(),  # type: ignore[arg-type]
            inp,  # type: ignore[arg-type]
            object(),  # type: ignore[arg-type]
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=clock.sleep,
            monotonic_fn=clock,
        )
        assert runner.step_once() == "MainQuest -> start"
        assert runner.step_once() == "Scenario -> menu"
        assert runner.step_once() == "Scenario -> toggle skip"
        assert runner.step_once() == "WAIT"
        inp.idx = 4
        assert runner.step_once() == "Scenario -> choice"
        assert runner.step_once() == "Promo -> dismiss"
        assert runner.step_once() == "MainQuest -> start"
        assert inp.button_clicks == [
            "MiddleDown/ButtonContainer/ButtonContainer/Scale Button Variant MainQuestStandby",
            "RightTop/Menu/Container/MenuButton",
            "Menu/MenuButtons/Container/SkipButton",
            "UI/Choce/Container/ChoiceElement",
            "SafeArea/GameUi/RewardModalWindow/ModalFrame Reward Variant/Frame/UnderCenter/Buttons/Ok Button Variant",
            "MiddleDown/ButtonContainer/ButtonContainer/Scale Button Variant MainQuestStandby",
        ]
    finally:
        logger.close()


def test_main_quest_scenario_passive_when_auto_skip_disabled(tmp_path: Path) -> None:
    cfg = AppConfig(main_quest=MainQuestConfig(mode="normal", auto_skip_scenario=False))
    clock = FakeClock()
    inp = SpyBridgeInput(
        ui_sequence=[_scenario_ui(menu=True, skip=True, choice=True)],
        state_sequence=[_mq_state(normal_kind="scenario")],
    )
    logger = AssistLogger(log_dir=tmp_path)
    try:
        runner = MainQuestRunner(
            cfg,
            FakeWindowController(),  # type: ignore[arg-type]
            inp,  # type: ignore[arg-type]
            object(),  # type: ignore[arg-type]
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=clock.sleep,
            monotonic_fn=clock,
        )
        assert runner.step_once() == "WAIT"
        assert inp.button_clicks == []
    finally:
        logger.close()


def test_main_quest_sequential_switch_on_memory_db_unplayable_and_maze_gate(tmp_path: Path) -> None:
    cfg = AppConfig(main_quest=MainQuestConfig(mode="normal_then_hard"))
    clock = FakeClock()
    # Normal hit a maze_gate -> switches to Hard; Hard is cleared_all -> stops cleanly
    inp = SpyBridgeInput(
        ui_sequence=[
            _main_quest_ui(difficulty="normal"),
            _main_quest_ui(difficulty="normal"),
        ],
        state_sequence=[
            _mq_state(normal_playable=False, normal_kind="maze_gate", hard_playable=True),
            _mq_state(normal_playable=False, normal_kind="maze_gate", hard_playable=False, hard_cleared_all=True),
        ],
    )
    logger = AssistLogger(log_dir=tmp_path)
    try:
        runner = MainQuestRunner(
            cfg,
            FakeWindowController(),  # type: ignore[arg-type]
            inp,  # type: ignore[arg-type]
            object(),  # type: ignore[arg-type]
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=clock.sleep,
            monotonic_fn=clock,
        )
        # First tick sees Normal maze_gate -> switches active_difficulty to hard -> sees Hard playable -> clicks Change Difficulty
        res1 = runner.step_once()
        assert runner.active_difficulty == "hard"
        assert res1 == "MainQuest -> switch difficulty (hard)"

        # When both Normal and Hard are unplayable (e.g. locked), stops immediately with 0 clicks
        inp2 = SpyBridgeInput(
            ui_sequence=[_main_quest_ui(difficulty="normal")],
            state_sequence=[
                _mq_state(normal_playable=False, normal_kind="maze_gate", hard_playable=False, hard_locked=True)
            ],
        )
        runner2 = MainQuestRunner(
            cfg,
            FakeWindowController(),  # type: ignore[arg-type]
            inp2,  # type: ignore[arg-type]
            object(),  # type: ignore[arg-type]
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=clock.sleep,
            monotonic_fn=clock,
        )
        assert runner2.step_once() == "STOP"
        assert runner2.stopped is True
        assert inp2.button_clicks == []
    finally:
        logger.close()


def test_main_quest_ui_only_fallback_missing_standby_and_locked_toggle(tmp_path: Path) -> None:
    cfg = AppConfig(main_quest=MainQuestConfig(mode="normal_then_hard"))
    clock = FakeClock()
    # MemoryDB absent (state=None): missing standby for 3 ticks advances to hard
    inp = SpyBridgeInput(
        ui_sequence=[_main_quest_ui(difficulty="normal", standby_text=None)],
        state_sequence=[None],
    )
    logger = AssistLogger(log_dir=tmp_path)
    try:
        runner = MainQuestRunner(
            cfg,
            FakeWindowController(),  # type: ignore[arg-type]
            inp,  # type: ignore[arg-type]
            object(),  # type: ignore[arg-type]
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=clock.sleep,
            monotonic_fn=clock,
        )
        assert runner.step_once() == "WAIT"
        assert runner.step_once() == "WAIT"
        assert runner.step_once() == "MainQuest -> advance difficulty"
        assert runner.active_difficulty == "hard"

        # Now on hard, difficulty stays "normal" for 3 toggle clicks -> locked -> stops cleanly
        assert runner.step_once() == "MainQuest -> switch difficulty (hard)"
        assert runner.step_once() == "MainQuest -> switch difficulty (hard)"
        assert runner.step_once() == "MainQuest -> switch difficulty (hard)"
        assert runner.step_once() == "STOP"
        assert runner.stopped is True
    finally:
        logger.close()


def test_main_quest_defeat_retries_then_switches_difficulty_or_stops(tmp_path: Path) -> None:
    cfg = AppConfig(main_quest=MainQuestConfig(mode="hard_then_normal", max_defeat_retries=1))
    clock = FakeClock()
    inp = SpyBridgeInput(
        ui_sequence=[
            _result_defeat_ui(),
            _result_defeat_ui(),
        ],
        state_sequence=[_mq_state()] * 2,
    )
    logger = AssistLogger(log_dir=tmp_path)
    try:
        runner = MainQuestRunner(
            cfg,
            FakeWindowController(),  # type: ignore[arg-type]
            inp,  # type: ignore[arg-type]
            object(),  # type: ignore[arg-type]
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=clock.sleep,
            monotonic_fn=clock,
        )
        assert runner.active_difficulty == "hard"
        assert runner.step_once() == "Defeat -> retry"
        res2 = runner.step_once()
        assert res2 == "Defeat -> Home (switch difficulty)"
        assert runner.active_difficulty == "normal"
        assert runner.stopped is False
        assert inp.button_clicks == [
            "Safe Area/Center Anchor/Result Navigation/Replay Button",
            "Safe Area/Center Anchor/Result Navigation/Home Button",
        ]

        # On final difficulty, hitting defeat limit stops cleanly
        assert runner.step_once() == "Defeat -> retry"
        assert runner.step_once() == "STOP"
        assert runner.stopped is True
    finally:
        logger.close()


def test_main_quest_aborts_with_zero_clicks_on_active_run_barrier(tmp_path: Path) -> None:
    cfg = AppConfig(main_quest=MainQuestConfig(mode="normal"))
    clock = FakeClock()
    inp = SpyBridgeInput(
        ui_sequence=[
            {
                "ok": True,
                "nav": {"in_transition": False, "active_node": "GameUi/Maze"},
                "buttons": [],
            }
        ],
        state_sequence=[
            {"ok": True, "in_battle": False, "maze": {"phase": "RouteSelection"}}
        ],
    )
    logger = AssistLogger(log_dir=tmp_path)
    try:
        runner = MainQuestRunner(
            cfg,
            FakeWindowController(),  # type: ignore[arg-type]
            inp,  # type: ignore[arg-type]
            object(),  # type: ignore[arg-type]
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=clock.sleep,
            monotonic_fn=clock,
        )
        assert runner.step_once() == "STOP"
        assert runner.stopped is True
        assert inp.button_clicks == []
        assert inp.client_clicks == []
    finally:
        logger.close()


def test_main_quest_scenario_resets_skip_toggle_once_after_8s_wait(tmp_path: Path) -> None:
    cfg = AppConfig(main_quest=MainQuestConfig(mode="normal", auto_skip_scenario=True))
    clock = FakeClock(start=10.0)
    inp = SpyBridgeInput(
        ui_sequence=[_scenario_ui(menu=True, skip=True, choice=False)],
        state_sequence=[_mq_state(normal_kind="scenario")],
    )
    logger = AssistLogger(log_dir=tmp_path)
    try:
        runner = MainQuestRunner(
            cfg,
            FakeWindowController(),  # type: ignore[arg-type]
            inp,  # type: ignore[arg-type]
            object(),  # type: ignore[arg-type]
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=clock.sleep,
            monotonic_fn=clock,
        )
        assert runner.step_once() == "Scenario -> toggle skip"
        clock.now = 15.0
        assert runner.step_once() == "WAIT"
        clock.now = 19.0  # >8s elapsed -> resets _scenario_skip_toggled once
        assert runner.step_once() == "WAIT"
        assert runner.step_once() == "Scenario -> toggle skip"
        # After retry, another >8s wait does NOT reset again
        clock.now = 30.0
        assert runner.step_once() == "WAIT"
        assert runner.step_once() == "WAIT"
        assert len(inp.button_clicks) == 2
    finally:
        logger.close()


def test_main_quest_difficulty_swap_and_unreachable_stall_timeout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from muvluv_assist.maze.states import ScreenObservation, ScreenState

    # 1. Indeterminate difficulty_swap past _MID_SWAP_STALL_SEC accumulates stall timer and stops
    cfg = AppConfig(
        main_quest=MainQuestConfig(mode="hard"),
        runner=RunnerConfig(stall_timeout_sec=10.0),
    )
    clock = FakeClock(start=0.0)
    inp = SpyBridgeInput(
        ui_sequence=[_main_quest_ui(difficulty=None)],
        state_sequence=[_mq_state()],
    )
    logger = AssistLogger(log_dir=tmp_path / "mq_swap_stall")
    try:
        runner = MainQuestRunner(
            cfg,
            FakeWindowController(),  # type: ignore[arg-type]
            inp,  # type: ignore[arg-type]
            object(),  # type: ignore[arg-type]
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=clock.sleep,
            monotonic_fn=clock,
        )
        assert runner.step_once() == "WAIT"  # starts _diff_swap_started_at=0.0
        clock.now = 11.0  # > _MID_SWAP_STALL_SEC (10.0) -> starts unknown_since=11.0
        assert runner.step_once() == "WAIT"
        assert runner.unknown_since == 11.0
        clock.now = 22.0  # 22.0 - 11.0 >= stall_timeout_sec (10.0) -> STOP
        assert runner.step_once() == "STOP"
        assert runner.stopped is True
        assert runner.aborted is True

        # 2. UNREACHABLE unexpected state also times out via _check_stall
        clock2 = FakeClock(start=0.0)
        monkeypatch.setattr(
            "muvluv_assist.main_quest.runner.classify_screen",
            lambda *_a, **_kw: ScreenObservation(state=ScreenState.SIM_HUB, header_text="Unmapped"),
        )
        from PIL import Image

        class _FrameWinCtrl(FakeWindowController):
            def capture_rgb(self, _hwnd: int):
                return Image.new("RGB", CANONICAL_SIZE, (16, 36, 92))

        class _EmptyInput:
            def click_client(self, *_a):
                return True

        r_u = MainQuestRunner(
            cfg,
            _FrameWinCtrl(),  # type: ignore[arg-type]
            _EmptyInput(),  # type: ignore[arg-type]
            object(),  # type: ignore[arg-type]
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=clock2.sleep,
            monotonic_fn=clock2,
        )
        assert r_u.step_once() == "WAIT"
        assert r_u.unknown_since == 0.0
        clock2.now = 11.0
        assert r_u.step_once() == "STOP"
        assert r_u.stopped is True
        assert r_u.aborted is True
    finally:
        logger.close()


