"""Tests for Direct-Bridge-First, Zero-OCR Fast Path and `click_button` pathing (v2.15.0)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytest

from muvluv_assist.activities.runner import ExtracurricularRunner
from muvluv_assist.config import (
    AppConfig,
    CombatConfig,
    EventConfig,
    ExercisesConfig,
    ExtracurricularConfig,
    RunnerConfig,
    SimulationConfig,
    StartAreaConfig,
    TuneUpConfig,
    WindowConfig,
)
from muvluv_assist.exercises.runner import ExercisesRunner
from muvluv_assist.logging_setup import AssistLogger
from muvluv_assist.maze.runner import MazeRunner
from muvluv_assist.maze.states import ScreenState
from muvluv_assist.maze.tuneup import TuneUpSpender, _detect_active_tab
from muvluv_assist.maze.ui_graph import resolve_ui_graph
from muvluv_assist.simulation.runner import SimulationRunner
from muvluv_assist.vision.ocr import OcrEngine
from muvluv_assist.vision.roi import CANONICAL_SIZE
from muvluv_assist.win32.window import WindowInfo


class SpyWindowController:
    """Window controller counting `capture_rgb` calls (raises if unexpected)."""

    def __init__(
        self,
        frames: list[Image.Image] | None = None,
        client_size: tuple[int, int] = CANONICAL_SIZE,
    ) -> None:
        self.frames = frames or []
        self.idx = 0
        self.client_size = client_size
        self.capture_calls = 0

    def find_window(self) -> WindowInfo:
        return WindowInfo(
            hwnd=101,
            pid=3960,
            title="MUV-LUV GIRLS GARDEN X",
            iconic=False,
            foreground=False,
            client_size=self.client_size,
        )

    def capture_rgb(self, _hwnd: int) -> Image.Image | None:
        self.capture_calls += 1
        if self.idx >= len(self.frames):
            return None
        return self.frames[self.idx]


class SpyOcrEngine:
    """Fake OCR engine tracking `read_text`/`read_int` calls."""

    def __init__(self, real_ocr: OcrEngine | None = None) -> None:
        self.real_ocr = real_ocr
        self.read_text_calls = 0
        self.read_int_calls = 0

    def read_text(self, bgr, enhance: bool = True) -> str:
        self.read_text_calls += 1
        if self.real_ocr is not None:
            return self.real_ocr.read_text(bgr, enhance=enhance)
        return ""

    def read_int(self, bgr) -> int | None:
        self.read_int_calls += 1
        if self.real_ocr is not None:
            return self.real_ocr.read_int(bgr)
        return None


class BridgeSpyInput:
    """Fake Direct-Bridge input controller recording `click_button`, `click_client`, and skips."""

    def __init__(
        self,
        *,
        ui_sequence: list[dict[str, Any] | None],
        state_sequence: list[dict[str, Any] | None] | None = None,
        skip_result: dict[str, Any] | None = None,
    ) -> None:
        self.ui_sequence = ui_sequence
        self.state_sequence = state_sequence or [None]
        self.step_idx = 0
        self.skip_result = skip_result
        self.button_clicks: list[tuple[str, tuple[int, int] | None, tuple[int, int] | None]] = []
        self.button_click_texts: list[str] = []
        self.client_clicks: list[tuple[int, tuple[int, int], tuple[int, int]]] = []
        self.skip_calls = 0

    def get_ui(self) -> dict[str, Any] | None:
        idx = min(self.step_idx, len(self.ui_sequence) - 1)
        return self.ui_sequence[idx]

    def get_state(self) -> dict[str, Any] | None:
        idx = min(self.step_idx, len(self.state_sequence) - 1)
        return self.state_sequence[idx]

    def click_button(
        self,
        path: str,
        fallback_canonical_xy: tuple[int, int] | None = None,
        client_size: tuple[int, int] | None = None,
        text: str = "",
    ) -> bool:
        self.button_clicks.append((path, fallback_canonical_xy, client_size))
        self.button_click_texts.append(text)
        self.step_idx += 1
        return True

    def click_client(
        self,
        hwnd: int,
        canonical_xy: tuple[int, int],
        client_size: tuple[int, int],
    ) -> bool:
        self.client_clicks.append((hwnd, canonical_xy, client_size))
        self.step_idx += 1
        return True

    def trigger_battle_skip(self) -> dict[str, Any]:
        self.skip_calls += 1
        if self.skip_result is not None:
            if self.skip_result.get("skipped"):
                self.step_idx += 1
            return self.skip_result
        return {"ok": True, "skipped": False}


@pytest.fixture(scope="module")
def ocr_engine() -> OcrEngine:
    return OcrEngine()


def _make_victory_frame() -> Image.Image:
    img = Image.new("RGB", CANONICAL_SIZE, (22, 46, 98))
    draw = ImageDraw.Draw(img)
    font_lg = ImageFont.load_default(size=44)
    draw.rectangle((660, 20, 1260, 100), fill=(245, 248, 252))
    draw.text((840, 36), "VICTORY", fill=(245, 70, 145), font=font_lg)
    draw.rectangle((400, 220, 1520, 760), fill=(245, 248, 252))
    draw.rectangle((1540, 810, 1840, 960), fill=(245, 70, 145))
    draw.text((1640, 865), "Next", fill=(255, 255, 255), font=font_lg)
    return img


def _make_defeat_frame() -> Image.Image:
    img = Image.new("RGB", CANONICAL_SIZE, (22, 46, 98))
    draw = ImageDraw.Draw(img)
    font_lg = ImageFont.load_default(size=44)
    draw.rectangle((660, 20, 1260, 100), fill=(245, 248, 252))
    draw.text((860, 36), "DEFEAT", fill=(30, 40, 60), font=font_lg)
    draw.rectangle((400, 220, 1520, 760), fill=(245, 248, 252))
    draw.rectangle((1540, 810, 1840, 960), fill=(245, 70, 145))
    draw.text((1640, 865), "Next", fill=(255, 255, 255), font=font_lg)
    return img


def test_ui_graph_maps_maze_dive_to_outside_maze():
    ui_by_name = {
        "ok": True,
        "active_screen": "QuestTop",
        "buttons": [
            {
                "name": "MazeDive",
                "path": "GameUi/QuestTop/Container/MazeDive/MazeDive",
                "text": "",
                "x": 1590,
                "y": 325,
                "interactable": True,
            }
        ],
    }
    m1 = resolve_ui_graph(ui_by_name)
    assert m1.state == ScreenState.OUTSIDE_MAZE
    assert m1.buttons["maze_dive"] == (1590, 325)
    assert m1.button_paths["maze_dive"] == "GameUi/QuestTop/Container/MazeDive/MazeDive"

    ui_by_text = {
        "ok": True,
        "active_screen": "QuestTop",
        "buttons": [
            {
                "name": "BannerButton",
                "path": "GameUi/QuestTop/BannerButton",
                "text": "Maze Dive",
                "x": 1585,
                "y": 320,
                "interactable": True,
            }
        ],
    }
    m2 = resolve_ui_graph(ui_by_text)
    assert m2.state == ScreenState.OUTSIDE_MAZE
    assert m2.buttons["maze_dive"] == (1585, 320)
    assert m2.button_paths["maze_dive"] == "GameUi/QuestTop/BannerButton"


def test_maze_runner_bridge_first_zero_ocr_and_lazy_result_capture(
    tmp_path: Path, ocr_engine: OcrEngine
):
    quest_ui = {
        "ok": True,
        "active_screen": "QuestTop",
        "buttons": [
            {
                "name": "MazeDive",
                "path": "GameUi/QuestTop/Container/MazeDive/MazeDive",
                "text": "Maze Dive",
                "x": 1590,
                "y": 325,
                "interactable": True,
            }
        ],
    }
    lobby_ui = {
        "ok": True,
        "active_screen": "Lobby",
        "buttons": [
            {
                "name": "PreparationButton",
                "path": "Panel/Buttons/PreparationButton",
                "text": "Prepare",
                "x": 1669,
                "y": 835,
                "interactable": True,
            }
        ],
    }
    prep_ui = {
        "ok": True,
        "active_screen": "PartySetup",
        "buttons": [
            {
                "name": "ExploreButton",
                "path": "Footer/ExploreButton",
                "text": "Explore",
                "x": 1730,
                "y": 940,
                "interactable": True,
            }
        ],
    }
    combat_ui = {
        "ok": True,
        "active_screen": "Battle",
        "buttons": [
            {
                "name": "Skip Button",
                "path": "Safe Area/Right Top Anchor/Navigation Hud/Skip Button",
                "text": "",
                "x": 1807,
                "y": 94,
                "interactable": True,
            }
        ],
    }
    relic_ui = {
        "ok": True,
        "active_screen": "Maze",
        "buttons": [],
    }
    rest_ui = {
        "ok": True,
        "active_screen": "Maze",
        "buttons": [
            {
                "name": "RestButton",
                "path": "Event/Choices/RestButton",
                "text": "Rest",
                "x": 1350,
                "y": 420,
                "interactable": True,
            }
        ],
    }

    state_seq = [
        {"ok": True, "in_battle": False, "maze": {"phase": "NoActiveMaze", "area": 25, "ore": 100}},
        {"ok": True, "in_battle": False, "maze": {"phase": "NoActiveMaze", "area": 25, "lobby_area": 25, "ore": 100}},
        {"ok": True, "in_battle": False, "maze": {"phase": "PartyFormation", "area": 25, "ore": 100}},
        {"ok": True, "in_battle": True, "maze": {"phase": "Battle", "area": 25, "ore": 100}},
        {"ok": True, "in_battle": True, "maze": {"phase": "Battle", "area": 25, "ore": 100}},
        {
            "ok": True,
            "in_battle": False,
            "maze": {
                "phase": "RelicSelection",
                "area": 25,
                "ore": 100,
                "offered_relics": [
                    {"name": "Alpha", "description": "Minor boost", "rarity": 1},
                    {"name": "Double Strike", "description": "Extra hit", "rarity": 3},
                    {"name": "Beta", "description": "Shield", "rarity": 1},
                ],
            },
        },
        {"ok": True, "in_battle": False, "maze": {"phase": "EncounterDecision", "area": 25, "ore": 100}},
    ]
    ui_seq = [quest_ui, lobby_ui, prep_ui, combat_ui, combat_ui, relic_ui, rest_ui]

    win_ctrl = SpyWindowController()
    ocr_spy = SpyOcrEngine()
    inp = BridgeSpyInput(
        ui_sequence=ui_seq,
        state_sequence=state_seq,
        skip_result={"ok": True, "skipped": True},
    )
    cfg = AppConfig(
        window=WindowConfig(
            screenshot_interval_sec=0.0,
            bypass_skip_lock=True,
            min_battle_interval_sec=0.0,
        ),
        start_area=StartAreaConfig(mode="fixed", target_area=25),
        combat=CombatConfig(auto_skip=True, skip_retry_sec=0.0),
        relic_priority=["Double Strike"],
    )
    logger = AssistLogger(tmp_path / "maze_zero_ocr")
    try:
        runner = MazeRunner(
            cfg,
            win_ctrl,  # type: ignore[arg-type]
            inp,  # type: ignore[arg-type]
            ocr_spy,  # type: ignore[arg-type]
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        assert runner.step_once() == "Nav -> MAZE DIVE"
        assert runner.step_once() == "Lobby -> Prepare"
        assert runner.step_once() == "Quest Prep -> Explore"
        # Combat tick 1: skipped via trigger_battle_skip
        assert runner.step_once() == "Combat -> SKIP"
        # Combat tick 2: disable bridge skip -> clicks UI skip button via click_button
        inp.skip_result = {"ok": True, "skipped": False}
        assert runner.step_once() == "Combat -> SKIP"
        # RelicSelection via MemoryDB offered_relics
        assert "Double Strike (MemoryDB)" in runner.step_once()
        # Rest via UI rest button
        assert runner.step_once() == "Rest -> Rest"

        assert win_ctrl.capture_calls == 0
        assert ocr_spy.read_text_calls == 0
        assert ocr_spy.read_int_calls == 0
        assert [p for p, _, _ in inp.button_clicks] == [
            "GameUi/QuestTop/Container/MazeDive/MazeDive",
            "Panel/Buttons/PreparationButton",
            "Footer/ExploreButton",
            "Safe Area/Right Top Anchor/Navigation Hud/Skip Button",
            "Event/Choices/RestButton",
        ]
    finally:
        logger.close()

    # Result screen (Victory / Defeat) with Result Navigation must lazily capture once for OCR
    result_ui = {
        "ok": True,
        "active_screen": "Battle",
        "buttons": [
            {
                "name": "Home Button",
                "path": "Safe Area/Center Anchor/Result Navigation/Home Button",
                "text": "Home",
                "x": 238,
                "y": 943,
                "interactable": True,
            },
            {
                "name": "Next Button",
                "path": "Safe Area/Center Anchor/Result Navigation/Next Button",
                "text": "Next",
                "x": 1682,
                "y": 943,
                "interactable": True,
            },
        ],
    }
    for frame, expected_res in (
        (_make_victory_frame(), "Victory -> Next"),
        (_make_defeat_frame(), "Defeat -> retry"),
    ):
        win_res = SpyWindowController([frame])
        ocr_res = SpyOcrEngine(ocr_engine)
        inp_res = BridgeSpyInput(
            ui_sequence=[result_ui],
            state_sequence=[{"ok": True, "in_battle": True, "maze": {"phase": "Battle", "area": 25}}],
        )
        logger_res = AssistLogger(tmp_path / f"maze_res_{expected_res.split()[0]}")
        try:
            r_res = MazeRunner(
                AppConfig(window=WindowConfig(screenshot_interval_sec=0.0)),
                win_res,  # type: ignore[arg-type]
                inp_res,  # type: ignore[arg-type]
                ocr_res,  # type: ignore[arg-type]
                logger_res,
                hotkey_checker=lambda _vk: False,
                sleep_fn=lambda _s: None,
            )
            assert r_res.step_once() == expected_res
            assert win_res.capture_calls == 1
            assert [p for p, _, _ in inp_res.button_clicks] == [
                "Safe Area/Center Anchor/Result Navigation/Next Button"
            ]
        finally:
            logger_res.close()


def test_simulation_runner_bridge_first_zero_ocr(tmp_path: Path):
    sim_hub_ui = {
        "ok": True,
        "active_screen": "SimHub",
        "buttons": [
            {
                "name": "Button Variant Attribute Cute",
                "path": "CuteButtonContainer/Cute/Button Variant Attribute Cute",
                "text": "12",
                "x": 1395,
                "y": 782,
                "interactable": True,
            }
        ],
    }
    sim_stage_ui = {
        "ok": True,
        "active_screen": "SimStage",
        "buttons": [
            {
                "name": "Preparation Scale Button",
                "path": "Footer/Preparation Scale Button",
                "text": "Ready",
                "x": 1740,
                "y": 940,
                "interactable": True,
            }
        ],
    }
    prep_ui = {
        "ok": True,
        "active_screen": "PartySetup",
        "buttons": [
            {
                "name": "Sortie Scale Button",
                "path": "Footer/Buttons/Sortie Button Container/Sortie Scale Button",
                "text": "Deploy",
                "x": 1694,
                "y": 957,
                "interactable": True,
            }
        ],
    }
    combat_ui = {
        "ok": True,
        "active_screen": "Battle",
        "buttons": [
            {
                "name": "Skip Button",
                "path": "Safe Area/Right Top Anchor/Navigation Hud/Skip Button",
                "text": "",
                "x": 1807,
                "y": 94,
                "interactable": True,
            }
        ],
    }
    state_payload = {
        "ok": True,
        "in_battle": False,
        "simulation": {
            "towers": {
                "cute": {"current_stage": 12, "attempts_left": 2, "is_open_today": True},
            }
        },
    }

    win_ctrl = SpyWindowController()
    ocr_spy = SpyOcrEngine()
    inp = BridgeSpyInput(
        ui_sequence=[sim_hub_ui, sim_stage_ui, prep_ui, combat_ui, combat_ui],
        state_sequence=[state_payload],
        skip_result={"ok": True, "skipped": True},
    )
    cfg = AppConfig(
        window=WindowConfig(
            screenshot_interval_sec=0.0,
            bypass_skip_lock=True,
            min_battle_interval_sec=0.0,
        ),
        simulation=SimulationConfig(tower="cute", auto_formation="none", auto_skip=True),
        combat=CombatConfig(skip_retry_sec=0.0),
    )
    logger = AssistLogger(tmp_path / "sim_zero_ocr")
    try:
        runner = SimulationRunner(
            cfg,
            win_ctrl,  # type: ignore[arg-type]
            inp,  # type: ignore[arg-type]
            ocr_spy,  # type: ignore[arg-type]
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        assert runner.step_once() == "Sim Hub -> cute"
        assert runner.step_once() == "Sim Stage -> Ready"
        assert runner.step_once() == "Quest Prep -> Deploy"
        assert runner.step_once() == "Combat -> SKIP"
        inp.skip_result = {"ok": True, "skipped": False}
        assert runner.step_once() == "Combat -> SKIP"

        assert win_ctrl.capture_calls == 0
        assert ocr_spy.read_text_calls == 0
        assert ocr_spy.read_int_calls == 0
        assert [p for p, _, _ in inp.button_clicks] == [
            "CuteButtonContainer/Cute/Button Variant Attribute Cute",
            "Footer/Preparation Scale Button",
            "Footer/Buttons/Sortie Button Container/Sortie Scale Button",
            "Safe Area/Right Top Anchor/Navigation Hud/Skip Button",
        ]
    finally:
        logger.close()


def test_exercises_runner_bridge_first_zero_ocr(tmp_path: Path):
    quest_ui = {
        "ok": True,
        "active_screen": "QuestTop",
        "buttons": [
            {
                "name": "TacticExercises",
                "path": "GameUi/QuestTop/Container/TacticExercises/TacticExercises",
                "text": "Exercises",
                "x": 1480,
                "y": 605,
                "interactable": True,
            }
        ],
    }
    exercises_ui = {
        "ok": True,
        "active_screen": "SchoolTacticalExercise",
        "buttons": [
            {
                "name": "Scale Button Variant Preparation",
                "path": "Footer/Scale Button Variant Preparation",
                "text": "Ready",
                "x": 1700,
                "y": 835,
                "interactable": True,
            }
        ],
    }
    prep_ui = {
        "ok": True,
        "active_screen": "PartySetup",
        "buttons": [
            {
                "name": "Sortie Scale Button",
                "path": "Footer/Buttons/Sortie Button Container/Sortie Scale Button",
                "text": "Deploy",
                "x": 1694,
                "y": 957,
                "interactable": True,
            }
        ],
    }
    combat_ui = {
        "ok": True,
        "active_screen": "Battle",
        "buttons": [
            {
                "name": "Skip Button",
                "path": "Safe Area/Right Top Anchor/Navigation Hud/Skip Button",
                "text": "",
                "x": 1807,
                "y": 94,
                "interactable": True,
            }
        ],
    }
    state_payload = {
        "ok": True,
        "in_battle": False,
        "exercises": {"attempts_left": 2, "daily_try_limit": 3, "first_difficult_sequence": 5},
    }

    win_ctrl = SpyWindowController()
    ocr_spy = SpyOcrEngine()
    inp = BridgeSpyInput(
        ui_sequence=[quest_ui, exercises_ui, prep_ui, combat_ui, combat_ui],
        state_sequence=[state_payload],
        skip_result={"ok": True, "skipped": True},
    )
    cfg = AppConfig(
        window=WindowConfig(
            screenshot_interval_sec=0.0,
            bypass_skip_lock=True,
            min_battle_interval_sec=0.0,
        ),
        exercises=ExercisesConfig(difficulty="highest", auto_formation="none", auto_skip=True),
        combat=CombatConfig(skip_retry_sec=0.0),
    )
    logger = AssistLogger(tmp_path / "ex_zero_ocr")
    try:
        runner = ExercisesRunner(
            cfg,
            win_ctrl,  # type: ignore[arg-type]
            inp,  # type: ignore[arg-type]
            ocr_spy,  # type: ignore[arg-type]
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        assert runner.step_once() == "Nav -> TacticExercises"
        assert runner.step_once() == "Exercises -> Ready"
        assert runner.step_once() == "Quest Prep -> Deploy"
        assert runner.step_once() == "Combat -> SKIP"
        inp.skip_result = {"ok": True, "skipped": False}
        assert runner.step_once() == "Combat -> SKIP"

        assert win_ctrl.capture_calls == 0
        assert ocr_spy.read_text_calls == 0
        assert ocr_spy.read_int_calls == 0
        assert [p for p, _, _ in inp.button_clicks] == [
            "GameUi/QuestTop/Container/TacticExercises/TacticExercises",
            "Footer/Scale Button Variant Preparation",
            "Footer/Buttons/Sortie Button Container/Sortie Scale Button",
            "Safe Area/Right Top Anchor/Navigation Hud/Skip Button",
        ]
    finally:
        logger.close()


def test_extracurricular_runner_bridge_first_zero_ocr(tmp_path: Path):
    quest_ui = {
        "ok": True,
        "active_screen": "QuestTop",
        "buttons": [
            {
                "name": "Mining",
                "path": "GameUi/QuestTop/Container/Mining/Mining",
                "text": "Extracurricular Activities",
                "x": 1580,
                "y": 784,
                "interactable": True,
            },
            {
                "name": "HomeButton",
                "path": "FooterUi/FooterFrame/HomeButtonContainer/HomeButton",
                "text": "Home",
                "x": 220,
                "y": 953,
                "interactable": True,
            },
        ],
    }
    volunteer_ui = {
        "ok": True,
        "active_screen": "QuestTop",
        "buttons": [
            {
                "name": "Ok Button Variant",
                "path": "Frame/UnderCenter/Buttons/Ok Button Variant",
                "text": "Collect All",
                "x": 960,
                "y": 870,
                "interactable": True,
            },
            {
                "name": "Custom First Button",
                "path": "Frame/UnderCenter/Buttons/Custom First Button",
                "text": "Do All",
                "x": 1300,
                "y": 870,
                "interactable": True,
            },
            {
                "name": "Cancel Button Variant",
                "path": "Frame/UnderCenter/Buttons/Cancel Button Variant",
                "text": "Close",
                "x": 620,
                "y": 870,
                "interactable": True,
            },
            {
                "name": "BackGround",
                "path": "SafeArea/GameUi/VolunteerWindow/ModalFrame Variant/BackGround",
                "text": "",
                "x": 960,
                "y": 506,
                "interactable": True,
            },
        ],
    }
    bulk_ui = {
        "ok": True,
        "active_screen": "QuestTop",
        "buttons": [
            {
                "name": "Ok Button Variant",
                "path": "Frame/UnderCenter/Buttons/Ok Button Variant",
                "text": "OK",
                "x": 1120,
                "y": 760,
                "interactable": True,
            },
            {
                "name": "BackGround",
                "path": "SafeArea/GameUi/VolunteerBulkActivityWindow/ModalFrame Variant/BackGround",
                "text": "",
                "x": 960,
                "y": 506,
                "interactable": True,
            },
        ],
    }
    home_ui = {
        "ok": True,
        "active_screen": "Home",
        "buttons": [
            {
                "name": "IdleActivityButton Variant",
                "path": "ContentPanelUi/Layout/IdleActivityButtonContainer/IdleActivityButton Variant",
                "text": "",
                "x": 1640,
                "y": 780,
                "interactable": True,
            },
            {
                "name": "HomeButton",
                "path": "FooterUi/FooterFrame/HomeButtonContainer/HomeButton",
                "text": "Home",
                "x": 220,
                "y": 953,
                "interactable": True,
            },
        ],
    }
    idle_ui = {
        "ok": True,
        "active_screen": "Home",
        "buttons": [
            {
                "name": "Receive Button Variant",
                "path": "Frame/UnderCenter/Buttons/Receive Button Variant",
                "text": "Collect",
                "x": 1240,
                "y": 840,
                "interactable": True,
            },
            {
                "name": "Cancel Button Variant",
                "path": "Frame/UnderCenter/Buttons/Cancel Button Variant",
                "text": "Close",
                "x": 680,
                "y": 840,
                "interactable": True,
            },
            {
                "name": "BackGround",
                "path": "SafeArea/GameUi/IdleActivityWindow/IdleActivityModalFrame Variant/BackGround",
                "text": "",
                "x": 960,
                "y": 506,
                "interactable": True,
            },
        ],
    }

    win_ctrl = SpyWindowController()
    ocr_spy = SpyOcrEngine()
    inp = BridgeSpyInput(
        ui_sequence=[
            quest_ui,
            volunteer_ui,
            volunteer_ui,
            bulk_ui,
            volunteer_ui,
            quest_ui,
            home_ui,
            idle_ui,
            idle_ui,
        ],
        state_sequence=[
            {
                "ok": True,
                "in_battle": False,
                "extracurricular": {"done_count": 1, "doing_count": 0, "unset_count": 2},
                "mining": {"current_level": 12, "point": 500},
            }
        ],
    )
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        extracurricular=ExtracurricularConfig(
            enabled=True,
            collect_all=True,
            do_all=True,
            idle_mining_collect=True,
        ),
    )
    logger = AssistLogger(tmp_path / "activities_zero_ocr")
    try:
        runner = ExtracurricularRunner(
            cfg,
            win_ctrl,  # type: ignore[arg-type]
            inp,  # type: ignore[arg-type]
            ocr_spy,  # type: ignore[arg-type]
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        summary = runner.run(max_steps=15)
        assert summary == {"collected": 1, "dispatched": 1, "idle_collected": 1}
        assert runner.stopped is True
        assert win_ctrl.capture_calls == 0
        assert ocr_spy.read_text_calls == 0
        assert ocr_spy.read_int_calls == 0
        assert [p for p, _, _ in inp.button_clicks] == [
            "GameUi/QuestTop/Container/Mining/Mining",
            "Frame/UnderCenter/Buttons/Ok Button Variant",
            "Frame/UnderCenter/Buttons/Custom First Button",
            "Frame/UnderCenter/Buttons/Ok Button Variant",
            "Frame/UnderCenter/Buttons/Cancel Button Variant",
            "FooterUi/FooterFrame/HomeButtonContainer/HomeButton",
            "ContentPanelUi/Layout/IdleActivityButtonContainer/IdleActivityButton Variant",
            "Frame/UnderCenter/Buttons/Receive Button Variant",
            "Frame/UnderCenter/Buttons/Cancel Button Variant",
        ]
    finally:
        logger.close()


def test_ui_graph_resolves_victory_and_defeat_from_last_battle_outcome():
    result_ui = {
        "ok": True,
        "active_screen": "Battle",
        "buttons": [
            {
                "name": "Home Button",
                "path": "Safe Area/Center Anchor/Result Navigation/Home Button",
                "text": "Home",
                "x": 238,
                "y": 943,
                "interactable": True,
            },
            {
                "name": "Next Button",
                "path": "Safe Area/Center Anchor/Result Navigation/Next Button",
                "text": "Next",
                "x": 1682,
                "y": 943,
                "interactable": True,
            },
        ],
    }
    m_win = resolve_ui_graph(result_ui, {"ok": True, "last_battle_outcome": "Victory"})
    assert m_win.state == ScreenState.VICTORY
    assert "next" in m_win.buttons

    m_loss = resolve_ui_graph(result_ui, {"ok": True, "last_battle_outcome": "Defeat"})
    assert m_loss.state == ScreenState.DEFEAT
    assert "next" in m_loss.buttons

    m_none = resolve_ui_graph(result_ui, {"ok": True, "last_battle_outcome": None})
    assert m_none.state is None

    m_absent = resolve_ui_graph(result_ui, None)
    assert m_absent.state is None


def test_ui_graph_prioritizes_maze_phase_and_guards_stale_battle_screen():
    # 1. Stale active_screen == "Battle" and in_battle == True with RelicSelection & no Result Navigation
    stale_battle_ui = {
        "ok": True,
        "active_screen": "Battle",
        "buttons": [],
    }
    m_relic = resolve_ui_graph(
        stale_battle_ui,
        {
            "ok": True,
            "in_battle": True,
            "last_battle_outcome": "Victory",
            "maze": {"phase": "RelicSelection", "area": 25},
        },
    )
    assert m_relic.state == ScreenState.SELECT_RELIC

    # 2. Result Navigation + Next takes priority over RelicSelection
    result_ui = {
        "ok": True,
        "active_screen": "Battle",
        "buttons": [
            {
                "name": "Next Button",
                "path": "Safe Area/Center Anchor/Result Navigation/Next Button",
                "text": "Next",
                "x": 1682,
                "y": 943,
                "interactable": True,
            },
        ],
    }
    m_victory = resolve_ui_graph(
        result_ui,
        {
            "ok": True,
            "in_battle": False,
            "last_battle_outcome": "Victory",
            "maze": {"phase": "RelicSelection", "area": 25},
        },
    )
    assert m_victory.state == ScreenState.VICTORY

    # 3. Stale active_screen == "Battle" with in_battle == False, Victory outcome, no skip, NoActiveMaze -> None
    m_none = resolve_ui_graph(
        stale_battle_ui,
        {
            "ok": True,
            "in_battle": False,
            "last_battle_outcome": "Victory",
            "maze": {"phase": "NoActiveMaze"},
        },
    )
    assert m_none.state is None


def test_sim_exercises_and_maze_handle_victory_defeat_zero_ocr(tmp_path: Path):
    result_ui = {
        "ok": True,
        "active_screen": "Battle",
        "buttons": [
            {
                "name": "Home Button",
                "path": "Safe Area/Center Anchor/Result Navigation/Home Button",
                "text": "Home",
                "x": 238,
                "y": 943,
                "interactable": True,
            },
            {
                "name": "Next Button",
                "path": "Safe Area/Center Anchor/Result Navigation/Next Button",
                "text": "Next",
                "x": 1682,
                "y": 943,
                "interactable": True,
            },
        ],
    }
    outcome_states = [
        {"ok": True, "in_battle": False, "last_battle_outcome": "Victory", "maze": {"phase": "Battle", "area": 25}},
        {"ok": True, "in_battle": False, "last_battle_outcome": "Defeat", "maze": {"phase": "Battle", "area": 25}},
    ]

    # SimulationRunner Victory + Defeat retry with 0 screenshots & 0 OCR
    win_sim = SpyWindowController()
    ocr_sim = SpyOcrEngine()
    inp_sim = BridgeSpyInput(ui_sequence=[result_ui, result_ui], state_sequence=outcome_states)
    logger_sim = AssistLogger(tmp_path / "sim_outcome")
    try:
        sim_runner = SimulationRunner(
            AppConfig(
                window=WindowConfig(screenshot_interval_sec=0.0, min_battle_interval_sec=0.0),
                simulation=SimulationConfig(max_defeat_retries=2),
            ),
            win_sim,  # type: ignore[arg-type]
            inp_sim,  # type: ignore[arg-type]
            ocr_sim,  # type: ignore[arg-type]
            logger_sim,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        assert sim_runner.step_once() == "Victory -> Next"
        assert sim_runner.step_once() == "Defeat -> retry"
        assert win_sim.capture_calls == 0
        assert ocr_sim.read_text_calls == 0
        assert ocr_sim.read_int_calls == 0
        assert [p for p, _, _ in inp_sim.button_clicks] == [
            "Safe Area/Center Anchor/Result Navigation/Next Button",
            "Safe Area/Center Anchor/Result Navigation/Next Button",
        ]
    finally:
        logger_sim.close()

    # ExercisesRunner Victory + Defeat retry with 0 screenshots & 0 OCR
    win_ex = SpyWindowController()
    ocr_ex = SpyOcrEngine()
    inp_ex = BridgeSpyInput(ui_sequence=[result_ui, result_ui], state_sequence=outcome_states)
    logger_ex = AssistLogger(tmp_path / "ex_outcome")
    try:
        ex_runner = ExercisesRunner(
            AppConfig(
                window=WindowConfig(screenshot_interval_sec=0.0, min_battle_interval_sec=0.0),
                exercises=ExercisesConfig(max_defeat_retries=2),
            ),
            win_ex,  # type: ignore[arg-type]
            inp_ex,  # type: ignore[arg-type]
            ocr_ex,  # type: ignore[arg-type]
            logger_ex,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        assert ex_runner.step_once() == "Victory -> Next"
        assert ex_runner.step_once() == "Defeat -> retry"
        assert win_ex.capture_calls == 0
        assert ocr_ex.read_text_calls == 0
        assert ocr_ex.read_int_calls == 0
        assert [p for p, _, _ in inp_ex.button_clicks] == [
            "Safe Area/Center Anchor/Result Navigation/Next Button",
            "Safe Area/Center Anchor/Result Navigation/Next Button",
        ]
    finally:
        logger_ex.close()

    # MazeRunner Victory + Defeat retry with 0 screenshots & 0 OCR
    win_mz = SpyWindowController()
    ocr_mz = SpyOcrEngine()
    inp_mz = BridgeSpyInput(ui_sequence=[result_ui, result_ui], state_sequence=outcome_states)
    logger_mz = AssistLogger(tmp_path / "mz_outcome")
    try:
        mz_runner = MazeRunner(
            AppConfig(
                window=WindowConfig(screenshot_interval_sec=0.0, min_battle_interval_sec=0.0),
                combat=CombatConfig(on_defeat="retry"),
            ),
            win_mz,  # type: ignore[arg-type]
            inp_mz,  # type: ignore[arg-type]
            ocr_mz,  # type: ignore[arg-type]
            logger_mz,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        assert mz_runner.step_once() == "Victory -> Next"
        assert mz_runner.step_once() == "Defeat -> retry"
        assert win_mz.capture_calls == 0
        assert ocr_mz.read_text_calls == 0
        assert ocr_mz.read_int_calls == 0
        assert [p for p, _, _ in inp_mz.button_clicks] == [
            "Safe Area/Center Anchor/Result Navigation/Next Button",
            "Safe Area/Center Anchor/Result Navigation/Next Button",
        ]
    finally:
        logger_mz.close()


def test_maze_runner_handles_event_decision_zero_ocr_with_escape_priority(tmp_path: Path):
    event_ui = {
        "ok": True,
        "active_screen": "Maze",
        "buttons": [],
    }
    event_options = [
        {"option_id": 1, "text": "Fight the Beta"},
        {"option_id": 2, "text": "Take Ore"},
        {"option_id": 3, "text": "Escape quietly"},
    ]
    state_normal = {
        "ok": True,
        "in_battle": False,
        "maze": {
            "phase": "EncounterDecision",
            "area": 25,
            "ore": 100,
            "min_hp_pct": 85,
            "event_decision": {
                "title": "Abandoned Depot",
                "body": "Choose wisely",
                "options": event_options,
            },
        },
    }
    state_low_hp = {
        "ok": True,
        "in_battle": False,
        "maze": {
            "phase": "EncounterDecision",
            "area": 25,
            "ore": 100,
            "min_hp_pct": 25,
            "event_decision": {
                "title": "Abandoned Depot",
                "body": "Choose wisely",
                "options": event_options,
            },
        },
    }

    win_ctrl = SpyWindowController()
    ocr_spy = SpyOcrEngine()
    inp = BridgeSpyInput(
        ui_sequence=[event_ui, event_ui],
        state_sequence=[state_normal, state_low_hp],
    )
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        event=EventConfig(
            priority=["Take Ore", "Escape", "Fight"],
            escape_hp_threshold=40,
        ),
    )
    logger = AssistLogger(tmp_path / "maze_event_zero_ocr")
    try:
        runner = MazeRunner(
            cfg,
            win_ctrl,  # type: ignore[arg-type]
            inp,  # type: ignore[arg-type]
            ocr_spy,  # type: ignore[arg-type]
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        res_normal = runner.step_once()
        assert res_normal == "Event -> Take Ore (MemoryDB)"
        res_low_hp = runner.step_once()
        assert res_low_hp == "Event -> Escape quietly (MemoryDB)"

        assert win_ctrl.capture_calls == 0
        assert ocr_spy.read_text_calls == 0
        assert ocr_spy.read_int_calls == 0
        assert inp.button_clicks == [("", None, None), ("", None, None)]
        assert inp.button_click_texts == ["Take Ore", "Escape quietly"]
    finally:
        logger.close()


def test_tuneup_spender_reads_live_tuneup_store_zero_ocr_and_falls_back(
    tmp_path: Path, ocr_engine: OcrEngine
):
    live_store_state = {
        "ok": True,
        "maze": {
            "ore": 999,
            "tuneup_store": {
                "active": True,
                "ore": 142,
                "category": "TypeEquipment",
                "magnification": "Times10",
            },
        },
    }
    inp = BridgeSpyInput(ui_sequence=[], state_sequence=[live_store_state])
    ocr_spy = SpyOcrEngine(ocr_engine)
    logger = AssistLogger(tmp_path / "tuneup_store_zero_ocr")
    try:
        spender = TuneUpSpender(
            TuneUpConfig(),
            ocr_spy,  # type: ignore[arg-type]
            inp,  # type: ignore[arg-type]
            logger,
            settle_sec=0.0,
        )
        assert spender.read_ore(None) == 142
        assert spender._ore_source == "MemoryDB"
        assert spender.read_multiplier(None) == "x10"
        assert _detect_active_tab(None, live_state=live_store_state) == "Type Gear"
        assert _detect_active_tab(
            None,
            live_state={"maze": {"tuneup_store": {"active": True, "category": "Artifact"}}},
        ) == "Artifacts"
        assert _detect_active_tab(
            None,
            live_state={"maze": {"tuneup_store": {"active": True, "category": "Mining"}}},
        ) == "Mining"
        assert _detect_active_tab(
            None,
            live_state={"maze": {"tuneup_store": {"active": True, "category": "Daily"}}},
        ) == "Daily"
        assert spender.read_multiplier(
            None,
            live_state={"maze": {"tuneup_store": {"active": True, "magnification": "Single"}}},
        ) == "x1"
        assert spender.read_multiplier(
            None,
            live_state={"maze": {"tuneup_store": {"active": True, "magnification": "Max"}}},
        ) == "Max"
        assert ocr_spy.read_text_calls == 0
        assert ocr_spy.read_int_calls == 0

        # Fallback to OCR when tuneup_store is absent
        img = Image.new("RGB", CANONICAL_SIZE, (185, 200, 220))
        draw = ImageDraw.Draw(img)
        font_lg = ImageFont.load_default(size=30)
        font_sm = ImageFont.load_default(size=20)
        draw.rectangle((1650, 45, 1860, 108), fill=(240, 245, 250))
        draw.text((1740, 58), "321", fill=(30, 35, 45), font=font_lg)
        draw.rectangle((1650, 152, 1785, 194), fill=(115, 130, 145))
        draw.text((1695, 160), "x10", fill=(255, 255, 255), font=font_sm)
        bgr = np.array(img)[:, :, ::-1].copy()

        inp.state_sequence = [{"ok": True, "maze": {"ore": 999, "tuneup_store": None}}]
        assert spender.read_ore(bgr) == 321
        assert spender._ore_source == "OCR"
        assert spender.read_multiplier(bgr) == "x10"
        assert ocr_spy.read_int_calls >= 1
        assert ocr_spy.read_text_calls >= 1
    finally:
        logger.close()


def test_lobby_fixed_start_area_uses_lobby_area_not_stale_last_replayed_and_falls_back_to_ocr(
    tmp_path: Path, ocr_engine: OcrEngine
):
    lobby_ui = {
        "ok": True,
        "active_screen": "Lobby",
        "buttons": [
            {
                "name": "Button Variant LeftArrow",
                "path": "AreaContainer/Area/LeftArrowContainer/Button Variant LeftArrow",
                "text": "",
                "x": 988,
                "y": 357,
                "interactable": True,
            },
            {
                "name": "Button Variant RightArrow",
                "path": "AreaContainer/Area/RightArrowContainer/Button Variant RightArrow",
                "text": "",
                "x": 1827,
                "y": 357,
                "interactable": True,
            },
            {
                "name": "PreparationButton",
                "path": "Panel/Buttons/PreparationButton",
                "text": "Prepare",
                "x": 1669,
                "y": 835,
                "interactable": True,
            },
        ],
    }

    # 1) Bridge reports stale area=100 (LastReplayedLevelNumber) while live lobby_area=101 -> clicks '<'
    win_zero = SpyWindowController()
    ocr_zero = SpyOcrEngine()
    inp_zero = BridgeSpyInput(
        ui_sequence=[lobby_ui],
        state_sequence=[
            {
                "ok": True,
                "in_battle": False,
                "maze": {"phase": "NoActiveMaze", "area": 100, "lobby_area": 101, "ore": 0},
            }
        ],
    )
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        start_area=StartAreaConfig(mode="fixed", target_area=100),
    )
    logger1 = AssistLogger(tmp_path / "lobby_area_101")
    try:
        runner1 = MazeRunner(
            cfg,
            win_zero,  # type: ignore[arg-type]
            inp_zero,  # type: ignore[arg-type]
            ocr_zero,  # type: ignore[arg-type]
            logger1,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        res1 = runner1.step_once()
        assert res1 == "Start Area 101 -> 100 (<)"
        assert win_zero.capture_calls == 0
        assert ocr_zero.read_text_calls == 0
        assert ocr_zero.read_int_calls == 0
        assert [p for p, _, _ in inp_zero.button_clicks] == [
            "AreaContainer/Area/LeftArrowContainer/Button Variant LeftArrow"
        ]
    finally:
        logger1.close()

    # 2) lobby_area is None while stale area=100 is present -> must lazily capture + OCR Lobby Area 101
    img_101 = Image.new("RGB", CANONICAL_SIZE, (22, 46, 98))
    draw = ImageDraw.Draw(img_101)
    font_lg = ImageFont.load_default(size=44)
    font_xl = ImageFont.load_default(size=72)
    draw.rectangle((130, 18, 445, 84), fill=(245, 248, 252))
    draw.text((160, 28), "Maze Dive", fill=(30, 40, 60), font=font_lg)
    draw.rectangle((1300, 265, 1735, 425), fill=(240, 244, 250))
    draw.text((1440, 305), "101", fill=(25, 35, 55), font=font_xl)
    draw.rectangle((1540, 810, 1840, 960), fill=(245, 70, 145))
    draw.text((1640, 865), "Prepare", fill=(255, 255, 255), font=font_lg)

    win_ocr = SpyWindowController([img_101])
    ocr_spy = SpyOcrEngine(ocr_engine)
    inp_ocr = BridgeSpyInput(
        ui_sequence=[lobby_ui],
        state_sequence=[
            {
                "ok": True,
                "in_battle": False,
                "maze": {"phase": "NoActiveMaze", "area": 100, "lobby_area": None, "ore": 0},
            }
        ],
    )
    logger2 = AssistLogger(tmp_path / "lobby_area_none_ocr")
    try:
        runner2 = MazeRunner(
            cfg,
            win_ocr,  # type: ignore[arg-type]
            inp_ocr,  # type: ignore[arg-type]
            ocr_spy,  # type: ignore[arg-type]
            logger2,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        res2 = runner2.step_once()
        assert res2 == "Start Area 101 -> 100 (<)"
        assert win_ocr.capture_calls == 1
        assert [p for p, _, _ in inp_ocr.button_clicks] == [
            "AreaContainer/Area/LeftArrowContainer/Button Variant LeftArrow"
        ]
    finally:
        logger2.close()


def test_ui_graph_maps_maze_top_window_normal_and_quest_top_maze(tmp_path: Path):
    quest_ui = {
        "ok": True,
        "active_screen": "QuestTop",
        "buttons": [
            {
                "name": "Maze",
                "path": "GameUi/QuestTop/Container/Maze/Maze",
                "text": "",
                "x": 1590,
                "y": 325,
                "interactable": True,
            }
        ],
    }
    m_quest = resolve_ui_graph(quest_ui)
    assert m_quest.state == ScreenState.OUTSIDE_MAZE
    assert m_quest.buttons["maze_dive"] == (1590, 325)
    assert m_quest.button_paths["maze_dive"] == "GameUi/QuestTop/Container/Maze/Maze"

    maze_mode_ui = {
        "ok": True,
        "active_screen": "QuestTop",
        "buttons": [
            {
                "name": "NormalButton",
                "path": "SafeArea/GameUi/MazeTopWindow/ModalFrame/Container/Normal",
                "text": "Normal",
                "x": 720,
                "y": 500,
                "interactable": True,
            },
            {
                "name": "DialogCloseButton",
                "path": "SafeArea/GameUi/MazeTopWindow/ModalFrame/UpperRight/DialogCloseButton",
                "text": "",
                "x": 1400,
                "y": 100,
                "interactable": True,
            },
        ],
    }
    m_mode = resolve_ui_graph(maze_mode_ui)
    assert m_mode.state == ScreenState.OUTSIDE_MAZE
    assert m_mode.buttons["maze_mode_normal"] == (720, 500)
    assert (
        m_mode.button_paths["maze_mode_normal"]
        == "SafeArea/GameUi/MazeTopWindow/ModalFrame/Container/Normal"
    )

    win_ctrl = SpyWindowController()
    ocr_spy = SpyOcrEngine()
    inp = BridgeSpyInput(
        ui_sequence=[maze_mode_ui],
        state_sequence=[{"ok": True, "in_battle": False}],
    )
    logger = AssistLogger(tmp_path / "maze_mode_zero_ocr")
    try:
        runner = MazeRunner(
            AppConfig(window=WindowConfig(screenshot_interval_sec=0.0)),
            win_ctrl,  # type: ignore[arg-type]
            inp,  # type: ignore[arg-type]
            ocr_spy,  # type: ignore[arg-type]
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        res = runner.step_once()
        assert res == "Nav -> Maze Mode NORMAL"
        assert win_ctrl.capture_calls == 0
        assert ocr_spy.read_text_calls == 0
        assert ocr_spy.read_int_calls == 0
        assert [p for p, _, _ in inp.button_clicks] == [
            "SafeArea/GameUi/MazeTopWindow/ModalFrame/Container/Normal"
        ]
    finally:
        logger.close()


def test_maze_runner_event_escape_synonyms_on_low_hp(tmp_path: Path):
    event_ui = {
        "ok": True,
        "active_screen": "Maze",
        "buttons": [],
    }
    state_low_hp = {
        "ok": True,
        "in_battle": False,
        "maze": {
            "phase": "EncounterDecision",
            "area": 100,
            "ore": 50,
            "min_hp_pct": 22,
            "event_decision": {
                "title": "Ambush",
                "body": "Enemies ahead",
                "options": [
                    {"option_id": 1, "text": "Fight"},
                    {"option_id": 2, "text": "Run away"},
                ],
            },
        },
    }
    win_ctrl = SpyWindowController()
    ocr_spy = SpyOcrEngine()
    inp = BridgeSpyInput(ui_sequence=[event_ui], state_sequence=[state_low_hp])
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        event=EventConfig(priority=["Fight", "Take Ore", "Escape"], escape_hp_threshold=35),
    )
    logger = AssistLogger(tmp_path / "event_escape_synonym")
    try:
        runner = MazeRunner(
            cfg,
            win_ctrl,  # type: ignore[arg-type]
            inp,  # type: ignore[arg-type]
            ocr_spy,  # type: ignore[arg-type]
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        res = runner.step_once()
        assert res == "Event -> Run away (MemoryDB)"
        assert win_ctrl.capture_calls == 0
        assert ocr_spy.read_text_calls == 0
        assert inp.button_click_texts == ["Run away"]
    finally:
        logger.close()


def test_ui_graph_maps_quest_top_simulate_empty_text():
    quest_ui = {
        "ok": True,
        "active_screen": "QuestTop",
        "buttons": [
            {
                "name": "Simulate",
                "path": "GameUi/QuestTop/Container/Simulate/Simulate",
                "text": "",
                "x": 1245,
                "y": 590,
                "interactable": True,
            }
        ],
    }
    match = resolve_ui_graph(quest_ui)
    assert match.state == ScreenState.OUTSIDE_MAZE
    assert match.buttons["simulate_battle"] == (1245, 590)
    assert match.button_paths["simulate_battle"] == "GameUi/QuestTop/Container/Simulate/Simulate"


def test_maze_runner_shop_zero_ocr_leave_and_ocr_fallback_click_button(
    tmp_path: Path, ocr_engine: OcrEngine
):
    from muvluv_assist.config import ShopConfig

    shop_ui = {
        "ok": True,
        "active_screen": "Maze",
        "screen_width": 1920,
        "screen_height": 1080,
        "buttons": [
            {
                "name": "LeaveButton",
                "path": "SafeArea/MazeShop/Footer/LeaveButton",
                "text": "Leave",
                "x": 1760,
                "y": 990,
                "interactable": True,
            }
        ],
    }
    unaffordable_shop_state = {
        "ok": True,
        "in_battle": False,
        "maze": {
            "phase": "Shop",
            "area": 25,
            "ore": 120,
            "shop_options": [
                {
                    "option_id": 1,
                    "name": "Vital Core",
                    "description": "Max HP +10%",
                    "price": 80,
                    "price_discounted": None,
                    "is_purchased": False,
                },
                {
                    "option_id": 2,
                    "name": "Random Relic",
                    "description": "ATK +5%",
                    "price": 100,
                    "price_discounted": 50,
                    "is_purchased": False,
                },
            ],
        },
    }

    # 1) Zero-OCR Leave when all options are unaffordable while keeping min_ore_keep=100
    win_zero = SpyWindowController(client_size=(1920, 1080))
    ocr_zero = SpyOcrEngine()
    inp_zero = BridgeSpyInput(ui_sequence=[shop_ui], state_sequence=[unaffordable_shop_state])
    logger1 = AssistLogger(tmp_path / "shop_zero_ocr_leave")
    try:
        runner1 = MazeRunner(
            AppConfig(
                window=WindowConfig(screenshot_interval_sec=0.0),
                shop=ShopConfig(enabled=True, min_ore_keep=100, priority_relics=["Vital Core"], buy_discounted=True),
            ),
            win_zero,  # type: ignore[arg-type]
            inp_zero,  # type: ignore[arg-type]
            ocr_zero,  # type: ignore[arg-type]
            logger1,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        res1 = runner1.step_once()
        assert "Leave" in res1
        assert win_zero.capture_calls == 0
        assert ocr_zero.read_text_calls == 0
        assert ocr_zero.read_int_calls == 0
        assert [p for p, _, _ in inp_zero.button_clicks] == ["SafeArea/MazeShop/Footer/LeaveButton"]
        assert inp_zero.client_clicks == []
    finally:
        logger1.close()

    # 2) OCR-fallback Leave (e.g. affordable candidate in MemoryDB, but OCR frame shows nothing pink) uses click_button("leave")
    affordable_shop_state = {
        "ok": True,
        "in_battle": False,
        "maze": {
            "phase": "Shop",
            "area": 25,
            "ore": 250,
            "shop_options": [
                {
                    "option_id": 1,
                    "name": "Vital Core",
                    "description": "Max HP +10%",
                    "price": 80,
                    "price_discounted": None,
                    "is_purchased": False,
                }
            ],
        },
    }
    blank_shop = Image.new("RGB", (1920, 1080), (30, 40, 60))
    win_fb = SpyWindowController([blank_shop], client_size=(1920, 1080))
    ocr_fb = SpyOcrEngine(ocr_engine)
    inp_fb = BridgeSpyInput(ui_sequence=[shop_ui], state_sequence=[affordable_shop_state])
    logger2 = AssistLogger(tmp_path / "shop_ocr_leave_click_btn")
    try:
        runner2 = MazeRunner(
            AppConfig(
                window=WindowConfig(screenshot_interval_sec=0.0),
                shop=ShopConfig(enabled=True, min_ore_keep=100, priority_relics=["Vital Core"]),
            ),
            win_fb,  # type: ignore[arg-type]
            inp_fb,  # type: ignore[arg-type]
            ocr_fb,  # type: ignore[arg-type]
            logger2,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        res2 = runner2.step_once()
        assert "Leave" in res2
        assert [p for p, _, _ in inp_fb.button_clicks] == ["SafeArea/MazeShop/Footer/LeaveButton"]
        assert inp_fb.client_clicks == []
    finally:
        logger2.close()


def test_maze_runner_single_route_option_zero_ocr_fast_path(tmp_path: Path):
    route_ui = {
        "ok": True,
        "active_screen": "Maze",
        "buttons": [
            {
                "name": "SelectRouteButton",
                "path": "SafeArea/RouteSelection/Footer/SelectRouteButton",
                "text": "Select Route",
                "x": 1697,
                "y": 924,
                "interactable": True,
            }
        ],
    }
    single_route_state = {
        "ok": True,
        "in_battle": False,
        "maze": {
            "phase": "RouteSelection",
            "area": 25,
            "ore": 80,
            "min_hp_pct": 95,
            "route_options": [
                {"option_id": 1, "type": "BossBattle", "description": "Area Boss", "ore_amount": None}
            ],
        },
    }
    win_ctrl = SpyWindowController()
    ocr_spy = SpyOcrEngine()
    inp = BridgeSpyInput(ui_sequence=[route_ui], state_sequence=[single_route_state])
    logger = AssistLogger(tmp_path / "single_route_zero_ocr")
    try:
        runner = MazeRunner(
            AppConfig(window=WindowConfig(screenshot_interval_sec=0.0, min_battle_interval_sec=0.0)),
            win_ctrl,  # type: ignore[arg-type]
            inp,  # type: ignore[arg-type]
            ocr_spy,  # type: ignore[arg-type]
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        res = runner.step_once()
        assert res == "Route confirm BossBattle"
        assert win_ctrl.capture_calls == 0
        assert ocr_spy.read_text_calls == 0
        assert ocr_spy.read_int_calls == 0
        assert [p for p, _, _ in inp.button_clicks] == [
            "SafeArea/RouteSelection/Footer/SelectRouteButton"
        ]
    finally:
        logger.close()


def test_ui_graph_maps_sortie_scale_button_explore_vs_deploy():
    explore_ui = {
        "ok": True,
        "active_screen": "PartySetup",
        "buttons": [
            {
                "name": "Sortie Scale Button",
                "path": "Footer/Buttons/Sortie Button Container/Sortie Scale Button",
                "text": "Explore",
                "x": 1743,
                "y": 1020,
                "interactable": True,
            }
        ],
    }
    m_explore = resolve_ui_graph(explore_ui)
    assert m_explore.state == ScreenState.QUEST_PREP
    assert "explore" in m_explore.buttons
    assert "sim_deploy" not in m_explore.buttons
    assert (
        m_explore.button_paths["explore"]
        == "Footer/Buttons/Sortie Button Container/Sortie Scale Button"
    )

    deploy_ui = {
        "ok": True,
        "active_screen": "PartySetup",
        "buttons": [
            {
                "name": "Sortie Scale Button",
                "path": "Footer/Buttons/Sortie Button Container/Sortie Scale Button",
                "text": "Deploy",
                "x": 1743,
                "y": 1020,
                "interactable": True,
            }
        ],
    }
    m_deploy = resolve_ui_graph(deploy_ui)
    assert m_deploy.state == ScreenState.QUEST_PREP
    assert "sim_deploy" in m_deploy.buttons
    assert "explore" not in m_deploy.buttons


def test_direct_bridge_runners_prefer_ui_payload_screen_size(tmp_path: Path):
    quest_ui = {
        "ok": True,
        "active_screen": "QuestTop",
        "screen_width": 1920,
        "screen_height": 1080,
        "buttons": [
            {
                "name": "MazeDive",
                "path": "GameUi/QuestTop/Container/MazeDive/MazeDive",
                "text": "Maze Dive",
                "x": 1590,
                "y": 325,
                "interactable": True,
            },
            {
                "name": "Simulate",
                "path": "GameUi/QuestTop/Container/Simulate/Simulate",
                "text": "Simulate Battle",
                "x": 1245,
                "y": 590,
                "interactable": True,
            },
            {
                "name": "TacticExercises",
                "path": "GameUi/QuestTop/Container/TacticExercises/TacticExercises",
                "text": "Exercises",
                "x": 1480,
                "y": 605,
                "interactable": True,
            },
            {
                "name": "Mining",
                "path": "GameUi/QuestTop/Container/Mining/Mining",
                "text": "Extracurricular",
                "x": 960,
                "y": 400,
                "interactable": True,
            },
        ],
    }
    mismatched_win = SpyWindowController(client_size=(960, 540))
    ocr_spy = SpyOcrEngine()

    for label, runner_cls, cfg_obj in (
        (
            "maze",
            MazeRunner,
            AppConfig(window=WindowConfig(screenshot_interval_sec=0.0)),
        ),
        (
            "sim",
            SimulationRunner,
            AppConfig(window=WindowConfig(screenshot_interval_sec=0.0)),
        ),
        (
            "ex",
            ExercisesRunner,
            AppConfig(window=WindowConfig(screenshot_interval_sec=0.0)),
        ),
        (
            "act",
            ExtracurricularRunner,
            AppConfig(
                window=WindowConfig(screenshot_interval_sec=0.0),
                extracurricular=ExtracurricularConfig(
                    enabled=True, collect_all=True, do_all=False, idle_mining_collect=False
                ),
            ),
        ),
    ):
        inp = BridgeSpyInput(
            ui_sequence=[quest_ui],
            state_sequence=[{"ok": True, "in_battle": False}],
        )
        logger = AssistLogger(tmp_path / f"ui_size_{label}")
        try:
            runner = runner_cls(
                cfg_obj,
                mismatched_win,  # type: ignore[arg-type]
                inp,  # type: ignore[arg-type]
                ocr_spy,  # type: ignore[arg-type]
                logger,
                hotkey_checker=lambda _vk: False,
                sleep_fn=lambda _s: None,
            )
            runner.step_once()
            assert len(inp.button_clicks) == 1
            assert inp.button_clicks[0][2] == (1920, 1080)
        finally:
            logger.close()
    assert mismatched_win.capture_calls == 0


def test_maze_runner_event_outcome_next_and_non_maze_backout_use_click_button(
    tmp_path: Path,
):
    outcome_ui = {
        "ok": True,
        "active_screen": "Maze",
        "screen_width": 1920,
        "screen_height": 1080,
        "buttons": [
            {
                "name": "Next Button",
                "path": "SafeArea/MazeEvent/Footer/Next Button",
                "text": "Next",
                "x": 1720,
                "y": 997,
                "interactable": True,
            }
        ],
    }
    outcome_state = {
        "ok": True,
        "in_battle": False,
        "maze": {
            "phase": "EncounterOutcome",
            "area": 25,
            "ore": 110,
            "event_decision": None,
        },
    }
    win_ctrl = SpyWindowController(client_size=(1920, 1080))
    ocr_spy = SpyOcrEngine()
    inp = BridgeSpyInput(ui_sequence=[outcome_ui], state_sequence=[outcome_state])
    logger1 = AssistLogger(tmp_path / "event_outcome_next")
    try:
        runner = MazeRunner(
            AppConfig(window=WindowConfig(screenshot_interval_sec=0.0)),
            win_ctrl,  # type: ignore[arg-type]
            inp,  # type: ignore[arg-type]
            ocr_spy,  # type: ignore[arg-type]
            logger1,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        res = runner.step_once()
        assert res == "Event outcome -> Next"
        assert win_ctrl.capture_calls == 0
        assert ocr_spy.read_text_calls == 0
        assert inp.client_clicks == []
        assert [p for p, _, _ in inp.button_clicks] == [
            "SafeArea/MazeEvent/Footer/Next Button"
        ]
    finally:
        logger1.close()

    # _back_out_non_maze_screen uses click_button for volunteer_close / back
    vol_ui = {
        "ok": True,
        "active_screen": "Volunteer",
        "screen_width": 1920,
        "screen_height": 1080,
        "buttons": [
            {
                "name": "Cancel Button Variant",
                "path": "SafeArea/GameUi/VolunteerWindow/Frame/Buttons/Cancel Button Variant",
                "text": "Close",
                "x": 626,
                "y": 975,
                "interactable": True,
            }
        ],
    }
    win_back = SpyWindowController(client_size=(1920, 1080))
    ocr_back = SpyOcrEngine()
    inp_back = BridgeSpyInput(
        ui_sequence=[vol_ui],
        state_sequence=[{"ok": True, "in_battle": False}],
    )
    logger2 = AssistLogger(tmp_path / "non_maze_backout")
    try:
        runner_back = MazeRunner(
            AppConfig(window=WindowConfig(screenshot_interval_sec=0.0)),
            win_back,  # type: ignore[arg-type]
            inp_back,  # type: ignore[arg-type]
            ocr_back,  # type: ignore[arg-type]
            logger2,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        res_back = runner_back.step_once()
        assert res_back == "Back out -> EXTRACURRICULAR"
        assert win_back.capture_calls == 0
        assert ocr_back.read_text_calls == 0
        assert inp_back.client_clicks == []
        assert [p for p, _, _ in inp_back.button_clicks] == [
            "SafeArea/GameUi/VolunteerWindow/Frame/Buttons/Cancel Button Variant"
        ]
    finally:
        logger2.close()


def test_result_nav_takes_precedence_over_exercises_and_skip():
    from muvluv_assist.maze.ui_graph import normalize_nav_key

    assert normalize_nav_key("GameUi/QuestTop") == "QuestTop"
    assert normalize_nav_key("  GameUi/Start ") == "Title"
    assert normalize_nav_key("Battle") == "Combat"
    assert normalize_nav_key(None) is None

    # 1. Exercises FINISH payload with background SchoolTacticalExercise Ready (canvas_order=10)
    #    AND Result Navigation Next + Home (canvas_order=20) + last_battle_type="ScoreAttack"
    finish_ui = {
        "ok": True,
        "active_screen": "Battle",
        "has_result_nav": True,
        "nav": {
            "in_transition": False,
            "active_node": "GameUi/SchoolTacticalExercise",
            "active_window": None,
            "ui_stack": [
                {"type": "Scene", "key": "Home"},
                {"type": "Component", "key": "GameUi/SchoolTacticalExercise"},
            ],
            "window_stack": [],
        },
        "buttons": [
            {
                "name": "Scale Button Variant Preparation",
                "path": "Footer/Scale Button Variant Preparation",
                "text": "Ready",
                "x": 1693,
                "y": 831,
                "canvas_order": 10,
                "interactable": True,
            },
            {
                "name": "Next Button",
                "path": "Safe Area/Center Anchor/Result Navigation/Next Button",
                "text": "Next",
                "x": 1720,
                "y": 935,
                "canvas_order": 20,
                "interactable": True,
            },
            {
                "name": "Home Button",
                "path": "Safe Area/Center Anchor/Result Navigation/Home Button",
                "text": "Home",
                "x": 238,
                "y": 943,
                "canvas_order": 20,
                "interactable": True,
            },
        ],
    }
    finish_match = resolve_ui_graph(
        finish_ui,
        {"ok": True, "in_battle": False, "last_battle_type": "ScoreAttack"},
    )
    assert finish_match.state == ScreenState.VICTORY
    assert finish_match.node_id == "ResultFinish"
    assert finish_match.battle_type == "ScoreAttack"
    assert finish_match.buttons["next"] == (1720, 935)
    assert finish_match.buttons["result_home"] == (238, 943)

    # 2. Simulation DEFEAT payload with background Navigation HUD/Skip Button (canvas_order=0)
    #    AND Result Navigation/Replay Button + Home Button (canvas_order=20)
    defeat_ui = {
        "ok": True,
        "active_screen": "Battle",
        "has_result_nav": True,
        "buttons": [
            {
                "name": "Skip Button",
                "path": "Safe Area/Right Top Anchor/Navigation Hud/Skip Button",
                "text": "SKIP",
                "x": 1807,
                "y": 94,
                "canvas_order": 0,
                "interactable": True,
            },
            {
                "name": "Replay Button",
                "path": "Safe Area/Center Anchor/Result Navigation/Replay Button",
                "text": "Retry",
                "x": 1720,
                "y": 935,
                "canvas_order": 20,
                "interactable": True,
            },
            {
                "name": "Home Button",
                "path": "Safe Area/Center Anchor/Result Navigation/Home Button",
                "text": "Home",
                "x": 238,
                "y": 943,
                "canvas_order": 20,
                "interactable": True,
            },
        ],
    }
    for outcome in ("Defeat", None):
        defeat_match = resolve_ui_graph(
            defeat_ui,
            {"ok": True, "in_battle": False, "last_battle_outcome": outcome},
        )
        assert defeat_match.state == ScreenState.DEFEAT
        assert defeat_match.node_id == "ResultDefeat"
        assert defeat_match.buttons["result_retry"] == (1720, 935)
        assert defeat_match.buttons["result_home"] == (238, 943)

    # 3. nav.in_transition = True -> TRANSITION
    transition_ui = {
        "ok": True,
        "active_screen": "Home",
        "nav": {
            "in_transition": True,
            "active_node": "GameUi/QuestTop",
            "active_window": None,
            "ui_stack": [{"type": "Scene", "key": "Home"}, {"type": "Component", "key": "GameUi/QuestTop"}],
            "window_stack": [],
        },
        "buttons": [],
    }
    trans_match = resolve_ui_graph(transition_ui)
    assert trans_match.state == ScreenState.TRANSITION
    assert trans_match.in_transition is True

    # 4. nav.active_window = "GameUi/SystemSettingWindow" on top of GameUi/QuestTop
    settings_ui = {
        "ok": True,
        "active_screen": "Home",
        "nav": {
            "in_transition": False,
            "active_node": "GameUi/SystemSettingWindow",
            "active_window": "GameUi/SystemSettingWindow",
            "ui_stack": [{"type": "Scene", "key": "Home"}, {"type": "Component", "key": "GameUi/QuestTop"}],
            "window_stack": [{"type": "Window", "key": "GameUi/SystemSettingWindow"}],
        },
        "buttons": [
            {
                "name": "Mining",
                "path": "GameUi/QuestTop/Container/Mining/Mining",
                "text": "Extracurricular",
                "x": 1580,
                "y": 784,
                "canvas_order": 0,
                "interactable": True,
            },
            {
                "name": "DialogCloseButton",
                "path": "SafeArea/GameUi/SystemSettingWindow/Frame/UpperRight/DialogCloseButton",
                "text": "",
                "x": 1805,
                "y": 65,
                "canvas_order": 20,
                "interactable": True,
            },
        ],
    }
    settings_match = resolve_ui_graph(settings_ui)
    assert settings_match.state == ScreenState.OUTSIDE_MAZE
    assert settings_match.node_id == "SystemSettingWindow"
    assert settings_match.window_stack == ("SystemSettingWindow",)
    assert settings_match.nav_stack == ("Home", "QuestTop")

    # 5. nav.active_node = "GameUi/Mission" with "Collect All" button -> OUTSIDE_MAZE (NOT EXTRACURRICULAR)
    mission_ui = {
        "ok": True,
        "active_screen": "Home",
        "nav": {
            "in_transition": False,
            "active_node": "GameUi/Mission",
            "active_window": None,
            "ui_stack": [{"type": "Scene", "key": "Home"}, {"type": "Component", "key": "GameUi/Mission"}],
            "window_stack": [],
        },
        "buttons": [
            {
                "name": "CollectAllButton",
                "path": "GameUi/Mission/Footer/CollectAllButton",
                "text": "Collect All",
                "x": 1600,
                "y": 900,
                "canvas_order": 10,
                "interactable": True,
            },
        ],
    }
    mission_match = resolve_ui_graph(mission_ui)
    assert mission_match.state == ScreenState.OUTSIDE_MAZE
    assert mission_match.node_id == "Mission"


def test_ui_graph_live_wings_encounter_outcome_and_maze_phase_scoping():
    # Exact replay of live Wings EncounterOutcome payload:
    # nav.active_node="GameUi/Maze", maze.phase="EncounterOutcome",
    # OutcomeContainer/.../Button Variant Next,
    # Selections/SelectionContainer2/Container/Selection2 "Leave",
    # DecisionLayout/Selections/SelectionContainer1/Selection1 "Risk it",
    # plus a stale lower-order Next button and hidden sibling RestButton.
    wings_outcome_ui = {
        "ok": True,
        "active_screen": "Maze",
        "nav": {
            "in_transition": False,
            "active_node": "GameUi/Maze",
            "active_window": None,
            "ui_stack": [
                {"type": "Scene", "key": "Home"},
                {"type": "Component", "key": "GameUi/Maze"},
            ],
            "window_stack": [],
        },
        "buttons": [
            {
                "name": "Next Button",
                "path": "SafeArea/GameUi/Maze/SomeOtherPanel/Next Button",
                "text": "Next",
                "x": 100,
                "y": 100,
                "canvas_order": 20,
                "interactable": True,
            },
            {
                "name": "Selection1",
                "path": "SafeArea/GameUi/Maze/DecisionLayout/Selections/SelectionContainer1/Selection1",
                "text": "Risk it",
                "x": 1200,
                "y": 420,
                "canvas_order": 10,
                "interactable": True,
            },
            {
                "name": "Selection2",
                "path": "SafeArea/GameUi/Maze/DecisionLayout/Selections/SelectionContainer2/Container/Selection2",
                "text": "Leave",
                "x": 1200,
                "y": 560,
                "canvas_order": 10,
                "interactable": True,
            },
            {
                "name": "RestButton",
                "path": "SafeArea/GameUi/Maze/Event/Choices/RestButton",
                "text": "Rest",
                "x": 1350,
                "y": 420,
                "canvas_order": 5,
                "interactable": True,
            },
            {
                "name": "Button Variant Next",
                "path": "SafeArea/GameUi/Maze/OutcomeContainer/Footer/Button Variant Next",
                "text": "Next",
                "x": 1720,
                "y": 997,
                "canvas_order": 10,
                "interactable": True,
            },
        ],
    }
    wings_state = {
        "ok": True,
        "in_battle": False,
        "maze": {"phase": "EncounterOutcome", "area": 25, "ore": 110},
    }
    match = resolve_ui_graph(wings_outcome_ui, wings_state)
    assert match.state == ScreenState.EVENT
    assert match.node_id == "MazeEvent"
    assert "leave" not in match.buttons
    assert "next" in match.buttons
    assert match.buttons["next"] == (1720, 997)
    assert (
        match.button_paths["next"]
        == "SafeArea/GameUi/Maze/OutcomeContainer/Footer/Button Variant Next"
    )

    # Rest only triggers when phase == "EncounterDecision" and NOT has_outcome_container
    rest_decision_ui = {
        "ok": True,
        "nav": {
            "in_transition": False,
            "active_node": "GameUi/Maze",
            "active_window": None,
            "ui_stack": [{"type": "Component", "key": "GameUi/Maze"}],
            "window_stack": [],
        },
        "buttons": [
            {
                "name": "RestButton",
                "path": "SafeArea/GameUi/Maze/Event/Choices/RestButton",
                "text": "Rest",
                "x": 1350,
                "y": 420,
                "interactable": True,
            },
        ],
    }
    rest_match = resolve_ui_graph(
        rest_decision_ui,
        {"ok": True, "in_battle": False, "maze": {"phase": "EncounterDecision"}},
    )
    assert rest_match.state == ScreenState.REST
    assert rest_match.node_id == "MazeRest"

    # Tier 5 (nav missing): authoritative maze.phase wins over hidden sibling panels
    hidden_sibling_ui = {
        "ok": True,
        "buttons": [
            {
                "name": "TakeOreBtn",
                "path": "HiddenPanel/TakeOreBtn",
                "text": "Take Ore",
                "x": 500,
                "y": 500,
                "interactable": True,
            },
            {
                "name": "SelectRouteBtn",
                "path": "HiddenPanel/SelectRouteBtn",
                "text": "Select Route",
                "x": 600,
                "y": 600,
                "interactable": True,
            },
        ],
    }
    tier5_shop = resolve_ui_graph(
        hidden_sibling_ui,
        {"ok": True, "in_battle": False, "maze": {"phase": "Shop"}},
    )
    assert tier5_shop.state == ScreenState.SHOP
    assert tier5_shop.node_id == "MazeShop"

    # GameUi/Maze with active combat skip resolves COMBAT
    maze_combat_ui = {
        "ok": True,
        "nav": {
            "in_transition": False,
            "active_node": "GameUi/Maze",
            "active_window": None,
            "ui_stack": [{"type": "Component", "key": "GameUi/Maze"}],
            "window_stack": [],
        },
        "buttons": [
            {
                "name": "Skip Button",
                "path": "Safe Area/Right Top Anchor/Navigation Hud/Skip Button",
                "text": "SKIP",
                "x": 1807,
                "y": 94,
                "interactable": True,
            },
        ],
    }
    combat_match = resolve_ui_graph(
        maze_combat_ui,
        {"ok": True, "in_battle": True, "maze": {"phase": "Battle"}},
    )
    assert combat_match.state == ScreenState.COMBAT
    assert combat_match.node_id == "Combat"


def test_ui_graph_scopes_skip_volunteer_retry_and_close_buttons():
    # 1. Non-battle skip buttons must NOT map to combat "skip"
    episode_skip_ui = {
        "ok": True,
        "nav": {
            "in_transition": False,
            "active_node": "GameUi/Episode",
            "active_window": None,
            "ui_stack": [],
            "window_stack": [],
        },
        "buttons": [
            {
                "name": "SkipButton",
                "path": "SafeArea/GameUi/Episode/Controls/SkipButton",
                "text": "Skip",
                "x": 1800,
                "y": 60,
                "interactable": True,
            },
        ],
    }
    ep_match = resolve_ui_graph(episode_skip_ui)
    assert ep_match.state == ScreenState.OUTSIDE_MAZE
    assert "skip" not in ep_match.buttons

    gacha_skip_ui = {
        "ok": True,
        "buttons": [
            {
                "name": "Skip Button",
                "path": "SafeArea/GameUi/Gacha/Cutscene/Skip Button",
                "text": "Skip",
                "x": 1800,
                "y": 60,
                "interactable": True,
            },
        ],
    }
    assert "skip" not in resolve_ui_graph(gacha_skip_ui).buttons

    # Minimal unit-test fixture without hierarchy path still maps "skip"
    minimal_skip_ui = {
        "ok": True,
        "buttons": [{"name": "", "path": "", "text": "SKIP", "x": 1807, "y": 94, "interactable": True}],
    }
    assert resolve_ui_graph(minimal_skip_ui).buttons["skip"] == (1807, 94)

    # 2. PresentBox / Mission "Collect All" / "Do All" must NOT map to volunteer_*
    present_ui = {
        "ok": True,
        "nav": {
            "in_transition": False,
            "active_node": "GameUi/PresentBox",
            "active_window": None,
            "ui_stack": [],
            "window_stack": [],
        },
        "buttons": [
            {
                "name": "CollectAllBtn",
                "path": "SafeArea/GameUi/PresentBox/Footer/CollectAllBtn",
                "text": "Collect All",
                "x": 1500,
                "y": 900,
                "interactable": True,
            },
            {
                "name": "DoAllBtn",
                "path": "SafeArea/GameUi/Mission/Footer/DoAllBtn",
                "text": "Do All",
                "x": 1300,
                "y": 900,
                "interactable": True,
            },
        ],
    }
    pres_match = resolve_ui_graph(present_ui)
    assert "volunteer_collect_all" not in pres_match.buttons
    assert "volunteer_do_all" not in pres_match.buttons

    # Minimal fixture without mission/present path still maps volunteer_*
    minimal_vol_ui = {
        "ok": True,
        "buttons": [
            {"name": "", "path": "", "text": "Collect All", "x": 960, "y": 870, "interactable": True},
            {"name": "", "path": "", "text": "Do All", "x": 1300, "y": 870, "interactable": True},
        ],
    }
    min_vol_match = resolve_ui_graph(minimal_vol_ui)
    assert min_vol_match.buttons["volunteer_collect_all"] == (960, 870)
    assert min_vol_match.buttons["volunteer_do_all"] == (1300, 870)

    # 3. Bare "Retry" without has_result_nav must NOT map to result_retry
    non_result_retry_ui = {
        "ok": True,
        "buttons": [
            {
                "name": "ChoiceBtn",
                "path": "SafeArea/GameUi/SomeModal/ChoiceBtn",
                "text": "Retry",
                "x": 960,
                "y": 600,
                "interactable": True,
            },
        ],
    }
    assert "result_retry" not in resolve_ui_graph(non_result_retry_ui).buttons

    result_retry_flag_ui = {
        "ok": True,
        "has_result_nav": True,
        "buttons": [
            {"name": "", "path": "", "text": "Retry", "x": 1720, "y": 935, "interactable": True},
        ],
    }
    assert resolve_ui_graph(result_retry_flag_ui).buttons["result_retry"] == (1720, 935)

    # 4. CloseButton / Close Scale Button -> close_x (without hijacking AutoPartyWindow)
    shop_close_ui = {
        "ok": True,
        "nav": {
            "in_transition": False,
            "active_node": "Home",
            "active_window": "GameUi/ShopTopWindow",
            "ui_stack": [{"type": "Scene", "key": "Home"}],
            "window_stack": [{"type": "Window", "key": "GameUi/ShopTopWindow"}],
        },
        "buttons": [
            {
                "name": "CloseButton",
                "path": "Overlay Canvas/SafeArea/GameUi/ShopTopWindow/CloseButton",
                "text": "",
                "x": 1800,
                "y": 60,
                "interactable": True,
            },
        ],
    }
    shop_close_match = resolve_ui_graph(shop_close_ui)
    assert shop_close_match.buttons["close_x"] == (1800, 60)
    assert shop_close_match.buttons["popup_close"] == (1800, 60)

    buff_close_ui = {
        "ok": True,
        "nav": {
            "in_transition": False,
            "active_node": "GameUi/PartyBuffDetailWindow",
            "active_window": "GameUi/PartyBuffDetailWindow",
            "ui_stack": [],
            "window_stack": [{"type": "Window", "key": "GameUi/PartyBuffDetailWindow"}],
        },
        "buttons": [
            {
                "name": "Close Scale Button",
                "path": "Overlay Canvas/SafeArea/GameUi/PartyBuffDetailWindow/Close Scale Button",
                "text": "",
                "x": 1440,
                "y": 150,
                "interactable": True,
            },
        ],
    }
    buff_match = resolve_ui_graph(buff_close_ui)
    assert buff_match.buttons["close_x"] == (1440, 150)
    assert buff_match.buttons["popup_close"] == (1440, 150)

    autoparty_close_ui = {
        "ok": True,
        "buttons": [
            {
                "name": "CloseButton",
                "path": "SafeArea/GameUi/AutoPartyWindow/CloseButton",
                "text": "",
                "x": 1400,
                "y": 200,
                "interactable": True,
            },
        ],
    }
    ap_match = resolve_ui_graph(autoparty_close_ui)
    assert ap_match.state == ScreenState.QUEST_PREP
    assert ap_match.buttons["close_x"] == (1400, 200)
    assert "popup_close" not in ap_match.buttons

    # 5. Unstacked RewardModalWindow (active_window=None) over QuestTop resolves PROMO_POPUP
    unstacked_reward_ui = {
        "ok": True,
        "nav": {
            "in_transition": False,
            "active_node": "GameUi/QuestTop",
            "active_window": None,
            "ui_stack": [
                {"type": "Scene", "key": "Home"},
                {"type": "Component", "key": "GameUi/QuestTop"},
            ],
            "window_stack": [],
        },
        "buttons": [
            {
                "name": "Maze",
                "path": "GameUi/QuestTop/Container/Maze/Maze",
                "text": "Maze Dive",
                "x": 1590,
                "y": 325,
                "canvas_order": 0,
                "interactable": True,
            },
            {
                "name": "Ok Button Variant",
                "path": "SafeArea/GameUi/RewardModalWindow/ModalFrame Reward Variant/Frame/UnderCenter/Buttons/Ok Button Variant",
                "text": "OK",
                "x": 960,
                "y": 900,
                "canvas_order": 20,
                "interactable": True,
            },
        ],
    }
    reward_match = resolve_ui_graph(unstacked_reward_ui)
    assert reward_match.state == ScreenState.PROMO_POPUP
    assert reward_match.node_id == "RewardModalWindow"


def test_ui_graph_main_quest_difficulty_and_action_metadata() -> None:
    quest_top_ui = {
        "ok": True,
        "nav": {"in_transition": False, "active_node": "QuestTop"},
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
    qt_match = resolve_ui_graph(quest_top_ui)
    assert qt_match.buttons["quest_main"] == (1298, 320)

    normal_ui = {
        "ok": True,
        "nav": None,
        "buttons": [
            {
                "name": "Scale Button Variant Change Difficulty",
                "path": "CenterBottom/Buttons/Change Difficulity Button Container/Scale Button Variant Change Difficulty",
                "text": "Difficulty",
                "x": 1712,
                "y": 779,
                "canvas_order": 10,
            },
            {
                "name": "RightArrow",
                "path": "MapContainer/NormalMapComponent/Arrows/RightArrow",
                "text": "",
                "x": 1480,
                "y": 919,
                "canvas_order": 10,
            },
            {
                "name": "Scale Button Variant MainQuestStandby",
                "path": "MiddleDown/ButtonContainer/ButtonContainer/Scale Button Variant MainQuestStandby",
                "text": "Start Quest",
                "x": 1675,
                "y": 944,
                "canvas_order": 10,
            },
            {
                "name": "Scale Button Variant Home",
                "path": "Layout/Menu/HomeButtonConatiner/Scale Button Variant Home",
                "text": "",
                "x": 1652,
                "y": 51,
                "canvas_order": 11,
            },
        ],
    }
    m_normal = resolve_ui_graph(normal_ui)
    assert m_normal.state == ScreenState.OUTSIDE_MAZE
    assert m_normal.node_id == "MainQuest"
    assert m_normal.buttons["main_quest_start"] == (1675, 944)
    assert m_normal.buttons["main_quest_difficulty"] == (1712, 779)
    assert m_normal.buttons["home_header"] == (1652, 51)
    assert m_normal.metadata["main_quest_difficulty"] == "normal"
    assert m_normal.metadata["main_quest_action"] == "start_quest"

    hard_ui = {
        "ok": True,
        "nav": {"in_transition": False, "active_node": "GameUi/MainQuest"},
        "buttons": [
            {
                "name": "Scale Button Variant Change Difficulty",
                "path": "CenterBottom/Buttons/Change Difficulity Button Container/Scale Button Variant Change Difficulty",
                "text": "Difficulty",
                "x": 1712,
                "y": 779,
                "canvas_order": 10,
            },
            {
                "name": "HardRankingButton",
                "path": "HardBattle/HardRankingButton",
                "text": "",
                "x": 1600,
                "y": 200,
                "canvas_order": 10,
            },
            {
                "name": "Scale Button Variant MainQuestStandby",
                "path": "MiddleDown/ButtonContainer/ButtonContainer/Scale Button Variant MainQuestStandby",
                "text": "Play Scenario",
                "x": 1675,
                "y": 944,
                "canvas_order": 10,
            },
        ],
    }
    m_hard = resolve_ui_graph(hard_ui)
    assert m_hard.state == ScreenState.OUTSIDE_MAZE
    assert m_hard.node_id == "MainQuest"
    assert m_hard.metadata["main_quest_difficulty"] == "hard"
    assert m_hard.metadata["main_quest_action"] == "play_scenario"

    mid_swap_ui = {
        "ok": True,
        "nav": {"in_transition": False, "active_node": "GameUi/MainQuest"},
        "buttons": [
            {
                "name": "Scale Button Variant Change Difficulty",
                "path": "CenterBottom/Buttons/Change Difficulity Button Container/Scale Button Variant Change Difficulty",
                "text": "Difficulty",
                "x": 1712,
                "y": 779,
                "canvas_order": 10,
            },
        ],
    }
    m_swap = resolve_ui_graph(mid_swap_ui)
    assert m_swap.state == ScreenState.OUTSIDE_MAZE
    assert m_swap.node_id == "MainQuest"
    assert "main_quest_difficulty" not in m_swap.metadata


def test_ui_graph_scenario_isolation_and_roles() -> None:
    scenario_ui = {
        "ok": True,
        "nav": None,
        "buttons": [
            {
                "name": "MenuButton",
                "path": "RightTop/Menu/Container/MenuButton",
                "text": "",
                "x": 1860,
                "y": 60,
                "canvas_order": 10,
            },
            {
                "name": "SkipButton",
                "path": "Menu/MenuButtons/Container/SkipButton",
                "text": "Skip",
                "x": 1297,
                "y": 60,
                "canvas_order": 10,
            },
            {
                "name": "ChoiceElement2",
                "path": "UI/Choce/Container/ChoiceElement2",
                "text": "Option B",
                "x": 1442,
                "y": 560,
                "canvas_order": 10,
            },
            {
                "name": "ChoiceElement",
                "path": "UI/Choce/Container/ChoiceElement",
                "text": "Option A",
                "x": 1442,
                "y": 448,
                "canvas_order": 10,
            },
        ],
    }
    m_scen = resolve_ui_graph(scenario_ui)
    assert m_scen.state == ScreenState.OUTSIDE_MAZE
    assert m_scen.node_id == "Scenario"
    assert m_scen.buttons["scenario_menu"] == (1860, 60)
    assert m_scen.buttons["scenario_skip"] == (1297, 60)
    assert m_scen.buttons["scenario_choice"] == (1442, 448)
    assert "skip" not in m_scen.buttons

    scenario_nav_ui = {
        "ok": True,
        "nav": {"in_transition": False, "active_node": "GameUi/Scenario"},
        "buttons": [
            {
                "name": "SkipButton",
                "path": "Menu/MenuButtons/Container/SkipButton",
                "text": "Skip",
                "x": 1297,
                "y": 60,
                "canvas_order": 10,
            }
        ],
    }
    m_scen_nav = resolve_ui_graph(scenario_nav_ui)
    assert m_scen_nav.state == ScreenState.OUTSIDE_MAZE
    assert m_scen_nav.node_id == "Scenario"
    assert m_scen_nav.buttons["scenario_skip"] == (1297, 60)
    assert "skip" not in m_scen_nav.buttons


def test_ui_graph_news_pop_window_routes_next_then_close() -> None:
    next_btn = {
        "name": "Button Variant Next",
        "path": "GameUi/NewsPopWindow/Container/NextButtonContainer/Button Variant Next",
        "text": "",
        "x": 1200,
        "y": 900,
        "canvas_order": 20,
    }
    close_btn = {
        "name": "Button Variant Close",
        "path": "GameUi/NewsPopWindow/Container/CloseButtonContainer/Button Variant Close",
        "text": "",
        "x": 1600,
        "y": 120,
        "canvas_order": 20,
    }
    slide_ui = {
        "ok": True,
        "nav": {
            "in_transition": False,
            "active_node": "Home",
            "active_window": "GameUi/NewsPopWindow",
            "window_stack": ["GameUi/NewsPopWindow"],
        },
        "buttons": [close_btn, next_btn],
    }
    m_slide = resolve_ui_graph(slide_ui)
    assert m_slide.state == ScreenState.PROMO_POPUP
    assert m_slide.node_id == "NewsPopWindow"
    assert m_slide.buttons["popup_close"] == (1200, 900)
    assert (
        m_slide.button_paths["popup_close"]
        == "GameUi/NewsPopWindow/Container/NextButtonContainer/Button Variant Next"
    )

    last_slide_ui = {
        "ok": True,
        "nav": {
            "in_transition": False,
            "active_node": "Home",
            "active_window": "GameUi/NewsPopWindow",
            "window_stack": ["GameUi/NewsPopWindow"],
        },
        "buttons": [close_btn],
    }
    m_last = resolve_ui_graph(last_slide_ui)
    assert m_last.state == ScreenState.PROMO_POPUP
    assert m_last.node_id == "NewsPopWindow"
    assert m_last.buttons["popup_close"] == (1600, 120)
    assert (
        m_last.button_paths["popup_close"]
        == "GameUi/NewsPopWindow/Container/CloseButtonContainer/Button Variant Close"
    )

    # Fallback without nav payload still resolves NewsPopWindow and routes Next -> popup_close
    m_no_nav = resolve_ui_graph({"ok": True, "nav": None, "buttons": [close_btn, next_btn]})
    assert m_no_nav.state == ScreenState.PROMO_POPUP
    assert m_no_nav.node_id == "NewsPopWindow"
    assert m_no_nav.buttons["popup_close"] == (1200, 900)


def test_ui_graph_joint_tactic_top_window_resolution() -> None:
    jt_buttons = [
        {
            "name": "JointTacticButton",
            "path": "GameUi/JointTacticTopWindow/Layout/Container/JointTacticButton",
            "text": "Left: 10",
            "x": 1280,
            "y": 540,
            "canvas_order": 20,
        },
        {
            "name": "SchoolTacticButton",
            "path": "GameUi/JointTacticTopWindow/Layout/Container/SchoolTacticButton",
            "text": "",
            "x": 640,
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
        {
            "name": "TacticExercises",
            "path": "GameUi/QuestTop/Container/TacticExercises/TacticExercises",
            "text": "",
            "x": 1477,
            "y": 602,
            "canvas_order": 0,
        },
    ]
    m_nav = resolve_ui_graph(
        {
            "ok": True,
            "nav": {
                "in_transition": False,
                "active_node": "GameUi/QuestTop",
                "active_window": "GameUi/JointTacticTopWindow",
                "window_stack": ["GameUi/JointTacticTopWindow"],
            },
            "buttons": jt_buttons,
        }
    )
    assert m_nav.state == ScreenState.OUTSIDE_MAZE
    assert m_nav.node_id == "JointTacticTopWindow"
    assert m_nav.buttons["school_tactics"] == (640, 540)
    assert (
        m_nav.button_paths["school_tactics"]
        == "GameUi/JointTacticTopWindow/Layout/Container/SchoolTacticButton"
    )
    assert m_nav.buttons["joint_tactics"] == (1280, 540)
    assert m_nav.buttons["popup_close"] == (1800, 60)
    assert (
        m_nav.button_paths["popup_close"]
        == "Overlay Canvas/SafeArea/GameUi/JointTacticTopWindow/CloseButton"
    )

    # Fallback without nav also resolves to JointTacticTopWindow (not QuestTop or PROMO_POPUP)
    m_no_nav = resolve_ui_graph({"ok": True, "nav": None, "buttons": jt_buttons})
    assert m_no_nav.state == ScreenState.OUTSIDE_MAZE
    assert m_no_nav.node_id == "JointTacticTopWindow"
    assert m_no_nav.buttons["school_tactics"] == (640, 540)
    assert m_no_nav.buttons["popup_close"] == (1800, 60)




