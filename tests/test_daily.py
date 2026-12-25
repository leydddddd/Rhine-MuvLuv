"""Tests for DailyRoutineRunner orchestration, phase ordering, and cancellation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont
import pytest

from muvluv_assist.config import (
    AppConfig,
    DailyRoutineConfig,
    ExtracurricularConfig,
    RunnerConfig,
    SimulationConfig,
    StartAreaConfig,
    WindowConfig,
)
from muvluv_assist.daily.runner import DailyRoutineRunner
from muvluv_assist.logging_setup import AssistLogger
from muvluv_assist.maze.runner import MazeRunner
from muvluv_assist.vision.ocr import OcrEngine
from muvluv_assist.vision.roi import CANONICAL_SIZE, SIM_BACK_PT
from tests.test_exercises import _exercises_ui, _make_exercises_frame
from tests.test_runner import FakeWindowController, RecordingInput, _make_lobby_frame
from tests.test_simulation import _make_sim_hub_frame, _make_sim_stage_frame


@pytest.fixture(scope="module")
def ocr_engine() -> OcrEngine:
    return OcrEngine()


def _make_outside_frame(badge_text: str) -> Image.Image:
    img = Image.new("RGB", CANONICAL_SIZE, (22, 46, 98))
    draw = ImageDraw.Draw(img)
    font_lg = ImageFont.load_default(size=44)
    draw.rectangle((130, 18, 445, 84), fill=(245, 248, 252))
    draw.text((150, 28), badge_text, fill=(30, 40, 60), font=font_lg)
    draw.rectangle((400, 220, 1520, 760), fill=(240, 244, 250))
    return img


def test_daily_routine_executes_all_enabled_phases_in_order(
    tmp_path: Path, ocr_engine: OcrEngine, monkeypatch
):
    call_order: list[tuple[str, Any]] = []

    class FakeExtracurricularRunner:
        def __init__(self, cfg, window_ctrl, input_ctrl, ocr, logger, *, hotkey_checker=None, sleep_fn=None, monotonic_fn=None):
            self.cfg = cfg
            self.stopped = False
            call_order.append(("extracurricular_init", (
                cfg.extracurricular.enabled,
                cfg.extracurricular.collect_all,
                cfg.extracurricular.do_all,
                cfg.extracurricular.idle_mining_collect,
            )))

        def run(self, *, max_steps=None):
            call_order.append(("extracurricular_run", max_steps))
            # Sub-runners set stopped=True upon clean completion; must NOT cancel daily routine.
            self.stopped = True
            return {"collected": 1, "dispatched": 1, "idle_collected": 1}

    class FakeSimulationRunner:
        def __init__(self, cfg, window_ctrl, input_ctrl, ocr, logger, *, hotkey_checker=None, sleep_fn=None, monotonic_fn=None):
            self.stopped = False
            call_order.append(("simulation_init", cfg.simulation.tower))

        def run(self, *, max_steps=None):
            call_order.append(("simulation_run", max_steps))
            self.stopped = True
            return 2

    class FakeExercisesRunner:
        def __init__(self, cfg, window_ctrl, input_ctrl, ocr, logger, *, hotkey_checker=None, sleep_fn=None, monotonic_fn=None):
            self.stopped = False
            call_order.append(("exercises_init", cfg.exercises.difficulty))

        def run(self, *, max_steps=None):
            call_order.append(("exercises_run", max_steps))
            self.stopped = True
            return 1

    class FakeMazeRunner:
        def __init__(self, cfg, window_ctrl, input_ctrl, ocr, logger, *, hotkey_checker=None, sleep_fn=None, monotonic_fn=None):
            self.stopped = False
            call_order.append(("maze_init", cfg.start_area.mode))

        def run_loop(self, max_steps=None):
            call_order.append(("maze_run", max_steps))
            return 1

    monkeypatch.setattr("muvluv_assist.daily.runner.ExtracurricularRunner", FakeExtracurricularRunner)
    monkeypatch.setattr("muvluv_assist.daily.runner.SimulationRunner", FakeSimulationRunner)
    monkeypatch.setattr("muvluv_assist.daily.runner.ExercisesRunner", FakeExercisesRunner)
    monkeypatch.setattr("muvluv_assist.daily.runner.MazeRunner", FakeMazeRunner)

    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        daily=DailyRoutineConfig(
            run_extracurricular=True,
            run_idle_mining=True,
            run_simulation=True,
            run_exercises=True,
            run_maze_dive=True,
        ),
    )
    logger = AssistLogger(tmp_path / "logs")
    try:
        runner = DailyRoutineRunner(
            cfg,
            FakeWindowController([_make_outside_frame("Home")]),
            RecordingInput(),
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        summary = runner.run(max_steps_per_phase=5)
        assert runner.stopped is False
        assert summary["cancelled"] is False
        assert summary["phases"] == [
            "extracurricular",
            "idle_mining",
            "simulation",
            "exercises",
            "maze_dive",
        ]
        assert summary["extracurricular"] == {"collected": 1, "dispatched": 1}
        assert summary["idle_mining"] == {"idle_collected": 1}
        assert summary["simulation"] == 2
        assert summary["exercises"] == 1
        assert summary["maze_dive"] == 1
        assert call_order == [
            ("extracurricular_init", (True, True, True, True)),
            ("extracurricular_run", 5),
            ("simulation_init", "all_attributes"),
            ("simulation_run", 5),
            ("exercises_init", "highest"),
            ("exercises_run", 5),
            ("maze_init", "current"),
            ("maze_run", 5),
        ]
    finally:
        logger.close()


def test_daily_routine_halts_immediately_on_f9_stop_hotkey_and_request_stop(
    tmp_path: Path, ocr_engine: OcrEngine, monkeypatch
):
    launched: list[str] = []
    f9_active = [False]

    class StopHotkeyExtracurricular:
        def __init__(self, cfg, window_ctrl, input_ctrl, ocr, logger, *, hotkey_checker=None, sleep_fn=None, monotonic_fn=None):
            self._hotkey_checker = hotkey_checker
            self.stopped = False
            launched.append("extracurricular")

        def run(self, *, max_steps=None):
            f9_active[0] = True
            if self._hotkey_checker(0x78):  # F9 stop hotkey triggered mid-phase
                self.stopped = True
            return {"collected": 0, "dispatched": 0, "idle_collected": 0}

    class ShouldNotRun:
        def __init__(self, *args, **kwargs):
            launched.append("should_not_run")
            raise AssertionError("Later phase must not launch after stop")

    monkeypatch.setattr("muvluv_assist.daily.runner.ExtracurricularRunner", StopHotkeyExtracurricular)
    monkeypatch.setattr("muvluv_assist.daily.runner.SimulationRunner", ShouldNotRun)
    monkeypatch.setattr("muvluv_assist.daily.runner.ExercisesRunner", ShouldNotRun)
    monkeypatch.setattr("muvluv_assist.daily.runner.MazeRunner", ShouldNotRun)

    cfg = AppConfig(
        daily=DailyRoutineConfig(
            run_extracurricular=True,
            run_idle_mining=True,
            run_simulation=True,
            run_exercises=True,
            run_maze_dive=True,
        )
    )
    logger = AssistLogger(tmp_path / "logs_f9")
    try:
        runner = DailyRoutineRunner(
            cfg,
            FakeWindowController([_make_outside_frame("Home")]),
            RecordingInput(),
            ocr_engine,
            logger,
            hotkey_checker=lambda vk: f9_active[0] and vk == 0x78,
            sleep_fn=lambda _s: None,
        )
        summary = runner.run()
        assert runner.stopped is True
        assert summary["cancelled"] is True
        assert launched == ["extracurricular"]
    finally:
        logger.close()

    # Also verify UI-style request_stop() mid-phase halts later phases immediately
    launched.clear()
    runner_ref: list[DailyRoutineRunner] = []

    class RequestStopExtracurricular:
        def __init__(self, cfg, window_ctrl, input_ctrl, ocr, logger, *, hotkey_checker=None, sleep_fn=None, monotonic_fn=None):
            self.stopped = False
            launched.append("extracurricular")

        def run(self, *, max_steps=None):
            runner_ref[0].request_stop()
            return {"collected": 0, "dispatched": 0, "idle_collected": 0}

    monkeypatch.setattr("muvluv_assist.daily.runner.ExtracurricularRunner", RequestStopExtracurricular)
    logger2 = AssistLogger(tmp_path / "logs_req")
    try:
        r2 = DailyRoutineRunner(
            cfg,
            FakeWindowController([]),
            RecordingInput(),
            ocr_engine,
            logger2,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        runner_ref.append(r2)
        summary2 = r2.run()
        assert r2.stopped is True
        assert summary2["cancelled"] is True
        assert launched == ["extracurricular"]
    finally:
        logger2.close()


def test_daily_routine_skips_unchecked_phases_and_adjusts_extracurricular_copy(
    tmp_path: Path, ocr_engine: OcrEngine, monkeypatch
):
    seen_phases: list[str] = []
    seen_extra_cfg: list[ExtracurricularConfig] = []

    class FakeExtra:
        def __init__(self, cfg, *args, **kwargs):
            seen_phases.append("activities")
            seen_extra_cfg.append(cfg.extracurricular)
            self.stopped = False

        def run(self, *, max_steps=None):
            self.stopped = True
            return {"collected": 0, "dispatched": 0, "idle_collected": 1}

    class FakeSim:
        def __init__(self, *args, **kwargs):
            seen_phases.append("simulation")
            self.stopped = False

        def run(self, *, max_steps=None):
            self.stopped = True
            return 0

    class FakeEx:
        def __init__(self, *args, **kwargs):
            seen_phases.append("exercises")
            self.stopped = False

        def run(self, *, max_steps=None):
            self.stopped = True
            return 1

    class FakeMaze:
        def __init__(self, *args, **kwargs):
            seen_phases.append("maze")
            self.stopped = False

        def run_loop(self, max_steps=None):
            return 1

    monkeypatch.setattr("muvluv_assist.daily.runner.ExtracurricularRunner", FakeExtra)
    monkeypatch.setattr("muvluv_assist.daily.runner.SimulationRunner", FakeSim)
    monkeypatch.setattr("muvluv_assist.daily.runner.ExercisesRunner", FakeEx)
    monkeypatch.setattr("muvluv_assist.daily.runner.MazeRunner", FakeMaze)

    cfg = AppConfig(
        extracurricular=ExtracurricularConfig(
            enabled=True, collect_all=True, do_all=True, idle_mining_collect=True
        ),
        daily=DailyRoutineConfig(
            run_extracurricular=False,
            run_idle_mining=True,
            run_simulation=False,
            run_exercises=True,
            run_maze_dive=False,
        ),
    )
    logger = AssistLogger(tmp_path / "logs_skip")
    try:
        runner = DailyRoutineRunner(
            cfg,
            FakeWindowController([_make_outside_frame("Home")]),
            RecordingInput(),
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        summary = runner.run()
        assert seen_phases == ["activities", "exercises"]
        assert summary["phases"] == ["idle_mining", "exercises"]
        assert seen_extra_cfg[0].enabled is False
        assert seen_extra_cfg[0].collect_all is False
        assert seen_extra_cfg[0].do_all is False
        assert seen_extra_cfg[0].idle_mining_collect is True
        # Original config must remain untouched
        assert cfg.extracurricular.enabled is True
        assert cfg.extracurricular.collect_all is True
        assert cfg.extracurricular.do_all is True
    finally:
        logger.close()

    # Subcase: both extracurricular and idle mining unchecked -> ExtracurricularRunner not invoked
    seen_phases.clear()
    cfg2 = AppConfig(
        daily=DailyRoutineConfig(
            run_extracurricular=False,
            run_idle_mining=False,
            run_simulation=True,
            run_exercises=False,
            run_maze_dive=False,
        )
    )
    logger2 = AssistLogger(tmp_path / "logs_sim_only")
    try:
        runner2 = DailyRoutineRunner(
            cfg2,
            FakeWindowController([_make_outside_frame("Home")]),
            RecordingInput(),
            ocr_engine,
            logger2,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        summary2 = runner2.run()
        assert seen_phases == ["simulation"]
        assert summary2["phases"] == ["simulation"]
    finally:
        logger2.close()


def test_daily_routine_real_subrunners_clean_exhaustion_continues_next_phase(
    tmp_path: Path, ocr_engine: OcrEngine
):
    """Real ExtracurricularRunner + SimulationRunner + ExercisesRunner proceed when each finishes cleanly."""

    class BridgeInput(RecordingInput):
        def get_state(self) -> dict[str, Any]:
            return {
                "ok": True,
                "in_battle": False,
                "extracurricular": {"done_count": 0, "doing_count": 3, "unset_count": 0},
                "simulation": {
                    "towers": {
                        "all_attributes": {"current_stage": 1, "attempts_left": 0, "is_open_today": True}
                    }
                },
                "exercises": {"attempts_left": 0, "daily_try_limit": 2},
            }

        def get_ui(self) -> dict[str, Any]:
            return {"ok": True, "active_screen": "Home", "buttons": []}

    frames = [_make_outside_frame("Home")] * 10
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        extracurricular=ExtracurricularConfig(idle_mining_collect=False),
        daily=DailyRoutineConfig(
            run_extracurricular=True,
            run_idle_mining=False,
            run_simulation=True,
            run_exercises=True,
            run_maze_dive=False,
        ),
    )
    logger = AssistLogger(tmp_path / "logs_real")
    try:
        runner = DailyRoutineRunner(
            cfg,
            FakeWindowController(frames),
            BridgeInput(),
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        summary = runner.run(max_steps_per_phase=5)
        assert summary["cancelled"] is False
        assert summary["phases"] == ["extracurricular", "simulation", "exercises"]
        assert summary["simulation"] == 0
        assert summary["exercises"] == 0
    finally:
        logger.close()


def test_daily_routine_cross_phase_handoff_from_sim_stage_and_exercises_to_maze(
    tmp_path: Path, ocr_engine: OcrEngine
):
    """DailyRoutineRunner backs out of SIM_STAGE before Exercises and out of EXERCISES before Maze."""
    back_btn = {
        "name": "BackButton",
        "path": "HeaderUi/LeftTop/Title/BackButton",
        "text": "",
        "x": 72,
        "y": 52,
        "interactable": True,
    }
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
            },
            {
                "name": "MazeDive",
                "path": "GameUi/QuestTop/Container/MazeDive",
                "text": "MAZE DIVE",
                "x": 1577,
                "y": 400,
                "interactable": True,
            },
        ],
    }
    frames = [
        _make_sim_stage_frame(5, "0 attempts left"),                   # 0: Phase 2 stops on SIM_STAGE, then _return_to_hub clicks Back
        _make_sim_hub_frame(),                                         # 1: _return_to_hub clicks Back -> Quest
        _make_outside_frame("Quest"),                                  # 2: _return_to_hub done; Phase 3 clicks TacticExercises
        _make_exercises_frame("0 attempts left", disabled_btn=True),   # 3: Phase 3 stops on EXERCISES; _return_to_hub clicks Back
        _make_outside_frame("Quest"),                                  # 4: _return_to_hub done; Phase 4 clicks MAZE DIVE
        _make_lobby_frame(20),                                         # 5: Phase 4 reaches Lobby
    ]
    uis = [
        {"ok": True, "active_screen": "BattleSimulation", "buttons": [back_btn]},
        {"ok": True, "active_screen": "BattleSimulation", "buttons": [back_btn]},
        quest_ui,
        _exercises_ui() | {"buttons": _exercises_ui()["buttons"] + [back_btn]},
        quest_ui,
        {"ok": True, "active_screen": "Home", "buttons": []},
    ]
    win_ctrl = FakeWindowController(frames)

    class HandoffBridgeInput(RecordingInput):
        def get_state(self) -> dict[str, Any]:
            return {
                "ok": True,
                "in_battle": False,
                "simulation": {
                    "towers": {
                        "aggressive": {"current_stage": 5, "attempts_left": 0, "is_open_today": True}
                    }
                },
                "exercises": {
                    "attempts_left": 1 if win_ctrl.idx == 2 else 0,
                    "daily_try_limit": 2,
                },
            }

        def get_ui(self) -> dict[str, Any]:
            return uis[win_ctrl.idx]

    inp = HandoffBridgeInput(on_click=lambda _xy: win_ctrl.advance())
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        simulation=SimulationConfig(tower="aggressive", stop_on_zero_attempts=True),
        start_area=StartAreaConfig(mode="current"),
        daily=DailyRoutineConfig(
            run_extracurricular=False,
            run_idle_mining=False,
            run_simulation=True,
            run_exercises=True,
            run_maze_dive=True,
        ),
    )
    logger = AssistLogger(tmp_path / "logs_handoff")
    try:
        runner = DailyRoutineRunner(
            cfg,
            win_ctrl,
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        summary = runner.run(max_steps_per_phase=2)
        assert summary["cancelled"] is False
        assert summary["phases"] == ["simulation", "exercises", "maze_dive"]
        assert inp.canonical_points == [
            (72, 52),     # _return_to_hub: SIM_STAGE -> Simulate (back)
            (72, 52),     # _return_to_hub: SIM_HUB -> Quest
            (1480, 605),  # ExercisesRunner: Quest -> TacticExercises
            (72, 52),     # _return_to_hub: EXERCISES -> Quest
            (1577, 400),  # MazeRunner: Quest -> MAZE DIVE
            (1720, 830),  # MazeRunner: Lobby -> Prepare
        ]
    finally:
        logger.close()

    # MazeRunner started directly on EXERCISES must NOT raise KeyError and must back out cleanly
    win_maze = FakeWindowController([_make_exercises_frame("0 attempts left", disabled_btn=True)])
    inp_maze = RecordingInput(on_click=lambda _xy: win_maze.advance())
    logger_maze = AssistLogger(tmp_path / "logs_maze_exercises")
    try:
        maze_runner = MazeRunner(
            AppConfig(window=WindowConfig(screenshot_interval_sec=0.0)),
            win_maze,
            inp_maze,
            ocr_engine,
            logger_maze,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        res = maze_runner.step_once()
        assert "Back out" in res
        assert inp_maze.canonical_points == [SIM_BACK_PT]
    finally:
        logger_maze.close()


def test_daily_routine_f8_pause_then_f9_stop_mid_phase(
    tmp_path: Path, ocr_engine: OcrEngine
):
    pressed: set[int] = set()
    launched: list[str] = []

    class PauseThenStopSim:
        def __init__(self, cfg, window_ctrl, input_ctrl, ocr, logger, *, hotkey_checker=None, sleep_fn=None, monotonic_fn=None):
            self._hotkey_checker = hotkey_checker
            self.stopped = False
            launched.append("simulation")

        def run(self, *, max_steps=None):
            # Press F8 (0x77) pause first, verify stop is still False, then press F9 (0x78) stop
            pressed.add(0x77)
            assert self._hotkey_checker(0x77) is True
            assert self._hotkey_checker(0x78) is False
            pressed.clear()
            pressed.add(0x78)
            if self._hotkey_checker(0x78):
                self.stopped = True
            return 0

    class ShouldNotLaunch:
        def __init__(self, *args, **kwargs):
            raise AssertionError("Exercises must not run after F8 pause -> F9 stop")

    cfg = AppConfig(
        runner=RunnerConfig(pause_hotkey="F8", stop_hotkey="F9"),
        daily=DailyRoutineConfig(
            run_extracurricular=False,
            run_idle_mining=False,
            run_simulation=True,
            run_exercises=True,
            run_maze_dive=False,
        ),
    )
    logger = AssistLogger(tmp_path / "logs_f8_f9")
    try:
        import muvluv_assist.daily.runner as daily_mod

        orig_sim = daily_mod.SimulationRunner
        orig_ex = daily_mod.ExercisesRunner
        daily_mod.SimulationRunner = PauseThenStopSim  # type: ignore[misc]
        daily_mod.ExercisesRunner = ShouldNotLaunch  # type: ignore[misc]
        try:
            runner = DailyRoutineRunner(
                cfg,
                FakeWindowController([]),
                RecordingInput(),
                ocr_engine,
                logger,
                hotkey_checker=lambda vk: vk in pressed,
                sleep_fn=lambda _s: None,
            )
            summary = runner.run()
            assert runner.stopped is True
            assert summary["cancelled"] is True
            assert launched == ["simulation"]
            assert summary["phases"] == []
        finally:
            daily_mod.SimulationRunner = orig_sim  # type: ignore[misc]
            daily_mod.ExercisesRunner = orig_ex  # type: ignore[misc]
    finally:
        logger.close()


def test_daily_routine_routes_from_sim_defeat_to_exercises_via_nav_graph(
    tmp_path: Path, ocr_engine: OcrEngine
):
    from muvluv_assist.config import ExercisesConfig
    from muvluv_assist.exercises.runner import ExercisesRunner

    defeat_ui = {
        "ok": True,
        "active_screen": "Battle",
        "has_result_nav": True,
        "buttons": [
            {
                "name": "Home Button",
                "path": "Safe Area/Center Anchor/Result Navigation/Home Button",
                "text": "Home",
                "x": 238,
                "y": 943,
                "canvas_order": 20,
                "interactable": True,
            },
            {
                "name": "Replay Button",
                "path": "Safe Area/Center Anchor/Result Navigation/Replay Button",
                "text": "Retry",
                "x": 1725,
                "y": 938,
                "canvas_order": 20,
                "interactable": True,
            },
        ],
    }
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
                "interactable": True,
            },
        ],
    }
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
                "text": "Exercises",
                "x": 1477,
                "y": 602,
                "canvas_order": 0,
                "interactable": True,
            },
        ],
    }
    ex_ui = _exercises_ui()

    # Phase 2 stops on ResultDefeat (or leaves ResultDefeat visible), then DailyRoutineRunner
    # routes ResultDefeat -> Home -> QuestTop -> SchoolTacticalExercise for Phase 3.
    frames = [
        _make_outside_frame("Defeat"),  # 0: Phase 2 (1 step -> stops after clicking Home, or lingers)
        _make_outside_frame("Defeat"),  # 1: Between-phase nav sees ResultDefeat -> Home Button
        _make_outside_frame("Home"),    # 2: Home -> QuestButton -> QuestTop
        _make_outside_frame("Quest"),   # 3: QuestTop -> TacticExercises -> SchoolTacticalExercise
        _make_exercises_frame("0 attempts left", disabled_btn=True),  # 4: Exercises stops cleanly
    ]
    uis = [defeat_ui, defeat_ui, home_ui, quest_ui, ex_ui]
    win_ctrl = FakeWindowController(frames)

    class DefeatToExercisesInput(RecordingInput):
        def get_state(self) -> dict[str, Any]:
            if win_ctrl.idx <= 1:
                return {"ok": True, "in_battle": False, "last_battle_outcome": "Defeat"}
            return {
                "ok": True,
                "in_battle": False,
                "exercises": {"attempts_left": 0 if win_ctrl.idx >= 4 else 1, "daily_try_limit": 2},
            }

        def get_ui(self) -> dict[str, Any]:
            return uis[win_ctrl.idx]

    inp = DefeatToExercisesInput(on_click=lambda _xy: win_ctrl.advance())
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        simulation=SimulationConfig(tower="all_attributes", max_defeat_retries=0),
        exercises=ExercisesConfig(stop_on_zero_attempts=True),
        daily=DailyRoutineConfig(
            run_extracurricular=False,
            run_idle_mining=False,
            run_simulation=True,
            run_exercises=True,
            run_maze_dive=False,
        ),
    )
    logger = AssistLogger(tmp_path / "logs_defeat_to_ex")
    try:
        runner = DailyRoutineRunner(
            cfg,
            win_ctrl,
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        summary = runner.run(max_steps_per_phase=3)
        assert summary["cancelled"] is False
        assert summary["phases"] == ["simulation", "exercises"]
        assert inp.canonical_points == [
            (238, 943),   # Phase 2 SimulationRunner: Defeat limit -> Home Button
            (238, 943),   # Between-phase nav: lingering ResultDefeat -> Home Button
            (1147, 946),  # Home -> QuestButton (QuestTop)
            (1477, 602),  # QuestTop -> TacticExercises (SchoolTacticalExercise)
        ]

        # Direct _navigate_between_phases call from ResultDefeat to ExercisesRunner.ENTRY_NODES
        win_ctrl.idx = 1
        inp.canonical_points.clear()
        assert runner._navigate_between_phases(ExercisesRunner.ENTRY_NODES) is True
        assert inp.canonical_points == [(238, 943), (1147, 946), (1477, 602)]
    finally:
        logger.close()


def test_daily_routine_aborts_on_blocked_active_run_and_preserves_headless_mocks(
    tmp_path: Path, ocr_engine: OcrEngine, monkeypatch
):
    launched: list[str] = []

    class DoneExtra:
        def __init__(self, *args, **kwargs):
            self.stopped = False
            launched.append("extracurricular")

        def run(self, *, max_steps=None):
            self.stopped = True
            return {"collected": 0, "dispatched": 0, "idle_collected": 0}

    class ShouldNotStart:
        def __init__(self, *args, **kwargs):
            launched.append("should_not_start")
            raise AssertionError("Phase 3 must not start when navigation is blocked in active Combat")

    monkeypatch.setattr("muvluv_assist.daily.runner.ExtracurricularRunner", DoneExtra)
    monkeypatch.setattr("muvluv_assist.daily.runner.ExercisesRunner", ShouldNotStart)

    combat_ui = {
        "ok": True,
        "active_screen": "Battle",
        "nav": {
            "in_transition": False,
            "active_node": "Combat",
            "active_window": None,
            "ui_stack": [{"type": "Scene", "key": "Battle"}],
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

    class CombatBlockedInput(RecordingInput):
        def get_state(self) -> dict[str, Any]:
            return {"ok": True, "in_battle": True}

        def get_ui(self) -> dict[str, Any]:
            return combat_ui

    win_ctrl = FakeWindowController([_make_outside_frame("Battle")])
    inp = CombatBlockedInput()
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        daily=DailyRoutineConfig(
            run_extracurricular=True,
            run_idle_mining=False,
            run_simulation=False,
            run_exercises=True,
            run_maze_dive=False,
        ),
    )
    logger = AssistLogger(tmp_path / "logs_blocked")
    try:
        runner = DailyRoutineRunner(
            cfg,
            win_ctrl,
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        summary = runner.run()
        assert runner.stopped is True
        assert summary["cancelled"] is True
        assert summary["phases"] == ["extracurricular"]
        assert launched == ["extracurricular"]
        assert inp.canonical_points == []
        log_text = (tmp_path / "logs_blocked" / "status.log").read_text(encoding="utf-8")
        assert "Blocked" in log_text or "blocked" in log_text
    finally:
        logger.close()

    # Preserve valid Home mock across enabled phases, while capture+UI-unavailable aborts safely
    class HeadlessExtra:
        def __init__(self, *args, **kwargs):
            self.stopped = False

        def run(self, *, max_steps=None):
            self.stopped = True
            return {"collected": 0, "dispatched": 0, "idle_collected": 0}

    class HeadlessEx:
        def __init__(self, *args, **kwargs):
            self.stopped = False

        def run(self, *, max_steps=None):
            self.stopped = True
            return 0

    monkeypatch.setattr("muvluv_assist.daily.runner.ExtracurricularRunner", HeadlessExtra)
    monkeypatch.setattr("muvluv_assist.daily.runner.ExercisesRunner", HeadlessEx)
    logger2 = AssistLogger(tmp_path / "logs_headless")
    try:
        runner2 = DailyRoutineRunner(
            cfg,
            FakeWindowController([_make_outside_frame("Home")]),
            RecordingInput(),
            ocr_engine,
            logger2,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        summary2 = runner2.run()
        assert runner2.stopped is False
        assert summary2["cancelled"] is False
        assert summary2["phases"] == ["extracurricular", "exercises"]

        # Capture + UI both unavailable must NOT advance blindly; aborts after bounded wait polls
        runner3 = DailyRoutineRunner(
            cfg,
            FakeWindowController([]),
            RecordingInput(),
            ocr_engine,
            logger2,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        summary3 = runner3.run()
        assert runner3.stopped is True
        assert summary3["cancelled"] is True
        assert summary3["phases"] == ["extracurricular"]
    finally:
        logger2.close()


def test_daily_routine_optional_main_quest_phase_and_cancellation(
    tmp_path: Path, ocr_engine: OcrEngine, monkeypatch
):
    call_order: list[str] = []

    class FakeEx:
        def __init__(self, *args, **kwargs):
            self.stopped = False

        def run(self, *, max_steps=None):
            call_order.append("exercises")
            self.stopped = True
            return 1

    class FakeMQ:
        def __init__(self, *args, **kwargs):
            self.stopped = False

        def run(self, *, max_steps=None):
            call_order.append("main_quest")
            self.stopped = True
            return 2

    class FakeMaze:
        def __init__(self, *args, **kwargs):
            self.stopped = False

        def run_loop(self, max_steps=None):
            call_order.append("maze_dive")
            return 1

    monkeypatch.setattr("muvluv_assist.daily.runner.ExercisesRunner", FakeEx)
    monkeypatch.setattr("muvluv_assist.daily.runner.MainQuestRunner", FakeMQ)
    monkeypatch.setattr("muvluv_assist.daily.runner.MazeRunner", FakeMaze)

    # 1. Opt-in disabled (default) -> MainQuest skipped
    cfg_off = AppConfig(
        daily=DailyRoutineConfig(
            run_extracurricular=False,
            run_idle_mining=False,
            run_simulation=False,
            run_exercises=True,
            run_main_quest=False,
            run_maze_dive=True,
        )
    )
    logger_off = AssistLogger(tmp_path / "logs_mq_off")
    try:
        r_off = DailyRoutineRunner(
            cfg_off,
            FakeWindowController([_make_outside_frame("Home")]),
            RecordingInput(),
            ocr_engine,
            logger_off,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        s_off = r_off.run()
        assert call_order == ["exercises", "maze_dive"]
        assert s_off["phases"] == ["exercises", "maze_dive"]
        assert "main_quest" not in s_off
    finally:
        logger_off.close()

    # 2. Opt-in enabled -> runs after exercises, before maze_dive
    call_order.clear()
    cfg_on = AppConfig(
        daily=DailyRoutineConfig(
            run_extracurricular=False,
            run_idle_mining=False,
            run_simulation=False,
            run_exercises=True,
            run_main_quest=True,
            run_maze_dive=True,
        )
    )
    logger_on = AssistLogger(tmp_path / "logs_mq_on")
    try:
        r_on = DailyRoutineRunner(
            cfg_on,
            FakeWindowController([_make_outside_frame("Home")]),
            RecordingInput(),
            ocr_engine,
            logger_on,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        s_on = r_on.run()
        assert call_order == ["exercises", "main_quest", "maze_dive"]
        assert s_on["phases"] == ["exercises", "main_quest", "maze_dive"]
        assert s_on["main_quest"] == 2
        assert s_on["cancelled"] is False
    finally:
        logger_on.close()

    # 3. Cancellation during MainQuest halts MazeDive
    call_order.clear()
    runner_ref: list[DailyRoutineRunner] = []

    class CancelMQ:
        def __init__(self, *args, **kwargs):
            self.stopped = False

        def run(self, *, max_steps=None):
            call_order.append("main_quest")
            runner_ref[0].request_stop()
            return 0

    class ShouldNotRunMaze:
        def __init__(self, *args, **kwargs):
            raise AssertionError("MazeRunner must not launch after MainQuest cancel")

    monkeypatch.setattr("muvluv_assist.daily.runner.MainQuestRunner", CancelMQ)
    monkeypatch.setattr("muvluv_assist.daily.runner.MazeRunner", ShouldNotRunMaze)

    logger_cancel = AssistLogger(tmp_path / "logs_mq_cancel")
    try:
        r_cancel = DailyRoutineRunner(
            cfg_on,
            FakeWindowController([_make_outside_frame("Home")]),
            RecordingInput(),
            ocr_engine,
            logger_cancel,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        runner_ref.append(r_cancel)
        s_cancel = r_cancel.run()
        assert call_order == ["exercises", "main_quest"]
        assert s_cancel["cancelled"] is True
        assert s_cancel["phases"] == ["exercises"]
    finally:
        logger_cancel.close()


def test_daily_routine_missing_window_wait_budget_and_subrunner_abort(
    tmp_path: Path, ocr_engine: OcrEngine, monkeypatch
):
    # 1. Missing window (find_window() -> None) aborts safely after max_wait_polls without returning True
    class _MissingWindowCtrl:
        def __init__(self, recover_after: int | None = None) -> None:
            self.calls = 0
            self.recover_after = recover_after
            self.delegate = FakeWindowController([_make_outside_frame("Home")])

        def find_window(self):
            self.calls += 1
            if self.recover_after is not None and self.calls > self.recover_after:
                return self.delegate.find_window()
            return None

        def capture_rgb(self, hwnd: int):
            return self.delegate.capture_rgb(hwnd)

    logger = AssistLogger(tmp_path / "logs_missing_win")
    try:
        cfg = AppConfig(window=WindowConfig(screenshot_interval_sec=0.0))
        miss_ctrl = _MissingWindowCtrl(recover_after=None)
        r_miss = DailyRoutineRunner(
            cfg,
            miss_ctrl,  # type: ignore[arg-type]
            RecordingInput(),
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        assert r_miss._navigate_between_phases(frozenset({"Home"}), max_wait_polls=5) is False
        assert r_miss.stopped is True
        assert miss_ctrl.calls == 5

        # Recovers if window returns before max_wait_polls
        rec_ctrl = _MissingWindowCtrl(recover_after=3)
        r_rec = DailyRoutineRunner(
            cfg,
            rec_ctrl,  # type: ignore[arg-type]
            RecordingInput(),
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        assert r_rec._navigate_between_phases(frozenset({"Home"}), max_wait_polls=5) is True
        assert r_rec.stopped is False

        # 2. NavStatus.WAIT (in_transition) does NOT burn max_steps=2 action budget
        trans_polls = {"n": 0}
        home_ui = {
            "ok": True,
            "nav": {"in_transition": False, "active_node": "Home", "ui_stack": [], "window_stack": []},
            "buttons": [
                {
                    "name": "QuestButton",
                    "path": "FooterUi/FooterFrame/QuestButtonContainer/QuestButton",
                    "text": "Quest",
                    "x": 1147,
                    "y": 946,
                    "interactable": True,
                }
            ],
        }
        quest_ui = {
            "ok": True,
            "nav": {"in_transition": False, "active_node": "GameUi/QuestTop", "ui_stack": [], "window_stack": []},
            "buttons": [],
        }

        class _SlowTransitionInput(RecordingInput):
            def __init__(self) -> None:
                self.arrived = False
                super().__init__(on_click=lambda _xy: self._on_click())

            def _on_click(self) -> None:
                self.arrived = True

            def get_ui(self) -> dict[str, Any]:
                trans_polls["n"] += 1
                if trans_polls["n"] <= 15:
                    return {
                        "ok": True,
                        "nav": {"in_transition": True, "active_node": "", "ui_stack": [], "window_stack": []},
                        "buttons": [],
                    }
                return quest_ui if self.arrived else home_ui

        r_wait = DailyRoutineRunner(
            cfg,
            FakeWindowController([_make_outside_frame("Home")]),
            _SlowTransitionInput(),
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        assert r_wait._navigate_between_phases(frozenset({"QuestTop"}), max_steps=2, max_wait_polls=30) is True

        # 3. Sub-runner abort (aborted=True) does NOT mark phase completed and halts later phases
        class AbortingSim:
            def __init__(self, *args, **kwargs):
                self.stopped = True
                self.aborted = True

            def run(self, *, max_steps=None):
                return 0

        class NeverEx:
            def __init__(self, *args, **kwargs):
                raise AssertionError("Exercises must not run after Simulation aborted")

        monkeypatch.setattr("muvluv_assist.daily.runner.SimulationRunner", AbortingSim)
        monkeypatch.setattr("muvluv_assist.daily.runner.ExercisesRunner", NeverEx)
        cfg_abort = AppConfig(
            daily=DailyRoutineConfig(
                run_extracurricular=False,
                run_idle_mining=False,
                run_simulation=True,
                run_exercises=True,
                run_maze_dive=False,
            )
        )
        r_abort = DailyRoutineRunner(
            cfg_abort,
            FakeWindowController([_make_outside_frame("Home")]),
            RecordingInput(),
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        s_abort = r_abort.run()
        assert s_abort["cancelled"] is True
        assert s_abort["phases"] == []
    finally:
        logger.close()


