"""Tests for Exercises (SchoolTacticalExercise) runner."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont
import pytest

from muvluv_assist.config import AppConfig, CombatConfig, ExercisesConfig, RunnerConfig, WindowConfig
from muvluv_assist.exercises.runner import ExercisesRunner
from muvluv_assist.logging_setup import AssistLogger
from muvluv_assist.maze.runner import _NEXT_CTA_PT
from muvluv_assist.maze.states import ScreenState
from muvluv_assist.vision.ocr import OcrEngine
from muvluv_assist.vision.roi import (
    CANONICAL_SIZE,
    COMBAT_SKIP_BOX,
    SIM_PREP_AUTO_PT,
    SIM_PREP_DEPLOY_PT,
)
from tests.test_runner import FakeWindowController, RecordingInput


@pytest.fixture(scope="module")
def ocr_engine() -> OcrEngine:
    return OcrEngine()


class ScriptedBridgeInput(RecordingInput):
    """RecordingInput with scripted `/state`, `/ui`, and `/battle/skip` responses."""

    def __init__(
        self,
        *,
        on_click=None,
        state_fn=None,
        ui_fn=None,
        skip_fn=None,
    ) -> None:
        super().__init__(on_click=on_click)
        self._state_fn = state_fn
        self._ui_fn = ui_fn
        self._skip_fn = skip_fn
        self.skip_calls: int = 0

    def get_state(self) -> dict[str, Any] | None:
        return self._state_fn() if self._state_fn is not None else None

    def get_ui(self) -> dict[str, Any] | None:
        return self._ui_fn() if self._ui_fn is not None else None

    def trigger_battle_skip(self) -> dict[str, Any]:
        self.skip_calls += 1
        if self._skip_fn is not None:
            return self._skip_fn()
        return {"ok": True, "skipped": True}


def _make_outside_frame(badge_text: str) -> Image.Image:
    img = Image.new("RGB", CANONICAL_SIZE, (22, 46, 98))
    draw = ImageDraw.Draw(img)
    font_lg = ImageFont.load_default(size=44)
    draw.rectangle((130, 18, 445, 84), fill=(245, 248, 252))
    draw.text((150, 28), badge_text, fill=(30, 40, 60), font=font_lg)
    draw.rectangle((400, 220, 1520, 760), fill=(240, 244, 250))
    return img


def _make_exercises_frame(
    attempts_text: str | None = None,
    *,
    disabled_btn: bool = False,
    difficulty_text: str | None = None,
) -> Image.Image:
    img = Image.new("RGB", CANONICAL_SIZE, (22, 46, 98))
    draw = ImageDraw.Draw(img)
    font_md = ImageFont.load_default(size=32)
    font_lg = ImageFont.load_default(size=44)
    font_sm = ImageFont.load_default(size=24)
    draw.rectangle((130, 18, 445, 84), fill=(245, 248, 252))
    draw.text((140, 32), "Tactical Exercises", fill=(30, 40, 60), font=font_md)
    draw.rectangle((180, 260, 1720, 820), fill=(240, 244, 250))
    if difficulty_text:
        draw.rectangle((1180, 140, 1780, 320), fill=(245, 248, 252))
        draw.text((1260, 200), difficulty_text, fill=(25, 35, 55), font=font_lg)
    btn_fill = (80, 40, 50) if disabled_btn else (245, 70, 145)
    draw.rectangle((1545, 785, 1840, 875), fill=btn_fill)
    draw.text((1640, 810), "Ready", fill=(255, 255, 255), font=font_lg)
    if attempts_text:
        draw.rectangle((1585, 855, 1895, 898), fill=(245, 248, 252))
        draw.text((1600, 862), attempts_text, fill=(25, 35, 55), font=font_sm)
    return img


def _make_quest_prep_frame(modal: str | None = None, *, deploy_pink: bool = False) -> Image.Image:
    img = Image.new("RGB", CANONICAL_SIZE, (22, 46, 98))
    draw = ImageDraw.Draw(img)
    font_md = ImageFont.load_default(size=32)
    draw.rectangle((130, 18, 445, 84), fill=(245, 248, 252))
    draw.text((140, 32), "Quest Preparation", fill=(30, 40, 60), font=font_md)
    draw.rectangle((400, 220, 1520, 760), fill=(245, 248, 252))
    if deploy_pink:
        draw.rectangle((1585, 895, 1895, 985), fill=(245, 70, 145))
    if modal == "auto_form":
        draw.rectangle((540, 320, 1380, 390), fill=(245, 248, 252))
        draw.text((640, 338), "Select auto-formation type", fill=(25, 35, 55), font=font_md)
        # Checked Equip Memory checkbox (dark checkmark inside white box)
        draw.rectangle((695, 659, 725, 691), fill=(245, 248, 252))
        draw.line((700, 675, 710, 685, 722, 664), fill=(90, 110, 130), width=4)
    return img


def _make_combat_frame() -> Image.Image:
    img = Image.new("RGB", CANONICAL_SIZE, (22, 46, 98))
    draw = ImageDraw.Draw(img)
    font_md = ImageFont.load_default(size=32)
    draw.rectangle((400, 220, 1520, 760), fill=(240, 244, 250))
    draw.rectangle((1715, 65, 1890, 128), fill=(40, 180, 225))
    draw.text((1760, 78), "SKIP", fill=(255, 255, 255), font=font_md)
    return img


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


def _home_ui() -> dict[str, Any]:
    return {
        "ok": True,
        "active_screen": "Home",
        "buttons": [
            {
                "name": "QuestButton",
                "path": "FooterUi/FooterFrame/QuestButtonContainer/QuestButton",
                "text": "Quest",
                "x": 1150,
                "y": 950,
                "interactable": True,
            },
        ],
    }


def _quest_ui() -> dict[str, Any]:
    return {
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
        ],
    }


def _exercises_ui() -> dict[str, Any]:
    return {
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
            },
            {
                "name": "RightArrow",
                "path": "Center/MiddleRight/Container/RightArrow",
                "text": "",
                "x": 1815,
                "y": 650,
                "interactable": True,
            },
        ],
    }


def _quest_prep_ui() -> dict[str, Any]:
    return {
        "ok": True,
        "active_screen": "QuestPreparation",
        "buttons": [
            {
                "name": "AutoPartyButton",
                "path": "Footer/AutoPartyButton",
                "text": "Auto",
                "x": 1735,
                "y": 830,
                "interactable": True,
            },
            {
                "name": "Sortie Scale Button",
                "path": "Footer/Sortie Scale Button",
                "text": "Deploy",
                "x": 1735,
                "y": 938,
                "interactable": True,
            },
        ],
    }


def _auto_party_ui() -> dict[str, Any]:
    return {
        "ok": True,
        "active_screen": "QuestPreparation",
        "buttons": [
            {
                "name": "Scale Button",
                "path": "AutoPartyWindow/IconContainer/Image (1)/Scale Button",
                "text": "Attack",
                "x": 755,
                "y": 500,
                "interactable": True,
            },
            {
                "name": "Scale Button",
                "path": "AutoPartyWindow/IconContainer/Image (2)/Scale Button",
                "text": "Defense",
                "x": 965,
                "y": 500,
                "interactable": True,
            },
            {
                "name": "Scale Button",
                "path": "AutoPartyWindow/IconContainer/Image (3)/Scale Button",
                "text": "Balance",
                "x": 1175,
                "y": 500,
                "interactable": True,
            },
            {
                "name": "CheckBoxButton",
                "path": "AutoPartyWindow/CheckBoxButton",
                "text": "",
                "x": 712,
                "y": 676,
                "interactable": True,
            },
            {
                "name": "Cancel Button Variant",
                "path": "AutoPartyWindow/Cancel Button Variant",
                "text": "Cancel",
                "x": 960,
                "y": 745,
                "interactable": True,
            },
        ],
    }


def _combat_ui() -> dict[str, Any]:
    return {
        "ok": True,
        "active_screen": "Battle",
        "buttons": [
            {
                "name": "Skip Button",
                "path": "Navigation HUD/Skip Button",
                "text": "SKIP",
                "x": 1802,
                "y": 96,
                "interactable": True,
            },
        ],
    }


def _result_ui() -> dict[str, Any]:
    return {
        "ok": True,
        "active_screen": "Result",
        "buttons": [
            {
                "name": "Next Button",
                "path": "Result Navigation/Next Button",
                "text": "Next",
                "x": 1725,
                "y": 932,
                "interactable": True,
            },
            {
                "name": "Home Button",
                "path": "Result Navigation/Home Button",
                "text": "Home",
                "x": 240,
                "y": 945,
                "interactable": True,
            },
        ],
    }


def test_exercises_full_loop_direct_bridge_skip_and_memorydb_zero_stop(
    tmp_path: Path, ocr_engine: OcrEngine
):
    frames = [
        _make_outside_frame("Home"),
        _make_outside_frame("Quest"),
        _make_exercises_frame(),
        _make_quest_prep_frame(deploy_pink=True),
        _make_quest_prep_frame("auto_form"),
        _make_quest_prep_frame(deploy_pink=True),
        _make_combat_frame(),
        _make_combat_frame(),
        _make_victory_frame(),
        _make_exercises_frame(),
    ]
    uis = [
        _home_ui(),
        _quest_ui(),
        _exercises_ui(),
        _quest_prep_ui(),
        _auto_party_ui(),
        _quest_prep_ui(),
        _combat_ui(),
        _combat_ui(),
        _result_ui(),
        _exercises_ui(),
    ]
    # First combat step: bridge skip succeeds; second combat step: bridge skip returns False -> fallback UI Skip
    skip_results = [{"ok": True, "skipped": True}, {"ok": False, "skipped": False}]
    win_ctrl = FakeWindowController(frames)

    def _state_fn() -> dict[str, Any]:
        # Step index >= 9 is post-VICTORY return to EXERCISES with 0 attempts left
        attempts = 0 if win_ctrl.idx >= 9 else 1
        return {
            "ok": True,
            "in_battle": win_ctrl.idx in (6, 7),
            "exercises": {
                "active_tactic_id": 101,
                "attempts_left": attempts,
                "daily_try_limit": 2,
                "best_damage": 125000,
                "best_damage_pct": 85.5,
                "first_difficult_sequence": 1,
            },
        }

    def _skip_fn() -> dict[str, Any]:
        res = skip_results.pop(0)
        if res.get("skipped"):
            win_ctrl.advance()
        return res

    input_ctrl = ScriptedBridgeInput(
        on_click=lambda _xy: win_ctrl.advance(),
        state_fn=_state_fn,
        ui_fn=lambda: uis[win_ctrl.idx],
        skip_fn=_skip_fn,
    )
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0, bypass_skip_lock=True, min_battle_interval_sec=0.0),
        combat=CombatConfig(skip_retry_sec=0.0),
        exercises=ExercisesConfig(auto_formation="balance", stop_on_zero_attempts=True),
    )
    now_t = [100.0]

    def _mono() -> float:
        now_t[0] += 1.0
        return now_t[0]

    logger = AssistLogger(tmp_path / "logs")
    try:
        runner = ExercisesRunner(
            cfg,
            win_ctrl,
            input_ctrl,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
            monotonic_fn=_mono,
        )
        completed = runner.run(max_steps=20)
        assert completed == 1
        assert runner.completed_runs == 1
        assert runner.stopped is True
        assert input_ctrl.skip_calls == 2
        assert input_ctrl.canonical_points == [
            (1150, 950),  # Home -> Quest tab
            (1480, 605),  # Quest -> TacticExercises
            (1700, 835),  # Exercises -> Ready
            (1735, 830),  # QuestPrep -> Auto
            (1175, 500),  # AutoPartyWindow -> Balance
            (1735, 938),  # QuestPrep -> Deploy
            (1802, 96),   # Combat -> fallback UI Skip
            (1725, 932),  # Victory -> Next
        ]
        log_text = (tmp_path / "logs" / "status.log").read_text(encoding="utf-8")
        assert "[MemoryDB]" in log_text
        assert "[UI]" in log_text
        assert "skipped via Direct Bridge" in log_text
        assert "0 attempts left -> stopping cleanly" in log_text
    finally:
        logger.close()


def test_exercises_defeat_retry_policy_and_auto_formation_equip_memory(
    tmp_path: Path, ocr_engine: OcrEngine
):
    frames = [
        _make_quest_prep_frame(deploy_pink=True),
        _make_quest_prep_frame("auto_form"),
        _make_quest_prep_frame("auto_form"),
        _make_quest_prep_frame(deploy_pink=True),
        _make_defeat_frame(),
        _make_defeat_frame(),
    ]
    uis = [
        _quest_prep_ui(),
        _auto_party_ui(),
        _auto_party_ui(),
        _quest_prep_ui(),
        _result_ui(),
        _result_ui(),
    ]
    win_ctrl = FakeWindowController(frames)
    input_ctrl = ScriptedBridgeInput(
        on_click=lambda _xy: win_ctrl.advance(),
        state_fn=lambda: {"ok": True, "exercises": {"attempts_left": 1}},
        ui_fn=lambda: uis[win_ctrl.idx],
    )
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0, min_battle_interval_sec=0.0),
        exercises=ExercisesConfig(
            max_defeat_retries=1,
            auto_formation="attack",
            equip_memory=False,
        ),
    )
    logger = AssistLogger(tmp_path / "logs")
    try:
        runner = ExercisesRunner(
            cfg,
            win_ctrl,
            input_ctrl,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        assert runner.step_once() == "Quest Prep -> Auto"
        assert runner.step_once() == "Auto-formation -> toggle Equip Memory"
        # Next auto_form frame still has checkbox visually checked in mock; verify attack click after if unchecked
        # Simulate unchecked frame for the 3rd frame by clearing checkbox pixels
        frames[2] = _make_quest_prep_frame("auto_form")
        draw = ImageDraw.Draw(frames[2])
        draw.rectangle((695, 659, 725, 691), fill=(245, 248, 252))
        assert runner.step_once() == "Auto-formation -> attack"
        assert runner.step_once() == "Quest Prep -> Deploy"
        assert runner.step_once() == "Defeat -> retry"
        assert runner.stopped is False
        assert runner.step_once() == "STOP"
        assert runner.stopped is True
        assert input_ctrl.canonical_points == [
            (1735, 830),  # Auto
            (712, 676),   # Equip Memory checkbox
            (755, 500),   # Attack
            (1735, 938),  # Deploy
            (1725, 932),  # Defeat 1 -> Next
            (240, 945),   # Defeat 2 -> Result Home
        ]
    finally:
        logger.close()


def test_exercises_ocr_fallback_when_memorydb_attempts_absent(
    tmp_path: Path, ocr_engine: OcrEngine
):
    # Case 1: attempts_left absent, OCR reads "0 attempts left" -> stops cleanly with [OCR]
    frames_zero = [_make_exercises_frame("0 attempts left", disabled_btn=True)]
    win_zero = FakeWindowController(frames_zero)
    input_zero = ScriptedBridgeInput(
        on_click=lambda _xy: win_zero.advance(),
        state_fn=lambda: {"ok": True},  # no "exercises" key
        ui_fn=lambda: {"ok": False},    # UI unavailable -> must keep _tick_ui_match=None
    )
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        exercises=ExercisesConfig(stop_on_zero_attempts=True),
    )
    logger1 = AssistLogger(tmp_path / "logs1")
    try:
        runner1 = ExercisesRunner(
            cfg,
            win_zero,
            input_zero,
            ocr_engine,
            logger1,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        assert runner1.step_once() == "STOP"
        assert runner1.stopped is True
        assert runner1._tick_ui_match is None
        assert input_zero.canonical_points == []
        log_text = (tmp_path / "logs1" / "status.log").read_text(encoding="utf-8")
        assert "[OCR]" in log_text
    finally:
        logger1.close()

    # Case 2: attempts_left absent, OCR reads "1 attempt left" and button is pink -> clicks canonical Ready
    frames_one = [_make_exercises_frame("1 attempt left", disabled_btn=False)]
    win_one = FakeWindowController(frames_one)
    input_one = ScriptedBridgeInput(
        on_click=lambda _xy: win_one.advance(),
        state_fn=lambda: {"ok": True, "exercises": {"attempts_left": None}},
        ui_fn=lambda: None,
    )
    logger2 = AssistLogger(tmp_path / "logs2")
    try:
        runner2 = ExercisesRunner(
            cfg,
            win_one,
            input_one,
            ocr_engine,
            logger2,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        assert runner2.step_once() == "Exercises -> Ready"
        assert runner2.stopped is False
        assert input_one.canonical_points == [(1693, 831)]
    finally:
        logger2.close()


def test_exercises_canonical_fallbacks_and_max_runs(
    tmp_path: Path, ocr_engine: OcrEngine
):
    frames = [
        _make_outside_frame("Home"),
        _make_outside_frame("Quest"),
        _make_exercises_frame("1 attempt left"),
        _make_quest_prep_frame(deploy_pink=True),
        _make_combat_frame(),
        _make_victory_frame(),
    ]
    win_ctrl = FakeWindowController(frames)
    input_ctrl = RecordingInput(on_click=lambda _xy: win_ctrl.advance())
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0, min_battle_interval_sec=0.0),
        runner=RunnerConfig(max_runs=1),
        exercises=ExercisesConfig(auto_formation="none"),
    )
    logger = AssistLogger(tmp_path / "logs")
    try:
        runner = ExercisesRunner(
            cfg,
            win_ctrl,
            input_ctrl,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        completed = runner.run(max_steps=10)
        assert completed == 1
        assert runner.stopped is True
        assert input_ctrl.canonical_points == [
            (1147, 946),           # Quest tab fallback
            (1477, 602),           # TacticExercises fallback
            (1693, 831),           # Exercises Ready fallback
            SIM_PREP_DEPLOY_PT,    # Deploy fallback
            COMBAT_SKIP_BOX.center,# Skip fallback
            _NEXT_CTA_PT,          # Next fallback
        ]
    finally:
        logger.close()


def test_exercises_auto_skip_false_promo_hotkeys_and_stall_timeout(
    tmp_path: Path, ocr_engine: OcrEngine
):
    promo_img = Image.new("RGB", CANONICAL_SIZE, (22, 46, 98))
    draw = ImageDraw.Draw(promo_img)
    font_lg = ImageFont.load_default(size=44)
    draw.rectangle((620, 180, 1300, 265), fill=(245, 248, 252))
    draw.text((820, 200), "LEVEL UP", fill=(245, 70, 145), font=font_lg)
    draw.rectangle((620, 320, 1300, 620), fill=(240, 244, 250))

    unknown_img = Image.new("RGB", CANONICAL_SIZE, (22, 46, 98))
    draw_u = ImageDraw.Draw(unknown_img)
    draw_u.rectangle((400, 220, 1520, 760), fill=(240, 244, 250))

    frames = [promo_img, _make_combat_frame(), unknown_img]
    win_ctrl = FakeWindowController(frames)
    input_ctrl = RecordingInput(on_click=lambda _xy: win_ctrl.advance())
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        runner=RunnerConfig(stall_timeout_sec=5.0, pause_hotkey="F8", stop_hotkey="F9"),
        exercises=ExercisesConfig(auto_skip=False),
    )

    pressed_keys: set[int] = set()
    now_t = [0.0]
    logger = AssistLogger(tmp_path / "logs")
    try:
        runner = ExercisesRunner(
            cfg,
            win_ctrl,
            input_ctrl,
            ocr_engine,
            logger,
            hotkey_checker=lambda vk: vk in pressed_keys,
            sleep_fn=lambda _s: None,
            monotonic_fn=lambda: now_t[0],
        )
        # Promo dismissed
        assert runner.step_once() == "Promo -> dismiss"
        # Combat with auto_skip=False waits without clicking skip
        assert runner.step_once() == "WAIT"
        assert input_ctrl.canonical_points == [(960, 900)]

        # Pause and resume via F8 (0x77) (edge-triggered: release for 1 poll before re-pressing)
        pressed_keys.add(0x77)
        assert runner.step_once() == "PAUSED"
        assert runner.paused is True
        pressed_keys.clear()
        assert runner.step_once() == "PAUSED"
        pressed_keys.add(0x77)
        win_ctrl.idx = 2  # advance to UNKNOWN frame
        now_t[0] = 10.0
        assert runner.step_once() == "WAIT"  # starts stall timer at t=10.0
        assert runner.paused is False
        pressed_keys.clear()

        now_t[0] = 16.0  # exceeds stall_timeout_sec=5.0
        assert runner.step_once() == "STOP"
        assert runner.stopped is True
        assert list((tmp_path / "logs" / "stalls").glob("*_exercises_stall_unknown.png"))
    finally:
        logger.close()


def test_exercises_battle_pacing_and_stop_hotkey(
    tmp_path: Path, ocr_engine: OcrEngine
):
    frames = [
        _make_quest_prep_frame(deploy_pink=True),
        _make_victory_frame(),
        _make_quest_prep_frame(deploy_pink=True),
    ]
    win_ctrl = FakeWindowController(frames)
    input_ctrl = RecordingInput(on_click=lambda _xy: win_ctrl.advance())
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0, min_battle_interval_sec=5.0),
        exercises=ExercisesConfig(auto_formation="none"),
    )
    sleeps: list[float] = []
    now_t = [100.0]
    pressed_keys: set[int] = set()

    logger = AssistLogger(tmp_path / "logs")
    try:
        runner = ExercisesRunner(
            cfg,
            win_ctrl,
            input_ctrl,
            ocr_engine,
            logger,
            hotkey_checker=lambda vk: vk in pressed_keys,
            sleep_fn=sleeps.append,
            monotonic_fn=lambda: now_t[0],
        )
        assert runner.step_once() == "Quest Prep -> Deploy"
        assert runner.step_once() == "Victory -> Next"
        now_t[0] = 102.0  # 2s since Victory -> should sleep 3.0s before Deploy
        assert runner.step_once() == "Quest Prep -> Deploy"
        assert sleeps == [3.0]

        pressed_keys.add(0x78)  # F9 stop hotkey
        assert runner.step_once() == "STOP"
        assert runner.stopped is True
    finally:
        logger.close()


def test_exercises_difficulty_cycling_and_bounded_retries(
    tmp_path: Path, ocr_engine: OcrEngine
):
    frames = [
        _make_exercises_frame("1 attempt left", difficulty_text="Normal"),
        _make_exercises_frame("1 attempt left", difficulty_text="Hard"),
        _make_exercises_frame("1 attempt left", difficulty_text="Legend"),
    ]
    uis = [_exercises_ui(), _exercises_ui(), _exercises_ui()]
    win_ctrl = FakeWindowController(frames)
    inp = ScriptedBridgeInput(
        on_click=lambda _xy: win_ctrl.advance(),
        state_fn=lambda: {"ok": True, "exercises": {"attempts_left": 1}},
        ui_fn=lambda: uis[win_ctrl.idx],
    )
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        exercises=ExercisesConfig(difficulty="legend"),
    )
    logger = AssistLogger(tmp_path / "logs_diff")
    try:
        runner = ExercisesRunner(
            cfg,
            win_ctrl,
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        assert "cycle difficulty" in runner.step_once().lower()
        assert "cycle difficulty" in runner.step_once().lower()
        assert runner.step_once() == "Exercises -> Ready"
        assert inp.canonical_points == [
            (1815, 650),  # exercises_right_arrow (Normal -> Hard)
            (1815, 650),  # exercises_right_arrow (Hard -> Legend)
            (1700, 835),  # Ready
        ]
    finally:
        logger.close()

    # Bounded retries (max 5 right-arrow clicks) when target difficulty never matches, using fallback coords
    frames2 = [_make_exercises_frame("1 attempt left", difficulty_text="Normal")] * 7
    win2 = FakeWindowController(frames2)
    inp2 = RecordingInput(on_click=lambda _xy: win2.advance())
    cfg2 = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        exercises=ExercisesConfig(difficulty="endless"),
    )
    logger2 = AssistLogger(tmp_path / "logs_diff_cap")
    try:
        runner2 = ExercisesRunner(
            cfg2,
            win2,
            inp2,
            ocr_engine,
            logger2,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        for _ in range(5):
            assert "cycle difficulty" in runner2.step_once().lower()
        assert runner2.step_once() == "Exercises -> Ready"
        assert inp2.canonical_points == [(1810, 651)] * 5 + [(1693, 831)]
    finally:
        logger2.close()


def test_exercises_victory_cooldown_does_not_double_increment_or_exit_early(
    tmp_path: Path, ocr_engine: OcrEngine
):
    class CooldownOnceInput(RecordingInput):
        def __init__(self, win_ctrl: FakeWindowController) -> None:
            self.allow_click = False
            self.win_ctrl = win_ctrl
            super().__init__(on_click=lambda _xy: win_ctrl.advance())

        def click_client(
            self,
            hwnd: int,
            canonical_xy: tuple[int, int],
            client_size: tuple[int, int],
        ) -> bool:
            if not self.allow_click:
                return False
            return super().click_client(hwnd, canonical_xy, client_size)

    win_ctrl = FakeWindowController([_make_victory_frame(), _make_victory_frame()])
    inp = CooldownOnceInput(win_ctrl)
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        runner=RunnerConfig(max_runs=1),
    )
    logger = AssistLogger(tmp_path / "logs_cooldown")
    try:
        runner = ExercisesRunner(
            cfg,
            win_ctrl,
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        assert runner.step_once() == "WAIT"
        assert runner.completed_runs == 0
        assert runner.run_num == 1
        assert runner.stopped is False

        inp.allow_click = True
        assert runner.step_once() == "Victory -> Next"
        assert runner.completed_runs == 1
        assert runner.run_num == 2
        assert runner.stopped is True
        assert inp.canonical_points == [_NEXT_CTA_PT]
    finally:
        logger.close()


def test_exercises_memory_db_ready_false_falls_back_to_ocr(
    tmp_path: Path, ocr_engine: OcrEngine
):
    win_ctrl = FakeWindowController([_make_exercises_frame("1 attempt left", disabled_btn=False)])
    inp = ScriptedBridgeInput(
        on_click=lambda _xy: win_ctrl.advance(),
        state_fn=lambda: {
            "ok": True,
            "memory_db_ready": False,
            "exercises": {"attempts_left": 0},
        },
        ui_fn=lambda: _exercises_ui(),
    )
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        exercises=ExercisesConfig(stop_on_zero_attempts=True),
    )
    logger = AssistLogger(tmp_path / "logs_ex_not_ready")
    try:
        runner = ExercisesRunner(
            cfg,
            win_ctrl,
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        assert runner._exercises_state() is None
        assert runner.step_once() == "Exercises -> Ready"
        assert runner.stopped is False
        assert inp.canonical_points == [(1700, 835)]
    finally:
        logger.close()


def test_exercises_victory_with_coexisting_skip_button_and_in_battle_not_hijacked(
    tmp_path: Path, ocr_engine: OcrEngine
):
    result_with_skip = {
        "ok": True,
        "active_screen": "Result",
        "buttons": _result_ui()["buttons"]
        + [
            {
                "name": "Skip Button",
                "path": "Safe Area/Right Top Anchor/Navigation Hud/Skip Button",
                "text": "SKIP",
                "x": 1802,
                "y": 96,
                "interactable": True,
            },
        ],
    }
    win_ctrl = FakeWindowController([_make_victory_frame()])
    inp = ScriptedBridgeInput(
        on_click=lambda _xy: win_ctrl.advance(),
        state_fn=lambda: {"ok": True, "in_battle": True, "exercises": {"attempts_left": 1}},
        ui_fn=lambda: result_with_skip,
    )
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        runner=RunnerConfig(max_runs=1),
    )
    logger = AssistLogger(tmp_path / "logs_victory_skip")
    try:
        runner = ExercisesRunner(
            cfg,
            win_ctrl,
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        assert runner.step_once() == "Victory -> Next"
        assert runner.completed_runs == 1
        assert inp.canonical_points == [(1725, 932)]
    finally:
        logger.close()


def _exercises_defeat_ui() -> dict[str, Any]:
    return {
        "ok": True,
        "active_screen": "Battle",
        "has_result_nav": True,
        "buttons": [
            {
                "name": "Replay Button",
                "path": "Safe Area/Center Anchor/Result Navigation/Replay Button",
                "text": "Retry",
                "x": 1725,
                "y": 938,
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


@pytest.mark.parametrize("max_defeat_retries", [0, 1, 2])
def test_exercises_defeat_retry_counts(
    tmp_path: Path, ocr_engine: OcrEngine, max_defeat_retries: int
):
    frames = [_make_defeat_frame() for _ in range(max_defeat_retries + 2)]
    win_ctrl = FakeWindowController(frames)
    stopped_on_click: list[bool] = []
    runner_ref: list[ExercisesRunner] = []

    def _on_click(_xy: tuple[int, int]) -> None:
        if runner_ref:
            stopped_on_click.append(runner_ref[0].stopped)
        win_ctrl.advance()

    inp = ScriptedBridgeInput(
        on_click=_on_click,
        state_fn=lambda: {
            "ok": True,
            "in_battle": False,
            "last_battle_outcome": "Defeat",
            "exercises": {"attempts_left": 1},
        },
        ui_fn=_exercises_defeat_ui,
    )
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        exercises=ExercisesConfig(max_defeat_retries=max_defeat_retries),
    )
    logger = AssistLogger(tmp_path / f"logs_defeat_{max_defeat_retries}")
    try:
        runner = ExercisesRunner(
            cfg,
            win_ctrl,
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        runner_ref.append(runner)

        for _ in range(max_defeat_retries):
            assert runner.step_once() == "Defeat -> retry"
            assert runner.stopped is False

        assert runner.step_once() == "STOP"
        assert runner.stopped is True
        assert inp.canonical_points == [(1725, 938)] * max_defeat_retries + [(238, 943)]
        assert stopped_on_click == [False] * (max_defeat_retries + 1)
    finally:
        logger.close()


def test_exercises_finish_screen_clicks_next_and_completes_run(
    tmp_path: Path, ocr_engine: OcrEngine
):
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
    frames = [_make_victory_frame(), _make_exercises_frame()]
    uis = [finish_ui, _exercises_ui()]
    win_ctrl = FakeWindowController(frames)

    def _state_fn() -> dict[str, Any]:
        if win_ctrl.idx == 0:
            return {
                "ok": True,
                "in_battle": False,
                "last_battle_type": "ScoreAttack",
                "exercises": {"attempts_left": 1},
            }
        return {
            "ok": True,
            "in_battle": False,
            "exercises": {"attempts_left": 0},
        }

    inp = ScriptedBridgeInput(
        on_click=lambda _xy: win_ctrl.advance(),
        state_fn=_state_fn,
        ui_fn=lambda: uis[win_ctrl.idx],
    )
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        exercises=ExercisesConfig(stop_on_zero_attempts=True),
    )
    logger = AssistLogger(tmp_path / "logs_finish")
    try:
        runner = ExercisesRunner(
            cfg,
            win_ctrl,
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        assert runner.step_once() == "Victory -> Next"
        assert runner.completed_runs == 1
        assert inp.canonical_points == [(1720, 935)]
        assert runner.step_once() == "STOP"
        assert runner.stopped is True
    finally:
        logger.close()


def test_exercises_combat_skip_loop_trips_guard_and_stops(
    tmp_path: Path, ocr_engine: OcrEngine
):
    win_ctrl = FakeWindowController([_make_combat_frame()] * 25)
    inp = ScriptedBridgeInput(
        on_click=lambda _xy: win_ctrl.advance(),
        state_fn=lambda: {"ok": True, "in_battle": True, "last_battle_outcome": None},
        ui_fn=_combat_ui,
    )
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0, bypass_skip_lock=False),
        combat=CombatConfig(skip_retry_sec=0.0),
        exercises=ExercisesConfig(auto_skip=True),
    )
    logger = AssistLogger(tmp_path / "logs_ex_skip_cap")
    try:
        runner = ExercisesRunner(
            cfg,
            win_ctrl,
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        runner.run(max_steps=30)
        assert runner.stopped is True
        assert inp.canonical_points == [(1802, 96)] * 20
        assert list(
            (tmp_path / "logs_ex_skip_cap" / "stalls").glob("*_exercises_stuck_combat.png")
        )
    finally:
        logger.close()

    # No SKIP click or direct bridge skip occurs when last_battle_outcome is already set
    win_ctrl2 = FakeWindowController([_make_combat_frame()])
    inp2 = ScriptedBridgeInput(
        state_fn=lambda: {"ok": True, "in_battle": False, "last_battle_outcome": "Victory"},
        ui_fn=_combat_ui,
    )
    cfg2 = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0, bypass_skip_lock=True),
        combat=CombatConfig(skip_retry_sec=0.0),
        exercises=ExercisesConfig(auto_skip=True),
    )
    logger2 = AssistLogger(tmp_path / "logs_ex_skip_outcome")
    try:
        runner2 = ExercisesRunner(
            cfg2,
            win_ctrl2,
            inp2,
            ocr_engine,
            logger2,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        assert runner2.step_once() == "WAIT"
        assert inp2.clicks == []
        assert inp2.skip_calls == 0
    finally:
        logger2.close()


def test_exercises_runner_routes_from_sim_stage(
    tmp_path: Path, ocr_engine: OcrEngine
):
    assert ExercisesRunner.ENTRY_NODES == frozenset({"SchoolTacticalExercise"})

    sim_stage_ui = {
        "ok": True,
        "nav": {
            "in_transition": False,
            "active_node": "GameUi/SimulateStageSelection",
            "active_window": None,
            "ui_stack": [{"type": "Scene", "key": "Home"}, {"type": "Component", "key": "GameUi/SimulateStageSelection"}],
            "window_stack": [],
        },
        "buttons": [
            {
                "name": "BackButton",
                "path": "HeaderUi/LeftTop/Title/BackButton",
                "text": "",
                "x": 83,
                "y": 56,
                "interactable": True,
            },
            {
                "name": "Scale Button Variant Home",
                "path": "Layout/Menu/HomeButtonConatiner/Scale Button Variant Home",
                "text": "",
                "x": 1652,
                "y": 51,
                "interactable": True,
            },
        ],
    }
    sim_hub_ui = {
        "ok": True,
        "nav": {
            "in_transition": False,
            "active_node": "GameUi/Simulate",
            "active_window": None,
            "ui_stack": [{"type": "Scene", "key": "Home"}, {"type": "Component", "key": "GameUi/Simulate"}],
            "window_stack": [],
        },
        "buttons": [
            {
                "name": "BackButton",
                "path": "HeaderUi/LeftTop/Title/BackButton",
                "text": "",
                "x": 70,
                "y": 50,
                "interactable": True,
            },
            {
                "name": "HomeButton",
                "path": "FooterUi/FooterFrame/HomeButtonContainer/HomeButton",
                "text": "Home",
                "x": 682,
                "y": 946,
                "interactable": True,
            },
        ],
    }
    blank = Image.new("RGB", CANONICAL_SIZE, (22, 46, 98))
    uis = [sim_stage_ui, sim_hub_ui, _quest_ui(), _exercises_ui()]
    win_ctrl = FakeWindowController([blank, blank, blank, blank])
    inp = ScriptedBridgeInput(
        on_click=lambda _xy: win_ctrl.advance(),
        state_fn=lambda: {"ok": True, "in_battle": False, "exercises": {"attempts_left": 1}},
        ui_fn=lambda: uis[win_ctrl.idx],
    )
    logger = AssistLogger(tmp_path / "logs_ex_from_sim")
    try:
        runner = ExercisesRunner(
            AppConfig(window=WindowConfig(screenshot_interval_sec=0.0)),
            win_ctrl,
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        res1 = runner.step_once()
        assert res1.startswith("Nav -> ")
        res2 = runner.step_once()
        assert res2.startswith("Nav -> ")
        res3 = runner.step_once()
        assert res3 == "Nav -> TacticExercises"
        res4 = runner.step_once()
        assert res4 == "Exercises -> Ready"
        assert inp.canonical_points == [(83, 56), (70, 50), (1480, 605), (1700, 835)]
    finally:
        logger.close()

    # Mid-maze relic selection must stop cleanly with 0 clicks
    relic_ui = {
        "ok": True,
        "nav": {
            "in_transition": False,
            "active_node": "GameUi/MazeRelicSelection",
            "active_window": None,
            "ui_stack": [{"type": "Scene", "key": "Maze"}],
            "window_stack": [],
        },
        "buttons": [
            {
                "name": "HomeButton",
                "path": "FooterUi/FooterFrame/HomeButtonContainer/HomeButton",
                "text": "Home",
                "x": 682,
                "y": 946,
                "interactable": True,
            },
        ],
    }
    win_b = FakeWindowController([blank])
    inp_b = ScriptedBridgeInput(
        state_fn=lambda: {"ok": True, "in_battle": False, "maze": {"phase": "RelicSelection"}},
        ui_fn=lambda: relic_ui,
    )
    logger_b = AssistLogger(tmp_path / "logs_ex_mid_maze")
    try:
        runner_b = ExercisesRunner(
            AppConfig(window=WindowConfig(screenshot_interval_sec=0.0)),
            win_b,
            inp_b,
            ocr_engine,
            logger_b,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        assert runner_b.step_once() == "STOP"
        assert runner_b.stopped is True
        assert inp_b.canonical_points == []
    finally:
        logger_b.close()


def test_exercises_unreachable_state_times_out_via_check_stall(
    tmp_path: Path, ocr_engine: OcrEngine, monkeypatch: pytest.MonkeyPatch
):
    from muvluv_assist.config import RunnerConfig
    from muvluv_assist.maze.states import ScreenObservation, ScreenState

    blank = Image.new("RGB", CANONICAL_SIZE, (16, 36, 92))
    now_t = [0.0]
    monkeypatch.setattr(
        "muvluv_assist.exercises.runner.classify_screen",
        lambda *_a, **_kw: ScreenObservation(state=ScreenState.SIM_HUB, header_text="Unmapped"),
    )
    logger = AssistLogger(tmp_path / "logs_ex_unreach")
    try:
        runner = ExercisesRunner(
            AppConfig(
                window=WindowConfig(screenshot_interval_sec=0.0),
                runner=RunnerConfig(stall_timeout_sec=10.0),
            ),
            FakeWindowController([blank] * 4),
            RecordingInput(),
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
            monotonic_fn=lambda: now_t[0],
        )
        assert runner.step_once() == "WAIT"
        assert runner.unknown_since == 0.0
        now_t[0] = 6.0
        assert runner.step_once() == "WAIT"
        now_t[0] = 11.0
        assert runner.step_once() == "STOP"
        assert runner.stopped is True
        assert runner.aborted is True
    finally:
        logger.close()


def test_exercises_two_step_ping_pong_cycle_aborts_cleanly(
    tmp_path: Path, ocr_engine: OcrEngine
):
    blank = Image.new("RGB", CANONICAL_SIZE, (16, 36, 92))
    promo_ui = {
        "ok": True,
        "nav": {
            "in_transition": False,
            "active_node": "GameUi/QuestTop",
            "active_window": "GameUi/NewsPopWindow",
            "window_stack": ["GameUi/NewsPopWindow"],
        },
        "buttons": [
            {
                "name": "Button Variant Close",
                "path": "GameUi/NewsPopWindow/Container/CloseButtonContainer/Button Variant Close",
                "text": "",
                "x": 1600,
                "y": 120,
                "canvas_order": 20,
            }
        ],
    }
    uis = [_quest_ui(), promo_ui]
    idx = [0]

    def _on_click(_xy):
        idx[0] ^= 1

    win_ctrl = FakeWindowController([blank] * 30)
    inp = ScriptedBridgeInput(
        on_click=_on_click,
        state_fn=lambda: {"ok": True, "in_battle": False, "exercises": {"attempts_left": 1}},
        ui_fn=lambda: uis[idx[0]],
    )
    logger = AssistLogger(tmp_path / "logs_ex_pingpong")
    try:
        runner = ExercisesRunner(
            AppConfig(window=WindowConfig(screenshot_interval_sec=0.0)),
            win_ctrl,
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        runner.run(max_steps=30)
        assert runner.aborted is True
        assert runner.stopped is True
        assert len(inp.canonical_points) == 24
        assert list((tmp_path / "logs_ex_pingpong" / "stalls").glob("*.png"))
    finally:
        logger.close()


