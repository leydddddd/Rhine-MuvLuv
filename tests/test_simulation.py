"""Tests for Battle Simulation config, screen classification, and SimulationRunner FSM."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import pytest
from PIL import Image, ImageDraw, ImageFont

from muvluv_assist.config import (
    AppConfig,
    CombatConfig,
    RunnerConfig,
    SimulationConfig,
    WindowConfig,
    validate_config,
)
from muvluv_assist.logging_setup import AssistLogger
from muvluv_assist.maze.states import ScreenState, classify_screen
from muvluv_assist.simulation.runner import SimulationRunner
from muvluv_assist.vision.ocr import OcrEngine
from muvluv_assist.vision.roi import CANONICAL_SIZE, pil_to_bgr
from tests.test_runner import FakeWindowController, RecordingInput


@pytest.fixture(scope="module")
def ocr_engine() -> OcrEngine:
    return OcrEngine()


def _make_quest_hub_frame() -> Image.Image:
    img = Image.new("RGB", CANONICAL_SIZE, (22, 46, 98))
    draw = ImageDraw.Draw(img)
    font_lg = ImageFont.load_default(size=44)
    draw.rectangle((130, 18, 445, 84), fill=(245, 248, 252))
    draw.text((160, 28), "Quest", fill=(30, 40, 60), font=font_lg)
    draw.rectangle((400, 220, 1520, 760), fill=(245, 248, 252))
    return img


def _make_sim_hub_frame() -> Image.Image:
    img = Image.new("RGB", CANONICAL_SIZE, (22, 46, 98))
    draw = ImageDraw.Draw(img)
    font_md = ImageFont.load_default(size=32)
    draw.rectangle((130, 18, 445, 84), fill=(245, 248, 252))
    draw.text((140, 32), "Battle Simulation", fill=(30, 40, 60), font=font_md)
    draw.rectangle((100, 220, 1820, 495), fill=(240, 244, 250))
    return img


def _make_sim_stage_frame(stage: int, attempts_text: str | None = None) -> Image.Image:
    img = Image.new("RGB", CANONICAL_SIZE, (22, 46, 98))
    draw = ImageDraw.Draw(img)
    font_md = ImageFont.load_default(size=32)
    font_lg = ImageFont.load_default(size=44)
    font_sm = ImageFont.load_default(size=24)
    draw.rectangle((130, 18, 445, 84), fill=(245, 248, 252))
    draw.text((140, 32), "Battle Simulation", fill=(30, 40, 60), font=font_md)
    draw.rectangle((180, 260, 1720, 820), fill=(240, 244, 250))
    draw.rectangle((1380, 900, 1580, 990), fill=(240, 244, 250))
    draw.text((1410, 920), f"STAGE {stage}", fill=(25, 35, 55), font=font_md)
    btn_fill = (
        (120, 125, 135)
        if attempts_text and re.search(r"\b0\s*attempts?\b", attempts_text.lower())
        else (245, 70, 145)
    )
    draw.rectangle((1585, 895, 1895, 985), fill=btn_fill)
    draw.text((1680, 918), "Ready", fill=(255, 255, 255), font=font_lg)
    if attempts_text:
        draw.rectangle((1585, 855, 1895, 898), fill=(245, 248, 252))
        draw.text((1600, 862), attempts_text, fill=(25, 35, 55), font=font_sm)
    return img


def _make_quest_prep_frame(modal: str | None = None) -> Image.Image:
    img = Image.new("RGB", CANONICAL_SIZE, (22, 46, 98))
    draw = ImageDraw.Draw(img)
    font_md = ImageFont.load_default(size=32)
    draw.rectangle((130, 18, 445, 84), fill=(245, 248, 252))
    draw.text((140, 32), "Quest Preparation", fill=(30, 40, 60), font=font_md)
    draw.rectangle((400, 220, 1520, 760), fill=(245, 248, 252))
    if modal == "auto_form":
        draw.rectangle((540, 320, 1380, 390), fill=(245, 248, 252))
        draw.text((640, 338), "Select auto-formation type", fill=(25, 35, 55), font=font_md)
        draw.rectangle((695, 659, 725, 691), fill=(245, 248, 252))
        draw.line((700, 675, 710, 685, 722, 664), fill=(90, 110, 130), width=4)
    elif modal == "feature_unlocked":
        draw.rectangle((640, 180, 1280, 265), fill=(30, 140, 245))
        draw.text((760, 205), "Feature Unlocked", fill=(255, 255, 255), font=font_md)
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


def test_simulation_config_validation():
    cfg = AppConfig()
    validate_config(cfg)

    with pytest.raises(ValueError, match="simulation.tower"):
        validate_config(AppConfig(simulation=SimulationConfig(tower="invalid")))
    with pytest.raises(ValueError, match="simulation.auto_formation"):
        validate_config(AppConfig(simulation=SimulationConfig(auto_formation="invalid")))
    with pytest.raises(ValueError, match="max_defeat_retries"):
        validate_config(AppConfig(simulation=SimulationConfig(max_defeat_retries=-1)))


def test_classify_sim_hub_and_stage(ocr_engine: OcrEngine):
    hub_obs = classify_screen(pil_to_bgr(_make_sim_hub_frame()), ocr_engine)
    assert hub_obs.state == ScreenState.SIM_HUB

    stage_obs = classify_screen(pil_to_bgr(_make_sim_stage_frame(51)), ocr_engine)
    assert stage_obs.state == ScreenState.SIM_STAGE
    assert stage_obs.area == 51


def test_simulation_runner_flow_auto_formation_and_defeat_stop(
    tmp_path: Path, ocr_engine: OcrEngine
):
    frames = [
        _make_quest_hub_frame(),
        _make_sim_hub_frame(),
        _make_sim_stage_frame(51),
        _make_quest_prep_frame("feature_unlocked"),
        _make_quest_prep_frame(),
        _make_quest_prep_frame("auto_form"),
        _make_quest_prep_frame(),
        _make_victory_frame(),
        _make_sim_stage_frame(52),
        _make_defeat_frame(),
        _make_defeat_frame(),
    ]
    win_ctrl = FakeWindowController(frames)
    input_ctrl = RecordingInput(on_click=lambda _xy: win_ctrl.advance())
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        simulation=SimulationConfig(
            tower="all_attributes",
            auto_run=True,
            max_defeat_retries=1,
            auto_formation="attack",
        ),
    )

    logger = AssistLogger(tmp_path / "logs")
    try:
        runner = SimulationRunner(
            cfg,
            win_ctrl,
            input_ctrl,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _sec: None,
        )
        assert runner.step_once() == "Nav -> SIMULATE BATTLE"
        assert runner.step_once() == "Sim Hub -> all_attributes"
        assert runner.step_once() == "Sim Stage -> Ready"
        assert runner.step_once() == "Quest Prep -> close Feature Unlocked"
        assert runner.step_once() == "Quest Prep -> Auto"
        assert runner.step_once() == "Auto-formation -> attack"
        assert runner.step_once() == "Quest Prep -> Deploy"
        assert runner.step_once() == "Victory -> Next"
        assert runner.completed_runs == 1
        assert runner.step_once() == "Sim Stage -> Ready"
        assert runner.current_stage == 52
        assert runner.step_once() == "Defeat -> retry"
        assert runner.step_once() == "STOP"
        assert runner.stopped is True
    finally:
        logger.close()


def test_simulation_runner_daily_then_all_switches_on_zero_attempts(
    tmp_path: Path, ocr_engine: OcrEngine
):
    frames = [
        _make_sim_hub_frame(),
        _make_sim_stage_frame(1, "0 attempts left today"),
        _make_sim_hub_frame(),
    ]
    win_ctrl = FakeWindowController(frames)
    input_ctrl = RecordingInput(on_click=lambda _xy: win_ctrl.advance())
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        simulation=SimulationConfig(tower="daily_then_all", stop_on_zero_attempts=True),
    )
    logger = AssistLogger(tmp_path / "logs")
    try:
        runner = SimulationRunner(
            cfg,
            win_ctrl,
            input_ctrl,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _sec: None,
        )
        assert runner.step_once() == "Sim Hub -> aggressive"
        assert runner.step_once() == "0 attempts -> smart"
        assert runner.active_tower == "smart"
        assert runner.step_once() == "Sim Hub -> smart"
    finally:
        logger.close()


def test_level_up_overlay_classified_as_promo_and_dismissed(
    tmp_path: Path, ocr_engine: OcrEngine
):
    img = Image.new("RGB", CANONICAL_SIZE, (15, 22, 38))
    draw = ImageDraw.Draw(img)
    font_lg = ImageFont.load_default(size=44)
    draw.rectangle((620, 180, 1300, 265), fill=(245, 248, 252))
    draw.text((820, 200), "LEVEL UP", fill=(245, 70, 145), font=font_lg)
    draw.rectangle((620, 320, 1300, 620), fill=(240, 244, 250))

    obs = classify_screen(pil_to_bgr(img), ocr_engine)
    assert obs.state == ScreenState.PROMO_POPUP
    assert obs.header_text == "LEVEL UP"

    win_ctrl = FakeWindowController([img])
    input_ctrl = RecordingInput(on_click=lambda _xy: win_ctrl.advance())
    logger = AssistLogger(tmp_path / "logs")
    try:
        runner = SimulationRunner(
            AppConfig(window=WindowConfig(screenshot_interval_sec=0.0)),
            win_ctrl,
            input_ctrl,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _sec: None,
        )
        assert runner.step_once() == "Promo -> dismiss"
        assert [xy for _, xy, _ in input_ctrl.clicks] == [(960, 900)]
    finally:
        logger.close()


def test_sim_defeat_top_banner_and_retry_classified_as_defeat(ocr_engine: OcrEngine):
    img = Image.new("RGB", CANONICAL_SIZE, (15, 22, 38))
    draw = ImageDraw.Draw(img)
    font_lg = ImageFont.load_default(size=44)
    draw.rectangle((400, 30, 1520, 220), fill=(245, 248, 252))
    draw.text((840, 95), "DEFERT", fill=(40, 50, 65), font=font_lg)
    draw.rectangle((380, 880, 720, 975), fill=(245, 248, 252))
    draw.text((400, 905), "Battle Report", fill=(30, 40, 60), font=font_lg)
    draw.rectangle((1530, 880, 1890, 980), fill=(245, 248, 252))
    draw.text((1650, 905), "Retry", fill=(30, 40, 60), font=font_lg)

    obs = classify_screen(pil_to_bgr(img), ocr_engine)
    assert obs.state == ScreenState.DEFEAT


def test_sim_combat_skip_uses_combat_skip_box_center(
    tmp_path: Path, ocr_engine: OcrEngine
):
    img = Image.new("RGB", CANONICAL_SIZE, (16, 36, 92))
    draw = ImageDraw.Draw(img)
    font_md = ImageFont.load_default(size=32)
    draw.rectangle((400, 220, 1520, 760), fill=(245, 248, 252))
    draw.rectangle((1715, 65, 1890, 128), fill=(0, 210, 245))
    draw.text((1765, 80), "SKIP", fill=(255, 255, 255), font=font_md)

    win_ctrl = FakeWindowController([img])
    input_ctrl = RecordingInput(on_click=lambda _xy: win_ctrl.advance())
    logger = AssistLogger(tmp_path / "logs")
    try:
        runner = SimulationRunner(
            AppConfig(
                window=WindowConfig(screenshot_interval_sec=0.0),
                simulation=SimulationConfig(auto_skip=True),
            ),
            win_ctrl,
            input_ctrl,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _sec: None,
        )
        assert runner.step_once() == "Combat -> SKIP"
        assert [xy for _, xy, _ in input_ctrl.clicks] == [(1802, 96)]
    finally:
        logger.close()


def test_empty_team_auto_balances_and_toggles_equip_memory(
    tmp_path: Path, ocr_engine: OcrEngine
):
    empty_prep = _make_quest_prep_frame()  # dark-maroon disabled Deploy button -> empty team
    ImageDraw.Draw(empty_prep).rectangle((1585, 895, 1895, 985), fill=(95, 30, 48))
    auto_modal_checked = _make_quest_prep_frame("auto_form")

    auto_modal_unchecked = _make_quest_prep_frame()
    d = ImageDraw.Draw(auto_modal_unchecked)
    font_md = ImageFont.load_default(size=32)
    d.rectangle((540, 320, 1380, 390), fill=(245, 248, 252))
    d.text((640, 338), "Select auto-formation type", fill=(25, 35, 55), font=font_md)
    d.rectangle((695, 659, 725, 691), fill=(245, 248, 252))

    ready_prep = _make_quest_prep_frame()
    ImageDraw.Draw(ready_prep).rectangle((1585, 895, 1895, 985), fill=(245, 70, 145))

    win_ctrl = FakeWindowController(
        [empty_prep, auto_modal_checked, auto_modal_unchecked, ready_prep]
    )
    input_ctrl = RecordingInput(on_click=lambda _xy: win_ctrl.advance())
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        simulation=SimulationConfig(auto_formation="none", equip_memory=False),
    )
    logger = AssistLogger(tmp_path / "logs")
    try:
        runner = SimulationRunner(
            cfg,
            win_ctrl,
            input_ctrl,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _sec: None,
        )
        assert runner.step_once() == "Quest Prep -> Auto"
        assert runner.step_once() == "Auto-formation -> toggle Equip Memory"
        assert runner.step_once() == "Auto-formation -> balance"
        assert runner.step_once() == "Quest Prep -> Deploy"
        assert [xy for _, xy, _ in input_ctrl.clicks] == [
            (1740, 835),
            (710, 675),
            (1170, 505),
            (1740, 940),
        ]
    finally:
        logger.close()


def test_ten_attempts_left_not_treated_as_zero_attempts(
    tmp_path: Path, ocr_engine: OcrEngine
):
    frame = _make_sim_stage_frame(11, "10 attempts left today")
    win_ctrl = FakeWindowController([frame])
    input_ctrl = RecordingInput(on_click=lambda _xy: win_ctrl.advance())
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        simulation=SimulationConfig(tower="daily_then_all", stop_on_zero_attempts=True),
    )
    logger = AssistLogger(tmp_path / "logs")
    try:
        runner = SimulationRunner(
            cfg,
            win_ctrl,
            input_ctrl,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _sec: None,
        )
        assert runner.step_once() == "Sim Stage -> Ready"
        assert runner.active_tower == "aggressive"
        assert [xy for _, xy, _ in input_ctrl.clicks] == [(1740, 940)]
    finally:
        logger.close()


def test_disabled_maroon_ready_button_switches_tower_without_attempts_ocr(
    tmp_path: Path, ocr_engine: OcrEngine
):
    frame = _make_sim_stage_frame(11)
    draw = ImageDraw.Draw(frame)
    draw.rectangle((1585, 895, 1895, 985), fill=(95, 30, 48))
    draw.text((1680, 918), "Ready", fill=(180, 160, 165), font=ImageFont.load_default(size=44))

    win_ctrl = FakeWindowController([frame])
    input_ctrl = RecordingInput(on_click=lambda _xy: win_ctrl.advance())
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        simulation=SimulationConfig(tower="daily_then_all", stop_on_zero_attempts=True),
    )
    logger = AssistLogger(tmp_path / "logs")
    try:
        runner = SimulationRunner(
            cfg,
            win_ctrl,
            input_ctrl,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _sec: None,
        )
        assert runner.step_once() == "0 attempts -> smart"
        assert runner.active_tower == "smart"
        assert [xy for _, xy, _ in input_ctrl.clicks] == [(70, 50)]
    finally:
        logger.close()


def test_simulation_direct_bridge_skip_fallback_and_pacing(tmp_path: Path, ocr_engine: OcrEngine, monkeypatch):
    import numpy as np
    from muvluv_assist.vision.roi import COMBAT_SKIP_BOX

    monkeypatch.setattr("muvluv_assist.simulation.runner.has_skip_button", lambda _b: True)
    combat_bgr = np.zeros((1013, 1920, 3), dtype=np.uint8)

    class BridgeSimInput(RecordingInput):
        def __init__(self, skip_res):
            super().__init__()
            self.skip_res = skip_res
            self.skip_calls = 0

        def trigger_battle_skip(self):
            self.skip_calls += 1
            return self.skip_res

    sleeps: list[float] = []
    inp_ok = BridgeSimInput({"ok": True, "skipped": True})
    logger = AssistLogger(tmp_path / "sim_bridge")
    try:
        runner = SimulationRunner(
            AppConfig(
                window=WindowConfig(bypass_skip_lock=True, min_battle_interval_sec=4.0),
                simulation=SimulationConfig(auto_skip=True),
            ),
            FakeWindowController([]),
            inp_ok,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=sleeps.append,
            monotonic_fn=lambda: 12.5,
        )
        assert runner._handle_combat(combat_bgr, 1, (1920, 1013), 12.5) == "Combat -> SKIP"
        assert inp_ok.skip_calls == 1
        assert inp_ok.clicks == []

        runner._last_battle_at = 10.0
        runner._enforce_battle_pacing()
        assert sleeps == [1.5]
    finally:
        logger.close()

    inp_fb = BridgeSimInput({"ok": True, "skipped": False})
    logger2 = AssistLogger(tmp_path / "sim_fb")
    try:
        runner2 = SimulationRunner(
            AppConfig(
                window=WindowConfig(bypass_skip_lock=True),
                simulation=SimulationConfig(auto_skip=True),
            ),
            FakeWindowController([]),
            inp_fb,
            ocr_engine,
            logger2,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        assert runner2._handle_combat(combat_bgr, 1, (1920, 1013), 20.0) == "Combat -> SKIP"
        assert inp_fb.skip_calls == 1
        assert len(inp_fb.clicks) == 1
        assert inp_fb.clicks[0][1] == COMBAT_SKIP_BOX.center
    finally:
        logger2.close()


def test_simulation_hybrid_live_attempts_and_ocr_fallback(tmp_path: Path, ocr_engine: OcrEngine, monkeypatch):
    import numpy as np
    from muvluv_assist.maze.states import ScreenObservation, ScreenState
    from muvluv_assist.vision.roi import SIM_BACK_PT, SIM_READY_CTA_PT

    class LiveSimInput(RecordingInput):
        def __init__(self, state_payload):
            super().__init__()
            self.state_payload = state_payload

        def get_state(self):
            return self.state_payload

    blank_bgr = np.zeros((1013, 1920, 3), dtype=np.uint8)
    cfg = AppConfig(
        simulation=SimulationConfig(tower="daily_then_all", stop_on_zero_attempts=True),
    )
    cfg.simulation.tower = "daily_then_all"
    inp = LiveSimInput({"ok": True, "simulation": {"attempts_left": {"aggressive": 0}}})
    logger = AssistLogger(tmp_path / "sim_live")
    try:
        runner = SimulationRunner(
            cfg,
            FakeWindowController([]),
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        runner._tick_live_state = inp.state_payload
        res = runner._handle_sim_stage(ScreenObservation(state=ScreenState.SIM_STAGE, area=1), blank_bgr, 1, (1920, 1013))
        assert res == "0 attempts -> smart"
        assert inp.clicks[0][1] == SIM_BACK_PT

        # Fallback to OCR + pink CTA when live attempts_left is absent
        monkeypatch.setattr("muvluv_assist.simulation.runner.classify_button_color", lambda _b, _box: "pink")
        runner._pending_tower_switch = False
        runner._tick_live_state = None
        res2 = runner._handle_sim_stage(ScreenObservation(state=ScreenState.SIM_STAGE, area=1), blank_bgr, 1, (1920, 1013))
        assert res2 == "Sim Stage -> Ready"
        assert inp.clicks[-1][1] == SIM_READY_CTA_PT
    finally:
        logger.close()


def test_simulation_ui_graph_and_memorydb_tower_pathing(tmp_path: Path, ocr_engine: OcrEngine):
    from muvluv_assist.maze.ui_graph import resolve_ui_graph

    sim_hub_ui = {
        "ok": True,
        "active_screen": "Home",
        "buttons": [
            {"name": "Button Variant Attribute Shy", "path": "ShyButtonContainer/Shy/Button Variant Attribute Shy", "text": "11", "x": 525, "y": 782, "interactable": True},
            {"name": "Button Variant Attribute Cute", "path": "CuteButtonContainer/Cute/Button Variant Attribute Cute", "text": "12", "x": 1395, "y": 782, "interactable": True},
            {"name": "Button Variant Attribute Smart", "path": "SmartButtonContainer/Smart/Button Variant Attribute Smart", "text": "11", "x": 1395, "y": 602, "interactable": True},
            {"name": "Button Variant Attribute Aggressive", "path": "AggressiveButtonContainer/Aggressive/Button Variant Attribute Aggressive", "text": "11", "x": 525, "y": 602, "interactable": True},
            {"name": "Button Variant Attribute All", "path": "AllButtonContainer/All/Button Variant Attribute All", "text": "76", "x": 960, "y": 358, "interactable": True},
        ],
    }
    state_payload = {
        "ok": True,
        "in_battle": False,
        "simulation": {
            "attempts_left": {"aggressive": 3, "smart": 3, "shy": 0, "cute": 2},
            "towers": {
                "aggressive": {"current_stage": 11, "attempts_left": 3, "is_open_today": False},
                "smart": {"current_stage": 11, "attempts_left": 3, "is_open_today": False},
                "shy": {"current_stage": 11, "attempts_left": 0, "is_open_today": True},
                "cute": {"current_stage": 12, "attempts_left": 2, "is_open_today": True},
                "all_attributes": {"current_stage": 76, "attempts_left": None, "is_open_today": True},
            },
        },
    }

    hub_match = resolve_ui_graph(sim_hub_ui, state_payload)
    assert hub_match.state == ScreenState.SIM_HUB
    assert hub_match.buttons["sim_tower_cute"] == (1395, 782)
    assert hub_match.metadata["sim_tower_stages"]["cute"] == 12

    # AutoPartyWindow modal has DialogCloseButton, must resolve as QUEST_PREP (NOT PROMO_POPUP)
    auto_party_ui = {
        "ok": True,
        "active_screen": "Home",
        "buttons": [
            {"name": "CheckBoxButton", "path": "SafeArea/GameUi/AutoPartyWindow/Memory/CheckBoxButton", "text": "", "x": 716, "y": 685, "interactable": True},
            {"name": "Scale Button", "path": "Body (1)/IconContainer/Image (1)/Scale Button", "text": "", "x": 754, "y": 507, "interactable": True},
            {"name": "Cancel Button Variant", "path": "Frame/UnderCenter/Buttons/Cancel Button Variant", "text": "Cancel", "x": 960, "y": 771, "interactable": True},
            {"name": "DialogCloseButton", "path": "Frame/UpperRight/DialogCloseButtonContainer/DialogCloseButton", "text": "", "x": 1397, "y": 229, "interactable": True},
            {"name": "BackGround", "path": "SafeArea/GameUi/AutoPartyWindow/AutoPartyModalFrame/BackGround", "text": "", "x": 960, "y": 507, "interactable": True},
            {"name": "Sortie Scale Button", "path": "Footer/Buttons/Sortie Button Container/Sortie Scale Button", "text": "Deploy", "x": 1694, "y": 957, "interactable": True},
        ],
    }
    auto_match = resolve_ui_graph(auto_party_ui, {"in_battle": False})
    assert auto_match.state == ScreenState.QUEST_PREP
    assert auto_match.buttons["auto_attack"] == (754, 507)
    assert auto_match.buttons["sim_deploy"] == (1694, 957)

    # Empty-text Skip Button & Result Navigation
    battle_ui = {
        "ok": True,
        "active_screen": "Battle",
        "buttons": [
            {"name": "Skip Button", "path": "Safe Area/Right Top Anchor/Navigation Hud/Skip Button", "text": "", "x": 1807, "y": 94, "interactable": True},
        ],
    }
    assert resolve_ui_graph(battle_ui, {"in_battle": True}).state == ScreenState.COMBAT
    assert resolve_ui_graph(battle_ui, {"in_battle": True}).buttons["skip"] == (1807, 94)

    result_ui = {
        "ok": True,
        "active_screen": "Battle",
        "buttons": [
            {"name": "Skip Button", "path": "Safe Area/Right Top Anchor/Navigation Hud/Skip Button", "text": "", "x": 1807, "y": 94, "interactable": True},
            {"name": "Home Button", "path": "Safe Area/Center Anchor/Result Navigation/Home Button", "text": "Home", "x": 238, "y": 943, "interactable": True},
            {"name": "Next Button", "path": "Safe Area/Center Anchor/Result Navigation/Next Button", "text": "Next", "x": 1682, "y": 943, "interactable": True},
        ],
    }
    res_match = resolve_ui_graph(result_ui, {"in_battle": True})
    assert res_match.state is None
    assert res_match.buttons["next"] == (1682, 943)
    assert res_match.buttons["result_home"] == (238, 943)

    class MemorySimInput(RecordingInput):
        def get_state(self):
            return state_payload

        def get_ui(self):
            return sim_hub_ui

    inp = MemorySimInput()
    logger = AssistLogger(tmp_path / "sim_memdb")
    try:
        runner = SimulationRunner(
            AppConfig(
                window=WindowConfig(screenshot_interval_sec=0.0),
                simulation=SimulationConfig(tower="daily_then_all", stop_on_zero_attempts=True),
            ),
            FakeWindowController([_make_sim_hub_frame()]),
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        res = runner.step_once()
        assert res == "Sim Hub -> cute"
        assert runner.active_tower == "cute"
        assert runner.current_stage == 12
        assert inp.clicks[0][1] == (1395, 782)
        status_text = (tmp_path / "sim_memdb" / "status.log").read_text(encoding="utf-8")
        assert "[MemoryDB] aggressive closed today -> skipping to smart" in status_text
        assert "[MemoryDB] shy 0 attempts left today -> skipping to cute" in status_text
        assert "[MemoryDB/UI] Battle Simulation Hub -> cute (Stage 12)" in status_text
    finally:
        logger.close()

    # Fallback: without MemoryDB is_open_today flags, repeated unopened clicks advance daily_then_all
    class UnopenedTowerInput(RecordingInput):
        def get_ui(self):
            return sim_hub_ui

    inp2 = UnopenedTowerInput()
    logger2 = AssistLogger(tmp_path / "sim_unopened")
    try:
        r2 = SimulationRunner(
            AppConfig(
                window=WindowConfig(screenshot_interval_sec=0.0),
                simulation=SimulationConfig(tower="daily_then_all", stop_on_zero_attempts=True),
            ),
            FakeWindowController([_make_sim_hub_frame()] * 4),
            inp2,
            ocr_engine,
            logger2,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        assert r2.step_once() == "Sim Hub -> aggressive"
        assert r2.step_once() == "Sim Hub -> aggressive"
        assert r2.step_once() == "Sim Hub -> smart"
        assert r2.active_tower == "smart"
    finally:
        logger2.close()


class _ScriptedSimBridgeInput(RecordingInput):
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


def _sim_defeat_ui() -> dict[str, Any]:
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
def test_simulation_defeat_retry_counts_and_exit_home(
    tmp_path: Path, ocr_engine: OcrEngine, max_defeat_retries: int
):
    frames = [_make_defeat_frame() for _ in range(max_defeat_retries + 2)]
    win_ctrl = FakeWindowController(frames)
    stopped_on_click: list[bool] = []
    runner_ref: list[SimulationRunner] = []

    def _on_click(_xy: tuple[int, int]) -> None:
        if runner_ref:
            stopped_on_click.append(runner_ref[0].stopped)
        win_ctrl.advance()

    input_ctrl = _ScriptedSimBridgeInput(
        on_click=_on_click,
        state_fn=lambda: {"ok": True, "in_battle": False, "last_battle_outcome": "Defeat"},
        ui_fn=_sim_defeat_ui,
    )
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        simulation=SimulationConfig(
            tower="all_attributes",
            max_defeat_retries=max_defeat_retries,
        ),
    )
    logger = AssistLogger(tmp_path / f"logs_{max_defeat_retries}")
    try:
        runner = SimulationRunner(
            cfg,
            win_ctrl,
            input_ctrl,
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
        assert input_ctrl.canonical_points == (
            [(1725, 938)] * max_defeat_retries + [(238, 943)]
        )
        # Home click must happen BEFORE stopped is set to True.
        assert stopped_on_click == [False] * (max_defeat_retries + 1)
    finally:
        logger.close()


def test_simulation_combat_skip_loop_trips_guard_and_stops(
    tmp_path: Path, ocr_engine: OcrEngine
):
    combat_frame = Image.new("RGB", CANONICAL_SIZE, (16, 36, 92))
    combat_ui = {
        "ok": True,
        "active_screen": "Battle",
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
        ],
    }

    # 1. Loop guard stops cleanly after 20 consecutive Combat -> SKIP clicks and saves a stall frame
    win_ctrl = FakeWindowController([combat_frame] * 25)
    input_ctrl = _ScriptedSimBridgeInput(
        on_click=lambda _xy: win_ctrl.advance(),
        state_fn=lambda: {"ok": True, "in_battle": True, "last_battle_outcome": None},
        ui_fn=lambda: combat_ui,
    )
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0, bypass_skip_lock=False),
        combat=CombatConfig(skip_retry_sec=0.0),
        simulation=SimulationConfig(auto_skip=True),
    )
    logger = AssistLogger(tmp_path / "sim_skip_cap")
    try:
        runner = SimulationRunner(
            cfg,
            win_ctrl,
            input_ctrl,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        runner.run(max_steps=30)
        assert runner.stopped is True
        assert input_ctrl.canonical_points == [(1807, 94)] * 20
        assert list((tmp_path / "sim_skip_cap" / "stalls").glob("*_sim_stuck_combat.png"))
    finally:
        logger.close()

    # 2. No SKIP click or direct bridge skip occurs when last_battle_outcome is already set
    win_ctrl2 = FakeWindowController([combat_frame])
    input_ctrl2 = _ScriptedSimBridgeInput(
        state_fn=lambda: {"ok": True, "in_battle": False, "last_battle_outcome": "Victory"},
        ui_fn=lambda: combat_ui,
    )
    cfg2 = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0, bypass_skip_lock=True),
        combat=CombatConfig(skip_retry_sec=0.0),
        simulation=SimulationConfig(auto_skip=True),
    )
    logger2 = AssistLogger(tmp_path / "sim_skip_outcome")
    try:
        runner2 = SimulationRunner(
            cfg2,
            win_ctrl2,
            input_ctrl2,
            ocr_engine,
            logger2,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        assert runner2.step_once() == "WAIT"
        assert input_ctrl2.clicks == []
        assert input_ctrl2.skip_calls == 0
    finally:
        logger2.close()


def test_simulation_runner_routes_from_maze_lobby_and_refuses_mid_maze(
    tmp_path: Path, ocr_engine: OcrEngine
):
    assert SimulationRunner.ENTRY_NODES == frozenset({"Simulate", "SimulateStageSelection"})

    maze_lobby_ui = {
        "ok": True,
        "nav": {
            "in_transition": False,
            "active_node": "GameUi/MazeTop",
            "active_window": None,
            "ui_stack": [{"type": "Scene", "key": "Home"}, {"type": "Component", "key": "GameUi/MazeTop"}],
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
                "name": "QuestButton",
                "path": "FooterUi/FooterFrame/QuestButtonContainer/QuestButton",
                "text": "Quest",
                "x": 1147,
                "y": 946,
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
                "name": "Simulate",
                "path": "GameUi/QuestTop/Container/Simulate/Simulate",
                "text": "Simulate Battle",
                "x": 1245,
                "y": 590,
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
                "name": "Button Variant Attribute All",
                "path": "SimHub/Button Variant Attribute All",
                "text": "1",
                "x": 960,
                "y": 355,
                "interactable": True,
            },
        ],
    }

    blank = Image.new("RGB", CANONICAL_SIZE, (16, 36, 92))
    win_ctrl = FakeWindowController([blank, blank, blank])
    uis = [maze_lobby_ui, quest_ui, sim_hub_ui]
    inp = _ScriptedSimBridgeInput(
        on_click=lambda _xy: win_ctrl.advance(),
        state_fn=lambda: {"ok": True, "in_battle": False},
        ui_fn=lambda: uis[win_ctrl.idx],
    )
    logger = AssistLogger(tmp_path / "sim_from_maze_lobby")
    try:
        runner = SimulationRunner(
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
        assert res2 == "Nav -> SIMULATE BATTLE"
        res3 = runner.step_once()
        assert res3 == "Sim Hub -> all_attributes"
        assert inp.canonical_points == [(70, 50), (1245, 590), (960, 355)]
    finally:
        logger.close()

    # Mid-maze route selection must be refused immediately with 0 clicks
    route_ui = {
        "ok": True,
        "nav": {
            "in_transition": False,
            "active_node": "GameUi/MazeRouteSelection",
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
    win_blocked = FakeWindowController([blank])
    inp_blocked = _ScriptedSimBridgeInput(
        state_fn=lambda: {"ok": True, "in_battle": False, "maze": {"phase": "RouteSelection"}},
        ui_fn=lambda: route_ui,
    )
    logger_b = AssistLogger(tmp_path / "sim_mid_maze_blocked")
    try:
        runner_b = SimulationRunner(
            AppConfig(window=WindowConfig(screenshot_interval_sec=0.0)),
            win_blocked,
            inp_blocked,
            ocr_engine,
            logger_b,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        assert runner_b.step_once() == "STOP"
        assert runner_b.stopped is True
        assert inp_blocked.canonical_points == []
    finally:
        logger_b.close()


def test_simulation_combat_skip_throttling_and_exception_logging(
    tmp_path: Path, ocr_engine: OcrEngine, monkeypatch
):
    import numpy as np

    monkeypatch.setattr("muvluv_assist.simulation.runner.has_skip_button", lambda _b: True)
    combat_bgr = np.zeros((1013, 1920, 3), dtype=np.uint8)
    combat_frame = Image.new("RGB", CANONICAL_SIZE, (16, 36, 92))

    def _boom():
        raise RuntimeError("bridge skip socket timeout")

    win_ctrl = FakeWindowController([combat_frame] * 15)
    inp = _ScriptedSimBridgeInput(skip_fn=_boom)
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0, bypass_skip_lock=True),
        combat=CombatConfig(skip_retry_sec=0.0),
        simulation=SimulationConfig(auto_skip=True),
    )
    logger = AssistLogger(tmp_path / "sim_skip_throttle")
    try:
        runner = SimulationRunner(
            cfg,
            win_ctrl,
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        for idx in range(11):
            assert runner._handle_combat(combat_bgr, 1, CANONICAL_SIZE, float(idx + 1)) == "Combat -> SKIP"

        # Victory resets throttle counter so next battle logs 1st skip at status again
        assert runner._handle_victory(1, CANONICAL_SIZE) == "Victory -> Next"
        assert runner._combat_skip_log_count == 0
        assert runner._handle_combat(combat_bgr, 1, CANONICAL_SIZE, 20.0) == "Combat -> SKIP"
    finally:
        logger.close()

    status_lines = [
        line
        for line in (tmp_path / "sim_skip_throttle" / "status.log").read_text(encoding="utf-8").splitlines()
        if "Combat -> clicking SKIP" in line
    ]
    status_full = (tmp_path / "sim_skip_throttle" / "status.log").read_text(encoding="utf-8")
    debug_full = (tmp_path / "sim_skip_throttle" / "debug.log").read_text(encoding="utf-8")

    # 1st attempt of battle 1 + 1st attempt after victory = 2 INFO lines in status.log
    assert len(status_lines) == 2
    assert "[WARNING]" in status_full
    assert "10 consecutive skip attempts" in status_full
    assert "Direct Bridge battle skip failed: bridge skip socket timeout" in debug_full


def test_simulation_zero_attempts_sets_pending_tower_switch_and_unreachable_stalls(
    tmp_path: Path, ocr_engine: OcrEngine, monkeypatch: pytest.MonkeyPatch
):
    # 1. 0 attempts left sets _pending_tower_switch=True so UI lag on SIM_STAGE clicks back, not Ready
    stage_frame = _make_sim_stage_frame(1, "0 attempts left today")
    hub_frame = _make_sim_hub_frame()
    win_ctrl = FakeWindowController([stage_frame, stage_frame, hub_frame])
    clicks_count = {"n": 0}

    def _on_click(_xy):
        clicks_count["n"] += 1
        # First Back click lags on SIM_STAGE; second Back click advances to SIM_HUB
        if clicks_count["n"] >= 2:
            win_ctrl.advance()
            win_ctrl.advance()

    inp = _ScriptedSimBridgeInput(
        on_click=_on_click,
        state_fn=lambda: {
            "ok": True,
            "simulation": {
                "towers": {
                    "aggressive": {"current_stage": 1, "attempts_left": 0, "is_open_today": True},
                    "smart": {"current_stage": 5, "attempts_left": 3, "is_open_today": True},
                }
            },
        },
    )
    logger = AssistLogger(tmp_path / "sim_pending_switch")
    try:
        runner = SimulationRunner(
            AppConfig(
                window=WindowConfig(screenshot_interval_sec=0.0),
                simulation=SimulationConfig(tower="daily_then_all", stop_on_zero_attempts=True),
            ),
            win_ctrl,
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        assert runner.step_once() == "0 attempts -> smart"
        assert runner._pending_tower_switch is True
        # Lagging on SIM_STAGE clicks back instead of evaluating smart on aggressive's stage
        assert runner.step_once() == "Sim Stage -> Back to Hub"
        assert runner.step_once() == "Sim Hub -> smart"
        assert runner._pending_tower_switch is False

        # 2. UNREACHABLE unexpected state accumulates stall timer via _check_stall
        from muvluv_assist.maze.states import ScreenObservation, ScreenState

        now_t = [0.0]
        monkeypatch.setattr(
            "muvluv_assist.simulation.runner.classify_screen",
            lambda *_a, **_kw: ScreenObservation(state=ScreenState.EXERCISES, header_text="Unmapped"),
        )
        r_unreach = SimulationRunner(
            AppConfig(
                window=WindowConfig(screenshot_interval_sec=0.0),
                runner=RunnerConfig(stall_timeout_sec=10.0),
            ),
            FakeWindowController([stage_frame] * 4),
            RecordingInput(),
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
            monotonic_fn=lambda: now_t[0],
        )
        assert r_unreach.step_once() == "WAIT"
        assert r_unreach.unknown_since == 0.0
        now_t[0] = 6.0
        assert r_unreach.step_once() == "WAIT"
        now_t[0] = 11.0
        assert r_unreach.step_once() == "STOP"
        assert r_unreach.stopped is True
        assert r_unreach.aborted is True
    finally:
        logger.close()

