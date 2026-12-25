"""Tests for Extracurricular & Idle Mining runner."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont
import pytest

from muvluv_assist.activities.runner import ExtracurricularRunner
from muvluv_assist.config import AppConfig, ExtracurricularConfig, RunnerConfig, WindowConfig
from muvluv_assist.logging_setup import AssistLogger
from muvluv_assist.vision.ocr import OcrEngine
from muvluv_assist.vision.roi import CANONICAL_SIZE
from tests.test_runner import FakeWindowController, RecordingInput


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


def _make_blank_frame() -> Image.Image:
    """High-contrast non-transition frame with no OCR text (resolved via UI graph)."""
    img = Image.new("RGB", CANONICAL_SIZE, (22, 46, 98))
    draw = ImageDraw.Draw(img)
    draw.rectangle((400, 220, 1520, 760), fill=(240, 244, 250))
    return img


def _home_ui() -> dict[str, Any]:
    return {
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
            {
                "name": "QuestButton",
                "path": "FooterUi/FooterFrame/QuestButtonContainer/QuestButton",
                "text": "Quest",
                "x": 1158,
                "y": 953,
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
            {
                "name": "QuestButton",
                "path": "FooterUi/FooterFrame/QuestButtonContainer/QuestButton",
                "text": "Quest",
                "x": 1158,
                "y": 953,
                "interactable": True,
            },
        ],
    }


def _volunteer_ui() -> dict[str, Any]:
    return {
        "ok": True,
        "active_screen": "QuestTop",
        "buttons": [
            {
                "name": "DialogCloseButton",
                "path": "Frame/UpperRight/DialogCloseButtonContainer/DialogCloseButton",
                "text": "",
                "x": 1490,
                "y": 140,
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
                "name": "Scale Button Variant Update",
                "path": "Body/UpperRight/UpdateContainer/Scale Button Variant Update",
                "text": "100",
                "x": 1360,
                "y": 240,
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


def _volunteer_bulk_ui() -> dict[str, Any]:
    return {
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
                "name": "Cancel Button Variant",
                "path": "Frame/UnderCenter/Buttons/Cancel Button Variant",
                "text": "Close",
                "x": 800,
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


def _idle_ui() -> dict[str, Any]:
    return {
        "ok": True,
        "active_screen": "Home",
        "buttons": [
            {
                "name": "DialogCloseButton",
                "path": "Frame/UpperRight/DialogCloseButtonContainer/DialogCloseButton",
                "text": "",
                "x": 1450,
                "y": 150,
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
                "name": "Receive Button Variant",
                "path": "Frame/UnderCenter/Buttons/Receive Button Variant",
                "text": "Collect",
                "x": 1240,
                "y": 840,
                "interactable": True,
            },
            {
                "name": "TimeSaving Button Variant",
                "path": "Body/TimeSaving Button Variant",
                "text": "50",
                "x": 960,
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


def _idle_reward_modal_ui() -> dict[str, Any]:
    return {
        "ok": True,
        "active_screen": "Home",
        "buttons": _idle_ui()["buttons"]
        + [
            {
                "name": "Ok Button Variant",
                "path": "SafeArea/GameUi/RewardModalWindow/ModalFrame Reward Variant/Frame/UnderCenter/Buttons/Ok Button Variant",
                "text": "OK",
                "x": 960,
                "y": 915,
                "interactable": True,
            },
        ],
    }


class ScriptedBridgeInput(RecordingInput):
    """RecordingInput serving scripted `get_ui()` and `get_state()` snapshots."""

    def __init__(
        self,
        ui_sequence: list[dict[str, Any]],
        state_sequence: list[dict[str, Any]] | None = None,
        win_ctrl: FakeWindowController | None = None,
    ) -> None:
        self.ui_sequence = ui_sequence
        self.state_sequence = state_sequence
        self.step_idx = 0
        self.win_ctrl = win_ctrl
        super().__init__(on_click=self._advance)

    def _advance(self, _xy: tuple[int, int]) -> None:
        if self.step_idx + 1 < len(self.ui_sequence):
            self.step_idx += 1
        if self.win_ctrl is not None:
            self.win_ctrl.advance()

    def get_ui(self) -> dict[str, Any]:
        return self.ui_sequence[self.step_idx]

    def get_state(self) -> dict[str, Any] | None:
        if not self.state_sequence:
            return None
        idx = min(self.step_idx, len(self.state_sequence) - 1)
        return self.state_sequence[idx]


def test_full_extracurricular_and_idle_mining_sequence_and_gem_safety(
    tmp_path: Path, ocr_engine: OcrEngine
):
    ui_seq = [
        _home_ui(),
        _quest_ui(),
        _volunteer_ui(),
        _volunteer_ui(),
        _volunteer_bulk_ui(),
        _volunteer_ui(),
        _quest_ui(),
        _home_ui(),
        _idle_ui(),
        _idle_reward_modal_ui(),
        _idle_ui(),
    ]
    frames = [_make_blank_frame() for _ in ui_seq]
    win_ctrl = FakeWindowController(frames)
    inp = ScriptedBridgeInput(
        ui_seq,
        state_sequence=[
            {
                "ok": True,
                "in_battle": False,
                "extracurricular": {"done_count": 2, "doing_count": 0, "unset_count": 2},
                "mining": {"current_level": 12, "point": 500, "today_skip_count": 0},
            }
        ],
        win_ctrl=win_ctrl,
    )
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        extracurricular=ExtracurricularConfig(
            enabled=True,
            collect_all=True,
            do_all=True,
            allow_gem_refresh=False,
            idle_mining_collect=True,
            allow_gem_time_saving=False,
        ),
    )
    logger = AssistLogger(tmp_path / "logs")
    try:
        runner = ExtracurricularRunner(
            cfg,
            win_ctrl,
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        summary = runner.run(max_steps=20)
        assert summary == {"collected": 1, "dispatched": 1, "idle_collected": 1}
        assert runner.done_extracurricular is True
        assert runner.done_idle is True
        assert runner.stopped is True

        expected_clicks = [
            (1158, 953),  # Home -> QuestButton
            (1580, 784),  # Quest -> Mining (Extracurricular)
            (960, 870),   # VolunteerWindow -> Collect All
            (1300, 870),  # VolunteerWindow -> Do All
            (1120, 760),  # VolunteerBulkActivityWindow -> OK
            (620, 870),   # VolunteerWindow -> Close
            (220, 953),   # Quest -> HomeButton
            (1640, 780),  # Home -> IdleActivityButton Variant
            (1240, 840),  # IdleActivityWindow -> Collect
            (960, 915),   # RewardModalWindow -> OK
            (680, 840),   # IdleActivityWindow -> Close
        ]
        assert inp.canonical_points == expected_clicks

        # Gem safety: paid refresh ("100") and time-saving ("50") must NEVER be clicked
        assert (1360, 240) not in inp.canonical_points
        assert (960, 840) not in inp.canonical_points

        status_log = (tmp_path / "logs" / "status.log").read_text(encoding="utf-8")
        assert "[UI]" in status_log or "[MemoryDB/UI]" in status_log
    finally:
        logger.close()


def test_memorydb_fast_path_skips_from_hub_and_volunteer_window(
    tmp_path: Path, ocr_engine: OcrEngine
):
    # Subcase A: starting on Quest Hub with done_count==0 and unset_count==0 skips straight to Home/Idle
    ui_hub = [_quest_ui(), _home_ui(), _idle_ui(), _idle_ui()]
    win_a = FakeWindowController([_make_blank_frame() for _ in ui_hub])
    inp_a = ScriptedBridgeInput(
        ui_hub,
        state_sequence=[
            {
                "ok": True,
                "in_battle": False,
                "extracurricular": {"done_count": 0, "doing_count": 3, "unset_count": 0},
                "mining": {"current_level": 10, "point": 120, "today_skip_count": 0},
            }
        ],
        win_ctrl=win_a,
    )
    logger_a = AssistLogger(tmp_path / "logs_a")
    try:
        runner_a = ExtracurricularRunner(
            AppConfig(window=WindowConfig(screenshot_interval_sec=0.0)),
            win_a,
            inp_a,
            ocr_engine,
            logger_a,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        summary_a = runner_a.run(max_steps=10)
        assert summary_a == {"collected": 0, "dispatched": 0, "idle_collected": 1}
        assert runner_a.done_extracurricular is True
        assert runner_a.done_idle is True
        # Never clicked Mining (1580, 784) or any Volunteer buttons
        assert inp_a.canonical_points == [
            (220, 953),   # Quest -> HomeButton
            (1640, 780),  # Home -> IdleActivityButton Variant
            (1240, 840),  # Idle -> Collect
            (680, 840),   # Idle -> Close
        ]
        log_a = (tmp_path / "logs_a" / "status.log").read_text(encoding="utf-8")
        assert "[MemoryDB]" in log_a
    finally:
        logger_a.close()

    # Subcase B: starting inside VolunteerWindow with done_count==0 and unset_count==0 closes immediately
    ui_vol = [_volunteer_ui()]
    win_b = FakeWindowController([_make_blank_frame()])
    inp_b = ScriptedBridgeInput(
        ui_vol,
        state_sequence=[
            {
                "ok": True,
                "in_battle": False,
                "extracurricular": {"done_count": 0, "doing_count": 3, "unset_count": 0},
            }
        ],
        win_ctrl=win_b,
    )
    cfg_b = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        extracurricular=ExtracurricularConfig(idle_mining_collect=False),
    )
    logger_b = AssistLogger(tmp_path / "logs_b")
    try:
        runner_b = ExtracurricularRunner(
            cfg_b,
            win_b,
            inp_b,
            ocr_engine,
            logger_b,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        summary_b = runner_b.run(max_steps=10)
        assert summary_b == {"collected": 0, "dispatched": 0, "idle_collected": 0}
        assert runner_b.done_extracurricular is True
        assert runner_b.done_idle is True
        assert runner_b.stopped is True
        # Clicked Close (620, 870) directly without Collect All (960, 870) or Do All (1300, 870)
        assert inp_b.canonical_points == [(620, 870)]
    finally:
        logger_b.close()


def test_ocr_fallback_without_bridge_and_disabled_toggles(
    tmp_path: Path, ocr_engine: OcrEngine
):
    # Pure OCR frames without get_ui() or get_state() for Extracurricular flow
    frames = [
        _make_outside_frame("Home"),
        _make_outside_frame("Quest"),
        _make_outside_frame("Extracurricular"),
        _make_outside_frame("Extracurricular"),
        _make_outside_frame("Extracurricular"),
        _make_outside_frame("Extracurricular"),
    ]
    win_ctrl = FakeWindowController(frames)
    inp = RecordingInput(on_click=lambda _xy: win_ctrl.advance())
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        extracurricular=ExtracurricularConfig(idle_mining_collect=False),
    )
    logger = AssistLogger(tmp_path / "logs_ocr")
    try:
        runner = ExtracurricularRunner(
            cfg,
            win_ctrl,
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        summary = runner.run(max_steps=10)
        assert summary == {"collected": 1, "dispatched": 1, "idle_collected": 0}
        assert inp.canonical_points == [
            (1147, 946),  # Quest tab fallback
            (1580, 784),  # Quest -> Mining fallback
            (1294, 915),  # Volunteer Collect All fallback
            (960, 915),   # Volunteer Do All fallback
            (1127, 915),  # Bulk OK fallback
            (626, 915),   # Volunteer Close fallback
        ]
        log_ocr = (tmp_path / "logs_ocr" / "status.log").read_text(encoding="utf-8")
        assert "[OCR]" in log_ocr
    finally:
        logger.close()

    # Both disabled -> stops immediately with zero clicks
    logger2 = AssistLogger(tmp_path / "logs_off")
    try:
        inp2 = RecordingInput()
        runner2 = ExtracurricularRunner(
            AppConfig(
                extracurricular=ExtracurricularConfig(
                    enabled=False, idle_mining_collect=False
                )
            ),
            FakeWindowController([_make_blank_frame()]),
            inp2,
            ocr_engine,
            logger2,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        assert runner2.run(max_steps=5) == {"collected": 0, "dispatched": 0, "idle_collected": 0}
        assert runner2.stopped is True
        assert inp2.canonical_points == []
    finally:
        logger2.close()


def test_hotkeys_and_25x_stall_protection(tmp_path: Path, ocr_engine: OcrEngine):
    # F8 pause/resume and F9 stop
    win_hk = FakeWindowController([_make_blank_frame()] * 5)
    inp_hk = ScriptedBridgeInput([_home_ui()], win_ctrl=None)
    keys = {"f8": True, "f9": False}
    cfg_hk = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        runner=RunnerConfig(pause_hotkey="F8", stop_hotkey="F9"),
    )
    logger_hk = AssistLogger(tmp_path / "logs_hk")
    try:
        runner_hk = ExtracurricularRunner(
            cfg_hk,
            win_hk,
            inp_hk,
            ocr_engine,
            logger_hk,
            hotkey_checker=lambda vk: keys["f8"] if vk == 0x77 else keys["f9"],
            sleep_fn=lambda _s: None,
        )
        assert runner_hk.step_once() == "PAUSED"
        assert runner_hk.paused is True
        keys["f8"] = False
        assert runner_hk.step_once() == "PAUSED"
        keys["f9"] = True
        assert runner_hk.step_once() == "STOP"
        assert runner_hk.stopped is True
    finally:
        logger_hk.close()

    # 25x repeat-action stall guard
    win_stuck = FakeWindowController([_make_blank_frame()] * 30)
    inp_stuck = ScriptedBridgeInput([_home_ui()])
    logger_stuck = AssistLogger(tmp_path / "logs_stuck")
    try:
        runner_stuck = ExtracurricularRunner(
            AppConfig(window=WindowConfig(screenshot_interval_sec=0.0)),
            win_stuck,
            inp_stuck,
            ocr_engine,
            logger_stuck,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        summary = runner_stuck.run(max_steps=30)
        assert runner_stuck.stopped is True
        assert summary == {"collected": 0, "dispatched": 0, "idle_collected": 0}
        assert len(inp_stuck.canonical_points) == 25
        assert list((tmp_path / "logs_stuck" / "stalls").glob("*.png"))
    finally:
        logger_stuck.close()


def test_collect_frees_slots_then_dispatches_without_premature_latch(
    tmp_path: Path, ocr_engine: OcrEngine
):
    # All slots completed before Collect All: done_count=3, unset_count=0 -> Collect All frees slots
    # -> next tick reports done_count=0, unset_count=3 -> Do All -> Bulk OK -> Close.
    ui_seq = [
        _volunteer_ui(),
        _volunteer_ui(),
        _volunteer_bulk_ui(),
        _volunteer_ui(),
    ]
    state_seq = [
        {"ok": True, "in_battle": False, "extracurricular": {"done_count": 3, "doing_count": 0, "unset_count": 0}},
        {"ok": True, "in_battle": False, "extracurricular": {"done_count": 0, "doing_count": 0, "unset_count": 3}},
        {"ok": True, "in_battle": False, "extracurricular": {"done_count": 0, "doing_count": 0, "unset_count": 3}},
        {"ok": True, "in_battle": False, "extracurricular": {"done_count": 0, "doing_count": 3, "unset_count": 0}},
    ]
    win_ctrl = FakeWindowController([_make_blank_frame() for _ in ui_seq])
    inp = ScriptedBridgeInput(ui_seq, state_sequence=state_seq, win_ctrl=win_ctrl)
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        extracurricular=ExtracurricularConfig(idle_mining_collect=False),
    )
    logger = AssistLogger(tmp_path / "logs_collect_then_dispatch")
    try:
        runner = ExtracurricularRunner(
            cfg,
            win_ctrl,
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        summary = runner.run(max_steps=10)
        assert summary == {"collected": 1, "dispatched": 1, "idle_collected": 0}
        assert runner.done_extracurricular is True
        assert runner.stopped is True
        assert inp.canonical_points == [
            (960, 870),   # Collect All
            (1300, 870),  # Do All
            (1120, 760),  # Bulk OK
            (620, 870),   # Close
        ]
    finally:
        logger.close()


def test_unavailable_ui_graph_still_clicks_bulk_ok_via_ocr_fallback(
    tmp_path: Path, ocr_engine: OcrEngine
):
    class UnavailableUiBridgeInput(RecordingInput):
        def __init__(self, ui_returns: list[dict[str, Any] | None], win_ctrl: FakeWindowController):
            self.ui_returns = ui_returns
            self.idx = 0
            self.win_ctrl = win_ctrl
            super().__init__(on_click=self._advance)

        def _advance(self, _xy: tuple[int, int]) -> None:
            if self.idx + 1 < len(self.ui_returns):
                self.idx += 1
            self.win_ctrl.advance()

        def get_ui(self) -> dict[str, Any] | None:
            return self.ui_returns[self.idx]

        def get_state(self) -> None:
            return None

    frames = [
        _make_outside_frame("Extracurricular"),  # Collect All
        _make_outside_frame("Extracurricular"),  # Do All
        _make_outside_frame("Extracurricular"),  # Bulk OK (get_ui returns {"ok": False} / None)
        _make_outside_frame("Extracurricular"),  # Close
    ]
    win_ctrl = FakeWindowController(frames)
    inp = UnavailableUiBridgeInput(
        [{"ok": False}, {"ok": False}, None, {"ok": False}],
        win_ctrl,
    )
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        extracurricular=ExtracurricularConfig(idle_mining_collect=False),
    )
    logger = AssistLogger(tmp_path / "logs_ui_unavailable")
    try:
        runner = ExtracurricularRunner(
            cfg,
            win_ctrl,
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        summary = runner.run(max_steps=10)
        assert summary == {"collected": 1, "dispatched": 1, "idle_collected": 0}
        assert runner.done_extracurricular is True
        assert runner.stopped is True
        assert inp.canonical_points == [
            (1294, 915),  # Collect All fallback
            (960, 915),   # Do All fallback
            (1127, 915),  # Bulk OK fallback (must NOT skip!)
            (626, 915),   # Close fallback
        ]
    finally:
        logger.close()


def test_questtop_with_active_screen_home_does_not_misidentify_as_home(
    tmp_path: Path, ocr_engine: OcrEngine
):
    """After closing VolunteerWindow, QuestTop reporting active_screen='Home' must click HomeButton first."""
    questtop_as_home_ui = {
        "ok": True,
        "active_screen": "Home",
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
            {
                "name": "QuestButton",
                "path": "FooterUi/FooterFrame/QuestButtonContainer/QuestButton",
                "text": "Quest",
                "x": 1158,
                "y": 953,
                "interactable": True,
            },
        ],
    }
    ui_seq = [
        _volunteer_ui(),
        questtop_as_home_ui,
        _home_ui(),
        _idle_ui(),
        _idle_ui(),
    ]
    frames = [
        _make_outside_frame("Extracurricular"),
        _make_outside_frame("Quest"),
        _make_outside_frame("Home"),
        _make_blank_frame(),
        _make_blank_frame(),
    ]
    win_ctrl = FakeWindowController(frames)
    inp = ScriptedBridgeInput(
        ui_seq,
        state_sequence=[
            {
                "ok": True,
                "in_battle": False,
                "extracurricular": {"done_count": 0, "doing_count": 3, "unset_count": 0},
                "mining": {"current_level": 8, "point": 300},
            }
        ],
        win_ctrl=win_ctrl,
    )
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        extracurricular=ExtracurricularConfig(
            enabled=True, collect_all=True, do_all=True, idle_mining_collect=True
        ),
    )
    logger = AssistLogger(tmp_path / "logs_questtop_home")
    try:
        runner = ExtracurricularRunner(
            cfg,
            win_ctrl,
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        summary = runner.run(max_steps=10)
        assert summary == {"collected": 0, "dispatched": 0, "idle_collected": 1}
        assert inp.canonical_points == [
            (620, 870),   # VolunteerWindow -> Close
            (220, 953),   # QuestTop (with active_screen="Home") -> HomeButton (NOT (1484, 712)!)
            (1640, 780),  # Home -> IdleActivityButton Variant
            (1240, 840),  # Idle -> Collect
            (680, 840),   # Idle -> Close
        ]
        assert (1484, 712) not in inp.canonical_points
    finally:
        logger.close()


def test_memorydb_not_ready_and_zero_total_slots_do_not_fast_skip(
    tmp_path: Path, ocr_engine: OcrEngine
):
    # Case A: memory_db_ready=False -> must NOT trust MemoryDB counts or fast-skip
    ui_seq = [_quest_ui(), _volunteer_ui(), _volunteer_ui(), _volunteer_bulk_ui(), _volunteer_ui()]
    win_a = FakeWindowController([_make_blank_frame() for _ in ui_seq])
    inp_a = ScriptedBridgeInput(
        ui_seq,
        state_sequence=[
            {
                "ok": True,
                "memory_db_ready": False,
                "extracurricular": {"done_count": 0, "doing_count": 3, "unset_count": 0},
            }
        ],
        win_ctrl=win_a,
    )
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        extracurricular=ExtracurricularConfig(idle_mining_collect=False),
    )
    logger_a = AssistLogger(tmp_path / "logs_not_ready")
    try:
        runner_a = ExtracurricularRunner(
            cfg,
            win_a,
            inp_a,
            ocr_engine,
            logger_a,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        assert runner_a._extracurricular_state() is None
        summary_a = runner_a.run(max_steps=10)
        assert summary_a == {"collected": 1, "dispatched": 1, "idle_collected": 0}
        assert inp_a.canonical_points[0] == (1580, 784)  # Entered Mining instead of skipping
    finally:
        logger_a.close()

    # Case B: all slot counts 0 (total_slots == 0) -> must NOT fast-skip
    win_b = FakeWindowController([_make_blank_frame() for _ in ui_seq])
    inp_b = ScriptedBridgeInput(
        ui_seq,
        state_sequence=[
            {
                "ok": True,
                "memory_db_ready": True,
                "extracurricular": {"done_count": 0, "doing_count": 0, "unset_count": 0},
            }
        ],
        win_ctrl=win_b,
    )
    logger_b = AssistLogger(tmp_path / "logs_zero_slots")
    try:
        runner_b = ExtracurricularRunner(
            cfg,
            win_b,
            inp_b,
            ocr_engine,
            logger_b,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        summary_b = runner_b.run(max_steps=10)
        assert summary_b == {"collected": 1, "dispatched": 1, "idle_collected": 0}
        assert inp_b.canonical_points[0] == (1580, 784)
    finally:
        logger_b.close()


def test_bulk_ok_guard_and_wait_while_bulk_window_opens_and_allowed_log_tags(
    tmp_path: Path, ocr_engine: OcrEngine
):
    # After Do All is clicked, VolunteerWindow appears for 1 tick with unset_count=2 before
    # VolunteerBulkActivityWindow opens; after Bulk OK, Bulk window lingers 1 tick before VolunteerWindow.
    ui_seq = [
        _volunteer_ui(),       # Collect All
        _volunteer_ui(),       # Do All
        _volunteer_ui(),       # Bulk window hasn't opened yet while unset_count=2 -> WAIT!
        _volunteer_bulk_ui(),  # Bulk OK
        _volunteer_bulk_ui(),  # Still open after _dispatch_done=True -> must click Cancel/Close, NOT OK again!
        _volunteer_ui(),       # Close VolunteerWindow
    ]
    state_seq = [
        {"ok": True, "extracurricular": {"done_count": 1, "doing_count": 0, "unset_count": 2}},
        {"ok": True, "extracurricular": {"done_count": 0, "doing_count": 0, "unset_count": 2}},
        {"ok": True, "extracurricular": {"done_count": 0, "doing_count": 0, "unset_count": 2}},
        {"ok": True, "extracurricular": {"done_count": 0, "doing_count": 0, "unset_count": 2}},
        {"ok": True, "extracurricular": {"done_count": 0, "doing_count": 2, "unset_count": 0}},
        {"ok": True, "extracurricular": {"done_count": 0, "doing_count": 2, "unset_count": 0}},
    ]
    win_ctrl = FakeWindowController([_make_blank_frame() for _ in ui_seq])
    inp = ScriptedBridgeInput(ui_seq, state_sequence=state_seq, win_ctrl=win_ctrl)
    # On tick index 2 (WAIT), manually advance so next tick sees _volunteer_bulk_ui
    orig_get_ui = inp.get_ui

    def _get_ui_with_wait_advance() -> dict[str, Any]:
        res = orig_get_ui()
        if inp.step_idx == 2:
            inp.step_idx = 3
            win_ctrl.advance()
        return res

    inp.get_ui = _get_ui_with_wait_advance  # type: ignore[method-assign]
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        extracurricular=ExtracurricularConfig(idle_mining_collect=False),
    )
    logger = AssistLogger(tmp_path / "logs_bulk_guard")
    try:
        runner = ExtracurricularRunner(
            cfg,
            win_ctrl,
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        summary = runner.run(max_steps=10)
        assert summary == {"collected": 1, "dispatched": 1, "idle_collected": 0}
        assert inp.canonical_points == [
            (960, 870),   # Collect All
            (1300, 870),  # Do All
            (1120, 760),  # Bulk OK (clicked ONCE only)
            (800, 760),   # Bulk Cancel/Close on lingering frame (NOT OK again!)
            (620, 870),   # Volunteer Close
        ]
    finally:
        logger.close()

    # Check allowed log tags when MemoryDB is present with OCR fallback (no UI buttons)
    class StateOnlyInput(RecordingInput):
        def get_state(self) -> dict[str, Any]:
            return {
                "ok": True,
                "extracurricular": {"done_count": 1, "doing_count": 0, "unset_count": 1},
            }

        def get_ui(self) -> dict[str, Any]:
            return {"ok": False}

    frames = [
        _make_outside_frame("Extracurricular"),
        _make_outside_frame("Extracurricular"),
        _make_outside_frame("Extracurricular"),
        _make_outside_frame("Extracurricular"),
    ]
    win2 = FakeWindowController(frames)
    inp2 = StateOnlyInput(on_click=lambda _xy: win2.advance())
    logger2 = AssistLogger(tmp_path / "logs_tags")
    try:
        runner2 = ExtracurricularRunner(
            cfg,
            win2,
            inp2,
            ocr_engine,
            logger2,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        runner2.run(max_steps=10)
        status_text = (tmp_path / "logs_tags" / "status.log").read_text(encoding="utf-8")
        assert "[MemoryDB/OCR]" not in status_text
        assert "[MemoryDB]" in status_text
    finally:
        logger2.close()


def test_idle_mining_skipped_cleanly_without_bridge_ui(
    tmp_path: Path, ocr_engine: OcrEngine
):
    win_ctrl = FakeWindowController([_make_outside_frame("Home")])
    inp = RecordingInput(on_click=lambda _xy: win_ctrl.advance())
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        extracurricular=ExtracurricularConfig(
            enabled=False,
            idle_mining_collect=True,
        ),
    )
    logger = AssistLogger(tmp_path / "logs_idle_no_ui")
    try:
        runner = ExtracurricularRunner(
            cfg,
            win_ctrl,
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        summary = runner.run(max_steps=5)
        assert summary == {"collected": 0, "dispatched": 0, "idle_collected": 0}
        assert runner.done_idle is True
        assert runner.stopped is True
        assert inp.canonical_points == []
        log_text = (tmp_path / "logs_idle_no_ui" / "status.log").read_text(encoding="utf-8")
        assert "[OCR] Idle Mining skipped (Direct Bridge UI required)" in log_text
    finally:
        logger.close()


def test_activities_runner_routes_from_sim_hub_and_blocks_combat(
    tmp_path: Path, ocr_engine: OcrEngine
):
    assert ExtracurricularRunner.ENTRY_NODES == frozenset({"VolunteerWindow", "IdleActivityWindow"})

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
                "name": "Button Variant Attribute All",
                "path": "SimHub/Button Variant Attribute All",
                "text": "1",
                "x": 960,
                "y": 355,
                "interactable": True,
            },
        ],
    }
    ui_seq = [sim_hub_ui, _quest_ui(), _volunteer_ui()]
    win_ctrl = FakeWindowController([_make_blank_frame() for _ in ui_seq])
    inp = ScriptedBridgeInput(
        ui_seq,
        state_sequence=[
            {
                "ok": True,
                "in_battle": False,
                "extracurricular": {"done_count": 1, "doing_count": 0, "unset_count": 1},
            }
        ],
        win_ctrl=win_ctrl,
    )
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        extracurricular=ExtracurricularConfig(idle_mining_collect=False),
    )
    logger = AssistLogger(tmp_path / "logs_act_from_sim")
    try:
        runner = ExtracurricularRunner(
            cfg,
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
        assert res2 == "Nav -> Extracurricular"
        res3 = runner.step_once()
        assert res3 == "Extracurricular -> Collect All"
        assert inp.canonical_points == [(70, 50), (1580, 784), (960, 870)]
    finally:
        logger.close()

    # Combat active-run barrier must stop immediately with 0 clicks
    combat_ui = {
        "ok": True,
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
    win_c = FakeWindowController([_make_blank_frame()])
    inp_c = ScriptedBridgeInput([combat_ui], state_sequence=[{"ok": True, "in_battle": True}])
    logger_c = AssistLogger(tmp_path / "logs_act_combat")
    try:
        runner_c = ExtracurricularRunner(
            cfg,
            win_c,
            inp_c,
            ocr_engine,
            logger_c,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        assert runner_c.step_once() == "STOP"
        assert runner_c.stopped is True
        assert inp_c.canonical_points == []
    finally:
        logger_c.close()


def test_activities_do_all_retry_cap_and_unreachable_stall(
    tmp_path: Path, ocr_engine: OcrEngine, monkeypatch: pytest.MonkeyPatch
):
    from muvluv_assist.maze.states import ScreenObservation, ScreenState

    # 1. Non-responsive Do All (VolunteerBulkActivityWindow never opens) stops cleanly after 3 attempts
    win_ctrl = FakeWindowController([_make_blank_frame()] * 25)
    inp = ScriptedBridgeInput(
        [_volunteer_ui()],
        state_sequence=[
            {"ok": True, "extracurricular": {"done_count": 0, "doing_count": 1, "unset_count": 2}}
        ],
    )
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        extracurricular=ExtracurricularConfig(
            enabled=True, collect_all=False, do_all=True, idle_mining_collect=False
        ),
    )
    logger = AssistLogger(tmp_path / "logs_do_all_cap")
    try:
        runner = ExtracurricularRunner(
            cfg,
            win_ctrl,
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        summary = runner.run(max_steps=30)
        assert runner.stopped is True
        assert runner.done_extracurricular is True
        assert summary == {"collected": 0, "dispatched": 0, "idle_collected": 0}
        # 3 Do All clicks (1300, 870) + 1 Close click (620, 870)
        assert inp.canonical_points.count((1300, 870)) == 3
        assert inp.canonical_points[-1] == (620, 870)

        # 2. UNREACHABLE unexpected state accumulates stall timer via _check_stall
        now_t = [0.0]
        monkeypatch.setattr(
            "muvluv_assist.activities.runner.classify_screen",
            lambda *_a, **_kw: ScreenObservation(state=ScreenState.SIM_HUB, header_text="Unmapped"),
        )
        r_u = ExtracurricularRunner(
            AppConfig(
                window=WindowConfig(screenshot_interval_sec=0.0),
                runner=RunnerConfig(stall_timeout_sec=10.0),
            ),
            FakeWindowController([_make_blank_frame()] * 4),
            RecordingInput(),
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
            monotonic_fn=lambda: now_t[0],
        )
        assert r_u.step_once() == "WAIT"
        assert r_u.unknown_since == 0.0
        now_t[0] = 6.0
        assert r_u.step_once() == "WAIT"
        now_t[0] = 11.0
        assert r_u.step_once() == "STOP"
        assert r_u.stopped is True
        assert r_u.aborted is True
    finally:
        logger.close()

