from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytest

from muvluv_assist import cli
from muvluv_assist.config import (
    AppConfig,
    CombatConfig,
    EventConfig,
    RouteConfig,
    RunnerConfig,
    ShopConfig,
    StartAreaConfig,
    SupportConfig,
    TuneUpConfig,
    TuneUpRule,
    WindowConfig,
)
from muvluv_assist.logging_setup import AssistLogger
from muvluv_assist.maze.runner import (
    MazeRunner,
    make_win32_hotkey_checker,
    resolve_hotkey_vk,
)
from muvluv_assist.maze.states import ScreenState
from muvluv_assist.vision.ocr import OcrEngine
from muvluv_assist.vision.roi import (
    BOTTOM_NAV_QUEST_PT,
    CANONICAL_SIZE,
    COMBAT_SKIP_BOX,
    EVENT_CHOICE_BOXES,
    LOBBY_ARROW_LEFT_PT,
    LOBBY_ARROW_RIGHT_PT,
    LOBBY_PREPARE_PT,
    PREP_EXPLORE_PT,
    PROMO_CLOSE_X,
    PROMO_OK_CENTER,
    QUEST_MAZE_DIVE_PT,
    RELIC_CARD_BOXES,
    ROUTE_SELECT_BTN_PT,
    SUPPORT_LEAVE_PT,
    TUNEUP_CARD_SLOTS,
    TUNEUP_DONE_PT,
    TUNEUP_TAB_PTS,
    pil_to_bgr,
)
from muvluv_assist.win32.input import scale_client_point
from muvluv_assist.win32.window import WindowInfo


def _find_capture_dir() -> Path:
    found_explore = False
    for parent in Path(__file__).resolve().parents:
        explore_dir = parent / "explore_captures"
        if explore_dir.is_dir():
            found_explore = True
            candidate = explore_dir / "run_20261127_083507"
            if candidate.is_dir():
                return candidate
    if not found_explore:
        pytest.skip("local explore_captures/ folder is absent")
    raise AssertionError("explore_captures/ exists but run_20261127_083507 is missing")


def _load_rgb_frame(prefix: str) -> Image.Image:
    cap_dir = _find_capture_dir()
    matches = sorted(cap_dir.glob(f"{prefix}_*.png"))
    assert matches, f"Missing capture frame with prefix {prefix}"
    bgr = cv2.imread(str(matches[0]), cv2.IMREAD_COLOR)
    assert bgr is not None
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


@pytest.fixture(scope="module")
def ocr_engine() -> OcrEngine:
    return OcrEngine()


class RecordingInput:
    """Fake InputController recording canonical and scaled client clicks."""

    def __init__(self, on_click=None) -> None:
        self.clicks: list[tuple[int, tuple[int, int], tuple[int, int]]] = []
        self.canonical_points: list[tuple[int, int]] = []
        self.scaled_points: list[tuple[int, int]] = []
        self.on_click = on_click

    def click_client(
        self,
        hwnd: int,
        canonical_xy: tuple[int, int],
        client_size: tuple[int, int],
    ) -> bool:
        self.clicks.append((hwnd, canonical_xy, client_size))
        self.canonical_points.append(canonical_xy)
        self.scaled_points.append(scale_client_point(canonical_xy, client_size))
        if self.on_click is not None:
            self.on_click(canonical_xy)
        return True


class FakeWindowController:
    """Fake GameWindowController serving scripted RGB frames."""

    def __init__(
        self,
        frames: list[Image.Image],
        client_size: tuple[int, int] = CANONICAL_SIZE,
        auto_advance_prefixes: set[int] | None = None,
    ) -> None:
        self.frames = frames
        self.idx = 0
        self.client_size = client_size
        self.auto_advance_indices = auto_advance_prefixes or set()
        self.wake_calls = 0

    def find_window(self) -> WindowInfo | None:
        return WindowInfo(
            hwnd=101,
            pid=3960,
            title="MUV-LUV GIRLS GARDEN X",
            iconic=False,
            foreground=False,
            client_size=self.client_size,
        )

    def wake_and_send_back(self, max_attempts: int = 3) -> Image.Image:
        self.wake_calls += 1
        return self.frames[self.idx]

    def capture_rgb(self, hwnd: int) -> Image.Image | None:
        if self.idx >= len(self.frames):
            return None
        frame = self.frames[self.idx]
        if self.idx in self.auto_advance_indices and self.idx + 1 < len(self.frames):
            self.idx += 1
        return frame

    def advance(self) -> None:
        if self.idx + 1 < len(self.frames):
            self.idx += 1


def _make_lobby_frame(area: int) -> Image.Image:
    img = Image.new("RGB", CANONICAL_SIZE, (22, 46, 98))
    draw = ImageDraw.Draw(img)
    font_lg = ImageFont.load_default(size=44)
    font_xl = ImageFont.load_default(size=72)
    draw.rectangle((130, 18, 445, 84), fill=(245, 248, 252))
    draw.text((160, 28), "Maze Dive", fill=(30, 40, 60), font=font_lg)
    draw.rectangle((1300, 265, 1735, 425), fill=(240, 244, 250))
    draw.text((1440, 305), f"{area:03d}", fill=(25, 35, 55), font=font_xl)
    draw.rectangle((1540, 810, 1840, 960), fill=(245, 70, 145))
    draw.text((1640, 865), "Prepare", fill=(255, 255, 255), font=font_lg)
    return img


def _make_route_frame(
    nodes: list[tuple[str, bool]],
    hp_values: list[int],
) -> Image.Image:
    img = Image.new("RGB", CANONICAL_SIZE, (16, 36, 92))
    draw = ImageDraw.Draw(img)
    font_lg = ImageFont.load_default(size=36)
    font_md = ImageFont.load_default(size=24)
    font_sm = ImageFont.load_default(size=20)

    draw.rectangle((640, 15, 1280, 95), fill=(24, 52, 118))
    draw.text((820, 35), "SELECT ROUTE", fill=(255, 255, 255), font=font_lg)
    draw.text((1045, 90), "VSELECTV", fill=(250, 252, 255), font=font_md)

    slot_ys = (125, 345, 570)
    for y1, (label, selected) in zip(slot_ys, nodes):
        draw.rectangle((965, y1, 1275, y1 + 190), fill=(35, 115, 200), outline=(80, 200, 255), width=3)
        draw.rectangle((970, y1, 1135, y1 + 32), fill=(245, 250, 255))
        draw.text((976, y1 + 2), label, fill=(20, 100, 210), font=font_sm)
        if selected:
            draw.rounded_rectangle((1055, y1 + 85, 1185, y1 + 125), radius=15, fill=(20, 110, 230))
            draw.text((1075, y1 + 92), "SELECT", fill=(255, 255, 255), font=font_sm)

    draw.rectangle((410, 880, 1180, 980), fill=(225, 232, 240))
    for idx, hp in enumerate(hp_values):
        draw.text((480 + idx * 160, 920), f"{hp}%", fill=(25, 25, 25), font=font_md)

    draw.rectangle((1540, 880, 1840, 975), fill=(245, 70, 145))
    draw.text((1605, 912), "Select Route", fill=(255, 255, 255), font=font_md)
    return img


def _make_event_choice_frame(choices: tuple[str, str] = ("Take Ore", "Escape")) -> Image.Image:
    img = Image.new("RGB", CANONICAL_SIZE, (12, 12, 12))
    draw = ImageDraw.Draw(img)
    font_lg = ImageFont.load_default(size=28)
    draw.rectangle((60, 100, 800, 900), fill=(85, 110, 145))
    for box, text in zip(EVENT_CHOICE_BOXES, choices):
        draw.rectangle((box.x1, box.y1, box.x2, box.y2), fill=(235, 240, 245))
        draw.text((box.x1 + 30, box.y1 + 22), text, fill=(35, 45, 60), font=font_lg)
    return img


def _make_rest_frame() -> Image.Image:
    img = Image.new("RGB", CANONICAL_SIZE, (12, 12, 12))
    draw = ImageDraw.Draw(img)
    font_lg = ImageFont.load_default(size=40)
    font_md = ImageFont.load_default(size=28)
    draw.rectangle((60, 100, 800, 900), fill=(85, 110, 145))
    draw.text((900, 210), "Breather", fill=(255, 255, 255), font=font_lg)
    draw.text((900, 280), "HP +30%", fill=(220, 245, 230), font=font_md)
    draw.rectangle((1535, 880, 1835, 975), fill=(250, 70, 145))
    draw.text((1655, 912), "Next", fill=(255, 255, 255), font=font_md)
    return img


def _make_unknown_frame() -> Image.Image:
    rng = np.random.default_rng(7)
    arr = rng.integers(0, 256, size=(CANONICAL_SIZE[1], CANONICAL_SIZE[0], 3), dtype=np.uint8)
    arr[:, ::2] = (30, 80, 140)
    return Image.fromarray(arr)


def test_find_capture_dir_skips_when_explore_captures_absent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    fake_test_file = tmp_path / "tests" / "test_runner.py"
    fake_test_file.parent.mkdir(parents=True)
    monkeypatch.setattr(sys.modules[__name__], "__file__", str(fake_test_file))

    with pytest.raises(pytest.skip.Exception, match="explore_captures"):
        _find_capture_dir()

    (tmp_path / "explore_captures").mkdir()
    with pytest.raises(AssertionError, match="run_20261127_083507"):
        _find_capture_dir()


def test_full_replay_end_to_end_with_promo_and_tuneup_spillover(
    tmp_path: Path, ocr_engine: OcrEngine
):
    frames = [
        _load_rgb_frame("frame_0001"),  # 0: OUTSIDE_MAZE (Group) -> Quest tab
        _load_rgb_frame("frame_0003"),  # 1: OUTSIDE_MAZE (Quest) -> MAZE DIVE
        _load_rgb_frame("frame_0007"),  # 2: LOBBY (area 20, target 23) -> '>'
        _load_rgb_frame("frame_0009"),  # 3: QUEST_PREP -> Explore
        _load_rgb_frame("frame_0093"),  # 4: COMBAT -> SKIP
        _load_rgb_frame("frame_0387"),  # 5: TRANSITION (white flash, ignored)
        _load_rgb_frame("frame_0032"),  # 6: VICTORY -> Next
        _load_rgb_frame("frame_0167"),  # 7: TRANSITION (washed fade, ignored)
        _load_rgb_frame("frame_0034"),  # 8: SELECT_RELIC -> Double Strike (card 3)
        _load_rgb_frame("frame_0189"),  # 9: SELECT_ROUTE (REST selected, hp=24) -> Select Route
        _load_rgb_frame("frame_0194"),  # 10: REST -> Next
        _load_rgb_frame("frame_0240"),  # 11: EVENT -> Take Ore
        _load_rgb_frame("frame_0243"),  # 12: EVENT outcome -> Next
        _load_rgb_frame("frame_0292"),  # 13: SHOP (disabled in cfg -> Leave)
        _load_rgb_frame("frame_0116"),  # 14: SEARCH_RESULTS -> Next
        _load_rgb_frame("frame_0217"),  # 15: TUNE_UP (Training LvMAX spillover -> Technical Report)
        _load_rgb_frame("frame_0426"),  # 16: TUNE_UP (Ore=0 + toast -> Done)
        _load_rgb_frame("frame_0430"),  # 17: PROMO_POPUP (Flash Relay Sale) -> X
        _load_rgb_frame("frame_0431"),  # 18: PROMO_POPUP (Purchased) -> OK
        _load_rgb_frame("frame_0435"),  # 19: LOBBY Run 2 -> stops cleanly at max_runs=1
    ]
    win_ctrl = FakeWindowController(
        frames,
        client_size=(1280, 675),
        auto_advance_prefixes={5, 7},
    )

    def _on_click(_xy: tuple[int, int]) -> None:
        # Stay on 0426 during Tune-up's post-toast settle capture until Done is clicked.
        if win_ctrl.idx == 16 and _xy != TUNEUP_DONE_PT:
            return
        win_ctrl.advance()

    input_ctrl = RecordingInput(on_click=_on_click)
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0, click_cooldown_sec=0.5),
        start_area=StartAreaConfig(mode="fixed", target_area=23),
        shop=ShopConfig(enabled=False),
        tune_up=TuneUpConfig(
            spend_mode="single",
            tracker_path=str(tmp_path / "tuneup_state.json"),
            priority_queue=[
                TuneUpRule(tab="Mining", item="Mining Rate (Training Report)"),
                TuneUpRule(tab="Mining", item="Mining Rate (Technical Report)"),
            ],
        ),
        runner=RunnerConfig(max_runs=1, stall_timeout_sec=10.0),
    )
    logger = AssistLogger(tmp_path / "logs")
    try:
        runner = MazeRunner(
            cfg,
            win_ctrl,
            input_ctrl,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _sec: None,
            monotonic_fn=lambda: 100.0,
        )
        completed = runner.run_loop(max_steps=40)
    finally:
        logger.close()

    assert completed == 1
    assert runner.completed_runs == 1

    expected_canonical = [
        BOTTOM_NAV_QUEST_PT,         # 0001 Group -> Quest
        QUEST_MAZE_DIVE_PT,          # 0003 Quest -> MAZE DIVE
        LOBBY_ARROW_RIGHT_PT,        # 0007 Start Area 020 -> '>'
        PREP_EXPLORE_PT,             # 0009 Quest Prep -> Explore
        COMBAT_SKIP_BOX.center,      # 0093 Combat -> SKIP
        (1720, 935),                 # 0032 Victory -> Next
        RELIC_CARD_BOXES[2].center,  # 0034 Relic -> Double Strike
        ROUTE_SELECT_BTN_PT,         # 0189 Route -> Select Route (REST)
        (1720, 935),                 # 0194 Rest -> Next
        EVENT_CHOICE_BOXES[0].center,# 0240 Event -> Take Ore
        (1720, 935),                 # 0243 Event outcome -> Next
        SUPPORT_LEAVE_PT,            # 0292 Shop -> Leave
        (1720, 935),                 # 0116 Search Results -> Next
        (906, 512),                  # 0217 Tune-up -> Technical Report (LvMAX spillover)
        TUNEUP_DONE_PT,              # 0426 Tune-up Ore=0 -> Done
        PROMO_CLOSE_X,               # 0430 Flash Relay Sale -> X
        PROMO_OK_CENTER,             # 0431 Purchased -> OK
    ]
    assert input_ctrl.canonical_points == expected_canonical
    assert input_ctrl.scaled_points == [
        scale_client_point(pt, (1280, 675)) for pt in expected_canonical
    ]

    status_txt = (tmp_path / "logs" / "status.log").read_text(encoding="utf-8")
    for keyword in ("Start Area", "SKIP", "Route", "Relic", "Search Results", "Tune-up", "Promo"):
        assert keyword in status_txt, f"Missing {keyword!r} in status.log"


def test_unknown_stall_timeout_saves_png_and_stops_cleanly(
    tmp_path: Path, ocr_engine: OcrEngine
):
    unknown_img = _make_unknown_frame()
    lobby_img = _make_lobby_frame(23)
    # Two UNKNOWN frames (t=0, t=30), then reset on LOBBY (t=40), then UNKNOWN stalling (t=50 -> t=115)
    frames = [unknown_img, unknown_img, lobby_img, unknown_img, unknown_img]
    times = iter([0.0, 30.0, 40.0, 50.0, 115.0])
    win_ctrl = FakeWindowController(frames, auto_advance_prefixes={0, 1, 3})
    input_ctrl = RecordingInput(on_click=lambda _xy: win_ctrl.advance())
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        start_area=StartAreaConfig(mode="current"),
        runner=RunnerConfig(stall_timeout_sec=60.0),
    )
    logger = AssistLogger(tmp_path / "logs")
    try:
        runner = MazeRunner(
            cfg,
            win_ctrl,
            input_ctrl,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _sec: None,
            monotonic_fn=lambda: next(times),
        )
        assert runner.step_once() == "WAIT"   # t=0: unknown_since=0
        assert runner.step_once() == "WAIT"   # t=30: elapsed=30 < 60
        assert runner.unknown_since == 0.0
        lobby_res = runner.step_once()        # t=40: LOBBY resets unknown_since
        assert "Prepare" in lobby_res
        assert runner.unknown_since is None
        assert runner.step_once() == "WAIT"   # t=50: unknown_since=50
        assert runner.step_once() == "STOP"   # t=115: elapsed=65 >= 60 -> save & stop
    finally:
        logger.close()

    stalls = list((tmp_path / "logs" / "stalls").glob("*_unknown.png"))
    assert len(stalls) == 1
    assert input_ctrl.canonical_points == [LOBBY_PREPARE_PT]


def test_hotkeys_f8_pause_resume_and_f9_stop(tmp_path: Path, ocr_engine: OcrEngine):
    lobby_img = _make_lobby_frame(23)
    win_ctrl = FakeWindowController([lobby_img, lobby_img, lobby_img])
    input_ctrl = RecordingInput()
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        start_area=StartAreaConfig(mode="current"),
    )

    # Sequence per step_once poll:
    # Step 1: F8 pressed -> PAUSED
    # Step 2: F8 still held -> stays PAUSED (rising-edge prevents immediate toggle back)
    # Step 3: F8 released -> stays PAUSED
    # Step 4: F8 pressed again -> resumes and clicks Prepare
    # Step 5: F9 pressed -> STOP
    key_states = [
        {0x77: True, 0x78: False},
        {0x77: True, 0x78: False},
        {0x77: False, 0x78: False},
        {0x77: True, 0x78: False},
        {0x77: False, 0x78: True},
    ]
    poll_idx = {"i": 0}

    def _hotkey(vk: int) -> bool:
        idx = min(poll_idx["i"], len(key_states) - 1)
        return key_states[idx].get(vk, False)

    logger = AssistLogger(tmp_path / "logs")
    try:
        runner = MazeRunner(
            cfg,
            win_ctrl,
            input_ctrl,
            ocr_engine,
            logger,
            hotkey_checker=_hotkey,
            sleep_fn=lambda _sec: None,
        )
        assert runner.step_once() == "PAUSED"
        assert runner.paused is True
        poll_idx["i"] = 1
        assert runner.step_once() == "PAUSED"
        assert runner.paused is True
        poll_idx["i"] = 2
        assert runner.step_once() == "PAUSED"
        assert runner.paused is True
        poll_idx["i"] = 3
        res = runner.step_once()
        assert "Prepare" in res
        assert runner.paused is False
        poll_idx["i"] = 4
        assert runner.step_once() == "STOP"
    finally:
        logger.close()

    assert input_ctrl.canonical_points == [LOBBY_PREPARE_PT]

    # Verify Win32 GetAsyncKeyState bitmask wrapper directly
    fake_user32 = SimpleNamespace(
        GetAsyncKeyState=lambda vk: -32768 if vk == 0x77 else (1 if vk == 0x78 else 0)
    )
    checker = make_win32_hotkey_checker(fake_user32)
    assert checker(0x77) is True
    assert checker(0x78) is False  # low-order bit alone is not treated as active down
    assert resolve_hotkey_vk("F8") == 0x77
    assert resolve_hotkey_vk("f9") == 0x78


def test_lobby_start_area_arrows_and_max_adjust_guard(
    tmp_path: Path, ocr_engine: OcrEngine
):
    # Right arrow loop: 20 -> 21 -> 22 -> 23 -> Prepare
    right_frames = [_make_lobby_frame(a) for a in (20, 21, 22, 23)]
    win_r = FakeWindowController(right_frames)
    in_r = RecordingInput(on_click=lambda _xy: win_r.advance())
    cfg_r = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        start_area=StartAreaConfig(mode="fixed", target_area=23),
    )
    logger_r = AssistLogger(tmp_path / "logs_r")
    try:
        runner_r = MazeRunner(
            cfg_r, win_r, in_r, ocr_engine, logger_r,
            hotkey_checker=lambda _vk: False, sleep_fn=lambda _sec: None,
        )
        for _ in range(4):
            runner_r.step_once()
    finally:
        logger_r.close()
    assert in_r.canonical_points == [
        LOBBY_ARROW_RIGHT_PT,
        LOBBY_ARROW_RIGHT_PT,
        LOBBY_ARROW_RIGHT_PT,
        LOBBY_PREPARE_PT,
    ]

    # Left arrow loop: 25 -> 24 -> 23 -> Prepare
    left_frames = [_make_lobby_frame(a) for a in (25, 24, 23)]
    win_l = FakeWindowController(left_frames)
    in_l = RecordingInput(on_click=lambda _xy: win_l.advance())
    logger_l = AssistLogger(tmp_path / "logs_l")
    try:
        runner_l = MazeRunner(
            cfg_r, win_l, in_l, ocr_engine, logger_l,
            hotkey_checker=lambda _vk: False, sleep_fn=lambda _sec: None,
        )
        for _ in range(3):
            runner_l.step_once()
    finally:
        logger_l.close()
    assert in_l.canonical_points == [
        LOBBY_ARROW_LEFT_PT,
        LOBBY_ARROW_LEFT_PT,
        LOBBY_PREPARE_PT,
    ]

    # Max-adjust guard prevents infinite loop if Start Area cannot reach target
    stuck_win = FakeWindowController([_make_lobby_frame(20)])
    stuck_in = RecordingInput()
    logger_s = AssistLogger(tmp_path / "logs_s")
    try:
        runner_s = MazeRunner(
            cfg_r, stuck_win, stuck_in, ocr_engine, logger_s,
            hotkey_checker=lambda _vk: False, sleep_fn=lambda _sec: None,
            max_area_adjust_steps=3,
        )
        assert "Start Area" in runner_s.step_once()
        assert "Start Area" in runner_s.step_once()
        assert "Start Area" in runner_s.step_once()
        assert runner_s.step_once() == "STOP"
    finally:
        logger_s.close()
    assert len(stuck_in.canonical_points) == 3


def test_select_route_select_then_confirm_and_event_low_hp_escape(
    tmp_path: Path, ocr_engine: OcrEngine
):
    route_unselected = _make_route_frame(
        [("BATTLE", True), ("SHOP", False), ("EVENT", False)], [80, 90]
    )
    route_selected = _make_route_frame(
        [("BATTLE", False), ("SHOP", True), ("EVENT", False)], [80, 90]
    )
    route_low_hp = _make_route_frame(
        [("BATTLE", True), ("EVENT", False), ("BATTLE", False)], [20, 85]
    )
    ev_frame = _make_event_choice_frame(("Take Ore", "Escape"))
    rest_frame = _make_rest_frame()

    frames = [route_unselected, route_selected, route_low_hp, ev_frame, rest_frame, ev_frame]

    win_ctrl = FakeWindowController(frames)
    input_ctrl = RecordingInput(on_click=lambda _xy: win_ctrl.advance())
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        route=RouteConfig(priority=["SHOP", "BATTLE"], rest_hp_threshold=60),
        event=EventConfig(priority=["Take Ore", "Escape"], escape_hp_threshold=35),
    )
    logger = AssistLogger(tmp_path / "logs")
    try:
        runner = MazeRunner(
            cfg, win_ctrl, input_ctrl, ocr_engine, logger,
            hotkey_checker=lambda _vk: False, sleep_fn=lambda _sec: None,
        )
        # Step 1: SHOP is unselected -> clicks SHOP card center
        step1 = runner.step_once()
        assert "SHOP" in step1
        # Step 2: SHOP is now selected -> clicks Select Route CTA
        step2 = runner.step_once()
        assert "Confirm" in step2 or "SHOP" in step2
        # Step 3: Route with min_hp=20 (< 35) -> clicks Select Route
        runner.step_once()
        assert runner._last_min_hp_pct == 20
        # Step 4: EVENT after min_hp=20 -> chooses Escape over Take Ore!
        step4 = runner.step_once()
        assert "Escape" in step4
        # Step 5: REST resets cached min_hp
        step5 = runner.step_once()
        assert "Rest" in step5
        assert runner._last_min_hp_pct is None
        # Step 6: EVENT after REST -> chooses Take Ore again!
        step6 = runner.step_once()
        assert "Take Ore" in step6
    finally:
        logger.close()

    assert input_ctrl.canonical_points[0][0] in range(965, 1276)
    assert input_ctrl.canonical_points[0][1] in range(345, 536)
    assert input_ctrl.canonical_points[1] == ROUTE_SELECT_BTN_PT
    assert input_ctrl.canonical_points[3] == EVENT_CHOICE_BOXES[1].center
    assert input_ctrl.canonical_points[4] == (1720, 935)
    assert input_ctrl.canonical_points[5] == EVENT_CHOICE_BOXES[0].center


def test_combat_cooldown_defeat_handling_and_outside_nav(
    tmp_path: Path, ocr_engine: OcrEngine
):
    # Synthetic COMBAT frame with cyan SKIP button and center-area battlefield detail
    combat_img = Image.new("RGB", CANONICAL_SIZE, (40, 50, 75))
    c_draw = ImageDraw.Draw(combat_img)
    font_lg = ImageFont.load_default(size=44)
    c_draw.rectangle((260, 240, 680, 720), fill=(185, 205, 230), outline=(45, 75, 130), width=4)
    c_draw.rectangle((1120, 240, 1620, 720), fill=(195, 95, 115), outline=(45, 25, 35), width=4)
    c_draw.rectangle((1400, 10, 1700, 55), fill=(30, 35, 50))
    c_draw.text((1420, 15), "TURN 01/10", fill=(255, 255, 255), font=font_lg)
    c_draw.rectangle((1715, 65, 1890, 128), fill=(20, 175, 190))
    c_draw.text((1760, 80), "SKIP", fill=(255, 255, 255), font=font_lg)

    # Synthetic VICTORY frame without solid pink CTA (waits for Next fade-in)
    victory_wait_img = Image.new("RGB", CANONICAL_SIZE, (24, 34, 62))
    vw_draw = ImageDraw.Draw(victory_wait_img)
    vw_draw.rectangle((660, 12, 1260, 108), fill=(48, 82, 130), outline=(235, 235, 245), width=3)
    vw_draw.text((830, 34), "VICTORY", fill=(255, 255, 255), font=font_lg)
    vw_draw.rectangle((220, 220, 1450, 740), fill=(215, 225, 240), outline=(90, 140, 200), width=3)

    # Synthetic DEFEAT frame
    defeat_img = Image.new("RGB", CANONICAL_SIZE, (24, 34, 62))
    d_draw = ImageDraw.Draw(defeat_img)
    d_draw.rectangle((140, 120, 1780, 860), fill=(36, 48, 86), outline=(140, 180, 230), width=4)
    d_draw.rectangle((380, 160, 1540, 460), fill=(72, 22, 34), outline=(235, 210, 215), width=4)
    d_draw.text((735, 200), "DEFEAT", fill=(255, 240, 240), font=ImageFont.load_default(size=96))
    d_draw.rectangle((220, 520, 1450, 800), fill=(215, 225, 240), outline=(90, 140, 200), width=3)
    d_draw.rectangle((1540, 830, 1835, 970), fill=(250, 70, 145))
    d_draw.text((1635, 875), "Retire", fill=(255, 255, 255), font=font_lg)

    # Synthetic OUTSIDE_MAZE Home vs Quest
    home_img = Image.new("RGB", CANONICAL_SIZE, (35, 55, 95))
    h_draw = ImageDraw.Draw(home_img)
    h_draw.rectangle((130, 18, 445, 84), fill=(245, 248, 252))
    h_draw.text((165, 28), "Home", fill=(25, 35, 55), font=font_lg)
    h_draw.rectangle((240, 220, 1680, 740), fill=(205, 220, 240), outline=(35, 65, 115), width=4)

    quest_img = Image.new("RGB", CANONICAL_SIZE, (35, 55, 95))
    q_draw = ImageDraw.Draw(quest_img)
    q_draw.rectangle((130, 18, 445, 84), fill=(245, 248, 252))
    q_draw.text((165, 28), "Quest", fill=(25, 35, 55), font=font_lg)
    q_draw.rectangle((240, 220, 1680, 740), fill=(205, 220, 240), outline=(35, 65, 115), width=4)

    now = [10.0]
    win_ctrl = FakeWindowController(
        [home_img, quest_img, combat_img, combat_img, combat_img, victory_wait_img, defeat_img]
    )
    input_ctrl = RecordingInput(on_click=lambda _xy: win_ctrl.advance())
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        combat=CombatConfig(auto_skip=True, skip_retry_sec=1.5, on_defeat="retry"),
    )
    logger = AssistLogger(tmp_path / "logs")
    try:
        runner = MazeRunner(
            cfg, win_ctrl, input_ctrl, ocr_engine, logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _sec: None,
            monotonic_fn=lambda: now[0],
        )
        runner.step_once()  # Home -> BOTTOM_NAV_QUEST_PT
        runner.step_once()  # Quest -> QUEST_MAZE_DIVE_PT
        assert "SKIP" in runner.step_once()  # t=10.0 -> clicks SKIP -> idx becomes 3
        now[0] = 10.5
        assert runner.step_once() == "WAIT"  # t=10.5 < 11.5 -> skips click & no log spam
        now[0] = 12.0
        assert "SKIP" in runner.step_once()  # t=12.0 >= 11.5 -> clicks SKIP -> idx becomes 4
        win_ctrl.idx = 5
        assert runner.step_once() == "WAIT"  # VICTORY without pink Next button waits
        win_ctrl.idx = 6
        res_defeat = runner.step_once()
        assert "Defeat" in res_defeat
    finally:
        logger.close()

    assert input_ctrl.canonical_points == [
        BOTTOM_NAV_QUEST_PT,
        QUEST_MAZE_DIVE_PT,
        COMBAT_SKIP_BOX.center,
        COMBAT_SKIP_BOX.center,
        (1720, 935),
    ]

    # Verify on_defeat="stop" stops cleanly without clicking
    win_stop = FakeWindowController([defeat_img])
    in_stop = RecordingInput()
    cfg_stop = AppConfig(combat=CombatConfig(on_defeat="stop"))
    logger_stop = AssistLogger(tmp_path / "logs_stop")
    try:
        runner_stop = MazeRunner(
            cfg_stop, win_stop, in_stop, ocr_engine, logger_stop,
            hotkey_checker=lambda _vk: False, sleep_fn=lambda _sec: None,
        )
        assert runner_stop.step_once() == "STOP"
    finally:
        logger_stop.close()
    assert in_stop.canonical_points == []


def test_shop_buy_and_support_real_frames(tmp_path: Path, ocr_engine: OcrEngine):
    frames = [
        _load_rgb_frame("frame_0292"),  # SHOP (ore=209 -> buys Vital Core cost 45)
        _load_rgb_frame("frame_0281"),  # SUPPORT_TYPE (enabled=True -> EN)
        _load_rgb_frame("frame_0282"),  # SUPPORT_LIST -> Join 10,062
        _load_rgb_frame("frame_0283"),  # TRANSITION veil -> WAIT
        _load_rgb_frame("frame_0284"),  # SELECT_HELPER -> OK
    ]
    win_ctrl = FakeWindowController(frames, auto_advance_prefixes={3})
    input_ctrl = RecordingInput(on_click=lambda _xy: win_ctrl.advance())
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        shop=ShopConfig(enabled=True, min_ore_keep=100, priority_relics=["Vital Core"]),
        support=SupportConfig(enabled=True, type_priority=["EN", "Agile", "Physical"]),
    )
    logger = AssistLogger(tmp_path / "logs")
    try:
        runner = MazeRunner(
            cfg, win_ctrl, input_ctrl, ocr_engine, logger,
            hotkey_checker=lambda _vk: False, sleep_fn=lambda _sec: None,
        )
        assert "Vital Core" in runner.step_once()
        assert "EN" in runner.step_once().upper()
        assert "Join" in runner.step_once()
        assert runner.step_once() == "WAIT"
        assert "OK" in runner.step_once()
    finally:
        logger.close()

    assert len(input_ctrl.canonical_points) == 4
    assert input_ctrl.canonical_points[-1] == (1702, 947)


def test_cli_dry_run_calibrate_tuneup_and_help(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str], ocr_engine: OcrEngine
):
    # Synthetic Tune-up frame with cards for --calibrate-tuneup and bounded --dry-run
    img = Image.new("RGB", CANONICAL_SIZE, (55, 78, 115))
    draw = ImageDraw.Draw(img)
    font_lg = ImageFont.load_default(size=30)
    font_sm = ImageFont.load_default(size=20)
    draw.rectangle((130, 18, 445, 84), fill=(245, 248, 252))
    draw.text((155, 32), "Tune-up", fill=(30, 35, 45), font=font_lg)
    draw.rectangle((1650, 45, 1860, 108), fill=(240, 245, 250))
    draw.text((1740, 58), "246", fill=(30, 35, 45), font=font_lg)
    draw.rectangle((1650, 152, 1785, 194), fill=(45, 55, 75))
    draw.text((1695, 160), "x10", fill=(255, 255, 255), font=font_sm)
    tx, ty = TUNEUP_TAB_PTS["Daily"]
    draw.rectangle((tx - 80, ty - 35, tx + 80, ty + 35), fill=(25, 145, 245))
    draw.rectangle((295, 815, 625, 870), fill=(235, 240, 245))
    draw.text((310, 830), "Today's Limit: 4/10", fill=(30, 35, 45), font=font_sm)
    slot = TUNEUP_CARD_SLOTS[0]
    draw.rectangle((slot.x1, slot.y1, slot.x2, slot.y2), fill=(215, 225, 240), outline=(30, 45, 75), width=4)
    draw.rectangle((slot.x1 + 16, slot.y1 + 16, slot.x1 + 150, slot.y2 - 16), fill=(35, 50, 80))
    draw.rectangle((slot.x1 + 170, slot.y1 + 8, slot.x2 - 15, slot.y1 + 58), fill=(250, 252, 255))
    draw.text((slot.x1 + 185, slot.y1 + 18), "Aggressive Skill Report I", fill=(30, 35, 45), font=font_sm)
    draw.text((slot.x1 + 185, slot.y1 + 65), "Stock: 12", fill=(40, 45, 55), font=font_sm)
    draw.rectangle((slot.x1 + 435, slot.y1 + 52, slot.x2 - 12, slot.y2 - 14), fill=(248, 82, 158))
    draw.text((slot.x1 + 485, slot.y1 + 66), "Purchase", fill=(255, 255, 255), font=font_sm)
    draw.rectangle((slot.x1 + 490, slot.y1 + 106, slot.x2 - 22, slot.y2 - 20), fill=(40, 45, 55))
    draw.text((slot.x1 + 545, slot.y1 + 114), "20", fill=(255, 255, 255), font=font_sm)

    fake_win = FakeWindowController([img])
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text("runner:\n  max_runs: 3\n", encoding="utf-8")

    monkeypatch.setattr(cli, "GameWindowController", lambda _wcfg: fake_win)
    monkeypatch.setattr(cli, "OcrEngine", lambda: ocr_engine)

    # 1. --calibrate-tuneup prints Ore, Multiplier, Today's Limit, active tab, and cards without clicking
    rc_cal = cli.main([
        "--calibrate-tuneup",
        "--config", str(cfg_path),
        "--log-dir", str(tmp_path / "cal_logs"),
    ])
    assert rc_cal == 0
    cal_out = capsys.readouterr().out
    assert "246" in cal_out
    assert "x10" in cal_out
    assert "4/10" in cal_out
    assert "Daily" in cal_out
    assert "Aggressive Skill Report I" in cal_out

    # 2. --dry-run runs 1 bounded pass with DryRunInputController (exactly 1 planned click on TUNE_UP)
    rc_dry = cli.main([
        "--dry-run",
        "--config", str(cfg_path),
        "--max-runs", "1",
        "--verbose",
        "--log-dir", str(tmp_path / "dry_logs"),
    ])
    assert rc_dry == 0
    dry_status = (tmp_path / "dry_logs" / "status.log").read_text(encoding="utf-8")
    assert "[DRY-RUN] Planned click" in dry_status
    assert dry_status.count("[DRY-RUN] Planned click") == 1
    assert "Tune-up DRY-RUN" in dry_status
    assert fake_win.wake_calls == 2

    # 3. Live CLI path swaps FgFlashInputController and exits cleanly when runner finishes
    built_runners = []

    class StubLiveInput:
        def __init__(self, **_kwargs) -> None:
            pass

        def click_client(self, hwnd, xy, size) -> bool:
            return True

    def _stub_runner(cfg, win_ctrl, input_ctrl, ocr, logger):
        runner = MazeRunner(
            cfg,
            win_ctrl,
            input_ctrl,
            ocr,
            logger,
            hotkey_checker=lambda vk: vk == 0x78,  # immediate F9 stop
            sleep_fn=lambda _sec: None,
        )
        built_runners.append((cfg, input_ctrl, runner))
        return runner

    monkeypatch.setattr(cli, "FgFlashInputController", StubLiveInput)
    monkeypatch.setattr(cli, "MazeRunner", _stub_runner)
    rc_live = cli.main([
        "--config", str(cfg_path),
        "--max-runs", "2",
        "--log-dir", str(tmp_path / "live_logs"),
    ])
    assert rc_live == 0
    assert len(built_runners) == 1
    assert built_runners[0][0].runner.max_runs == 2
    assert isinstance(built_runners[0][1], StubLiveInput)

    # 4. Invalid --max-runs, missing explicit --config, or malformed YAML returns 1 cleanly
    assert cli.main(["--max-runs", "-1", "--log-dir", str(tmp_path / "bad_logs")]) == 1
    assert cli.main(["--config", str(tmp_path / "missing.yaml"), "--log-dir", str(tmp_path / "bad2")]) == 1
    malformed_cfg = tmp_path / "malformed.yaml"
    malformed_cfg.write_text("window:\n  dry_run: [unclosed\n", encoding="utf-8")
    capsys.readouterr()
    assert cli.main(["--config", str(malformed_cfg), "--log-dir", str(tmp_path / "bad3")]) == 1
    bad_err = capsys.readouterr().err
    assert "Error loading config" in bad_err

    # 5. python -m muvluv_assist.cli --help prints cleanly
    src_dir = str(Path(__file__).resolve().parents[1] / "src")
    proc = subprocess.run(
        [sys.executable, "-m", "muvluv_assist.cli", "--help"],
        env={**os.environ, "PYTHONPATH": src_dir},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    for flag in ("--config", "--dry-run", "--max-runs", "--calibrate-tuneup", "--verbose"):
        assert flag in proc.stdout

    # 6. Window wake failure returns 1 cleanly in both --calibrate-tuneup and normal mode
    class BrokenWindowCtrl:
        def wake_and_send_back(self, max_attempts: int = 3):
            raise RuntimeError("Target window not found")

    monkeypatch.setattr(cli, "GameWindowController", lambda _wcfg: BrokenWindowCtrl())
    assert cli.main(["--calibrate-tuneup", "--log-dir", str(tmp_path / "err1")]) == 1
    assert cli.main(["--dry-run", "--log-dir", str(tmp_path / "err2")]) == 1


def test_window_missing_capture_fail_and_unreadable_lobby_area_stall_and_ctrl_c(
    tmp_path: Path, ocr_engine: OcrEngine
):
    # 1. Missing window stalls after stall_timeout_sec
    class MissingWindowCtrl:
        def find_window(self):
            return None

        def capture_rgb(self, hwnd: int):
            return None

    times = iter([0.0, 65.0])
    logger1 = AssistLogger(tmp_path / "logs1")
    try:
        r1 = MazeRunner(
            AppConfig(runner=RunnerConfig(stall_timeout_sec=60.0)),
            MissingWindowCtrl(),
            RecordingInput(),
            ocr_engine,
            logger1,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _sec: None,
            monotonic_fn=lambda: next(times),
        )
        assert r1.step_once() == "WAIT"
        assert r1.step_once() == "STOP"
    finally:
        logger1.close()

    # 2. Unreadable LOBBY area in fixed mode accumulates stall timer and saves PNG
    blank_lobby = Image.new("RGB", CANONICAL_SIZE, (22, 46, 98))
    b_draw = ImageDraw.Draw(blank_lobby)
    b_draw.rectangle((130, 18, 445, 84), fill=(245, 248, 252))
    b_draw.text((160, 28), "Maze Dive", fill=(30, 40, 60), font=ImageFont.load_default(size=44))
    b_draw.rectangle((240, 220, 1180, 720), fill=(215, 225, 240), outline=(45, 75, 130), width=4)
    b_draw.rectangle((1300, 265, 1735, 425), fill=(240, 244, 250))
    b_draw.rectangle((1540, 810, 1840, 960), fill=(245, 70, 145))

    times2 = iter([10.0, 75.0])
    logger2 = AssistLogger(tmp_path / "logs2")
    try:
        r2 = MazeRunner(
            AppConfig(
                start_area=StartAreaConfig(mode="fixed", target_area=23),
                runner=RunnerConfig(stall_timeout_sec=60.0),
            ),
            FakeWindowController([blank_lobby]),
            RecordingInput(),
            ocr_engine,
            logger2,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _sec: None,
            monotonic_fn=lambda: next(times2),
        )
        assert r2.step_once() == "WAIT"
        assert r2.step_once() == "STOP"
    finally:
        logger2.close()
    assert len(list((tmp_path / "logs2" / "stalls").glob("*_lobby_area_unreadable.png"))) == 1

    # 3. KeyboardInterrupt during run_loop stops cleanly
    logger3 = AssistLogger(tmp_path / "logs3")
    try:
        def _raise_kb(_sec: float) -> None:
            raise KeyboardInterrupt

        r3 = MazeRunner(
            AppConfig(window=WindowConfig(screenshot_interval_sec=0.5)),
            FakeWindowController([_make_lobby_frame(23)]),
            RecordingInput(),
            ocr_engine,
            logger3,
            hotkey_checker=lambda _vk: False,
            sleep_fn=_raise_kb,
        )
        assert r3.run_loop() == 0
        assert r3.stopped is True
    finally:
        logger3.close()


def _make_tuneup_frame(ore: int, mult: str = "x1") -> Image.Image:
    img = Image.new("RGB", CANONICAL_SIZE, (55, 78, 115))
    draw = ImageDraw.Draw(img)
    font_lg = ImageFont.load_default(size=30)
    font_sm = ImageFont.load_default(size=20)
    draw.rectangle((130, 18, 445, 84), fill=(245, 248, 252))
    draw.text((155, 32), "Tune-up", fill=(30, 35, 45), font=font_lg)
    draw.rectangle((1650, 45, 1860, 108), fill=(240, 245, 250))
    draw.text((1740, 58), str(ore), fill=(30, 35, 45), font=font_lg)
    draw.rectangle((1650, 152, 1785, 194), fill=(45, 55, 75))
    draw.text((1695, 160), mult, fill=(255, 255, 255), font=font_sm)
    tx, ty = TUNEUP_TAB_PTS["Mining"]
    draw.rectangle((tx - 80, ty - 35, tx + 80, ty + 35), fill=(25, 145, 245))
    slot = TUNEUP_CARD_SLOTS[0]
    draw.rectangle((slot.x1, slot.y1, slot.x2, slot.y2), fill=(215, 225, 240), outline=(30, 45, 75), width=4)
    draw.rectangle((slot.x1 + 16, slot.y1 + 16, slot.x1 + 150, slot.y2 - 16), fill=(35, 50, 80))
    draw.rectangle((slot.x1 + 170, slot.y1 + 8, slot.x2 - 15, slot.y1 + 58), fill=(250, 252, 255))
    draw.text((slot.x1 + 185, slot.y1 + 18), "Mining Rate (Funds)", fill=(30, 35, 45), font=font_sm)
    draw.text((slot.x1 + 185, slot.y1 + 65), "Lv1/20", fill=(40, 45, 55), font=font_sm)
    draw.rectangle((slot.x1 + 435, slot.y1 + 52, slot.x2 - 12, slot.y2 - 14), fill=(248, 82, 158))
    draw.text((slot.x1 + 485, slot.y1 + 66), "Power-up", fill=(255, 255, 255), font=font_sm)
    draw.rectangle((slot.x1 + 490, slot.y1 + 106, slot.x2 - 22, slot.y2 - 20), fill=(40, 45, 55))
    draw.text((slot.x1 + 545, slot.y1 + 114), "8", fill=(255, 255, 255), font=font_sm)
    return img


def test_tuneup_hotkeys_f8_pause_blocks_and_f9_stops_cleanly(
    tmp_path: Path, ocr_engine: OcrEngine
):
    # A. F8 pause inside TUNE_UP blocks capture/clicks until F8 resumes
    tune_246 = _make_tuneup_frame(246)
    tune_0 = _make_tuneup_frame(0)

    class CountingWindowCtrl(FakeWindowController):
        def __init__(self, frames: list[Image.Image]) -> None:
            super().__init__(frames)
            self.capture_calls = 0

        def capture_rgb(self, hwnd: int) -> Image.Image | None:
            self.capture_calls += 1
            return super().capture_rgb(hwnd)

    win_pause = CountingWindowCtrl([tune_246, tune_0])
    in_pause = RecordingInput(on_click=lambda _xy: win_pause.advance())
    cfg_tune = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        tune_up=TuneUpConfig(
            spend_mode="single",
            tracker_path=str(tmp_path / "tuneup_state.json"),
            priority_queue=[TuneUpRule(tab="Mining", item="Mining Rate (Funds)")],
        ),
    )

    #step_once poll -> False; _capture_tuneup_bgr poll 1 -> F8 down (paused);
    #sleep tick 1 -> F8 released (still paused); sleep tick 2 -> F8 down (resumed!)
    hotkey_events = [False, True, False, True]
    idx_state = {"i": 0, "sleeps": 0, "captures_while_paused": 0}

    def _hotkey_pause(vk: int) -> bool:
        if vk != 0x77:
            return False
        pos = idx_state["i"]
        return hotkey_events[pos] if pos < len(hotkey_events) else False

    runner_box: list[MazeRunner] = []

    def _sleep_pause(_sec: float) -> None:
        idx_state["sleeps"] += 1
        if runner_box and runner_box[0].paused:
            idx_state["captures_while_paused"] = win_pause.capture_calls
        if idx_state["i"] + 1 < len(hotkey_events):
            idx_state["i"] += 1

    def _capture_wrapper(orig_capture):
        def _inner(hwnd: int):
            if runner_box and runner_box[0].paused:
                raise AssertionError("capture_rgb must not be called while paused in TUNE_UP")
            return orig_capture(hwnd)
        return _inner

    win_pause.capture_rgb = _capture_wrapper(win_pause.capture_rgb)  # type: ignore[method-assign]

    logger_p = AssistLogger(tmp_path / "logs_p")
    try:
        r_p = MazeRunner(
            cfg_tune,
            win_pause,
            in_pause,
            ocr_engine,
            logger_p,
            hotkey_checker=_hotkey_pause,
            sleep_fn=_sleep_pause,
        )
        runner_box.append(r_p)
        # Advance hotkey index right after step_once()'s initial _poll_hotkeys
        orig_step_poll = r_p._poll_hotkeys

        def _poll_advance() -> None:
            orig_step_poll()
            if idx_state["i"] == 0:
                idx_state["i"] = 1

        r_p._poll_hotkeys = _poll_advance  # type: ignore[method-assign]
        res = r_p.step_once()
        assert "Tune-up complete" in res
        assert idx_state["sleeps"] >= 2
        assert r_p.paused is False
        assert TUNEUP_DONE_PT in in_pause.canonical_points
    finally:
        logger_p.close()

    # B. F9 stop inside TUNE_UP returns "STOP" cleanly without claiming ore=-1 or clicking Done
    win_stop = FakeWindowController([tune_246])
    in_stop = RecordingInput()
    stop_state = {"step_done": False}

    def _hotkey_stop(vk: int) -> bool:
        return vk == 0x78 and stop_state["step_done"]

    logger_s = AssistLogger(tmp_path / "logs_s")
    try:
        r_s = MazeRunner(
            cfg_tune,
            win_stop,
            in_stop,
            ocr_engine,
            logger_s,
            hotkey_checker=_hotkey_stop,
            sleep_fn=lambda _sec: None,
        )
        orig_poll_s = r_s._poll_hotkeys

        def _poll_stop_after_step() -> None:
            orig_poll_s()
            stop_state["step_done"] = True

        r_s._poll_hotkeys = _poll_stop_after_step  # type: ignore[method-assign]
        assert r_s.step_once() == "STOP"
        assert r_s.stopped is True
    finally:
        logger_s.close()

    assert TUNEUP_DONE_PT not in in_stop.canonical_points
    status_s = (tmp_path / "logs_s" / "status.log").read_text(encoding="utf-8")
    assert "ore=-1" not in status_s.lower()


def test_iconic_wake_failure_routes_through_capture_failed_stall(
    tmp_path: Path, ocr_engine: OcrEngine
):
    class IconicFailingWindowCtrl:
        def __init__(self) -> None:
            self.calls = 0

        def find_window(self) -> WindowInfo:
            return WindowInfo(
                hwnd=101,
                pid=3960,
                title="MUV-LUV GIRLS GARDEN X",
                iconic=True,
                foreground=False,
                client_size=CANONICAL_SIZE,
            )

        def wake_and_send_back(self, max_attempts: int = 3):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("Window failed to render non-black")
            raise OSError("Window handle invalid")

        def capture_rgb(self, hwnd: int):
            raise AssertionError("capture_rgb should not run when iconic wake fails")

    times = iter([0.0, 65.0])
    logger = AssistLogger(tmp_path / "logs")
    try:
        runner = MazeRunner(
            AppConfig(runner=RunnerConfig(stall_timeout_sec=60.0)),
            IconicFailingWindowCtrl(),
            RecordingInput(),
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _sec: None,
            monotonic_fn=lambda: next(times),
        )
        assert runner.step_once() == "WAIT"
        assert runner.unknown_since == 0.0
        assert runner.step_once() == "STOP"
        assert runner.stopped is True
    finally:
        logger.close()

    status_txt = (tmp_path / "logs" / "status.log").read_text(encoding="utf-8")
    assert "CAPTURE_FAILED" in status_txt


def test_f8_pause_resets_unknown_since_and_prevents_post_resume_stall(
    tmp_path: Path, ocr_engine: OcrEngine
):
    unknown_img = _make_unknown_frame()
    win_ctrl = FakeWindowController([unknown_img])
    input_ctrl = RecordingInput()
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        runner=RunnerConfig(stall_timeout_sec=60.0),
    )

    now = [0.0]
    f8_down = [False]
    logger = AssistLogger(tmp_path / "logs")
    try:
        runner = MazeRunner(
            cfg,
            win_ctrl,
            input_ctrl,
            ocr_engine,
            logger,
            hotkey_checker=lambda vk: vk == 0x77 and f8_down[0],
            sleep_fn=lambda _sec: None,
            monotonic_fn=lambda: now[0],
        )
        # t=0: UNKNOWN sets unknown_since = 0.0
        assert runner.step_once() == "WAIT"
        assert runner.unknown_since == 0.0

        # t=10: F8 pauses and resets unknown_since
        now[0] = 10.0
        f8_down[0] = True
        assert runner.step_once() == "PAUSED"
        assert runner.paused is True
        assert runner.unknown_since is None

        # t=150: release F8 while still paused (> stall_timeout_sec later)
        now[0] = 150.0
        f8_down[0] = False
        assert runner.step_once() == "PAUSED"
        assert runner.paused is True

        # t=200: F8 resumes on UNKNOWN -> starts fresh stall timer instead of immediate STOP
        now[0] = 200.0
        f8_down[0] = True
        assert runner.step_once() == "WAIT"
        assert runner.paused is False
        assert runner.stopped is False
        assert runner.unknown_since == 200.0

        # t=230: still < 60s since resume
        now[0] = 230.0
        f8_down[0] = False
        assert runner.step_once() == "WAIT"

        # t=265: >= 60s since resume -> stops cleanly
        now[0] = 265.0
        assert runner.step_once() == "STOP"
        assert runner.stopped is True
    finally:
        logger.close()


def test_empty_route_polls_resets_on_leaving_select_route(
    tmp_path: Path, ocr_engine: OcrEngine
):
    empty_route = _make_route_frame([], [80, 90])
    rest_frame = _make_rest_frame()
    win_ctrl = FakeWindowController(
        [empty_route, empty_route, rest_frame, empty_route, empty_route, empty_route]
    )
    input_ctrl = RecordingInput(on_click=lambda _xy: win_ctrl.advance())
    cfg = AppConfig(window=WindowConfig(screenshot_interval_sec=0.0))

    logger = AssistLogger(tmp_path / "logs")
    try:
        runner = MazeRunner(
            cfg,
            win_ctrl,
            input_ctrl,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _sec: None,
        )
        # First SELECT_ROUTE sees 2 empty polls (no fallback click yet)
        assert runner.step_once() == "WAIT"
        assert runner._empty_route_polls == 1
        win_ctrl.advance()
        assert runner.step_once() == "WAIT"
        assert runner._empty_route_polls == 2
        win_ctrl.advance()

        # Settled REST frame transitions away from SELECT_ROUTE -> resets _empty_route_polls
        assert runner.step_once() == "Rest -> Next"
        assert runner._empty_route_polls == 0

        # Subsequent SELECT_ROUTE requires 3 fresh empty polls before fallback click
        assert runner.step_once() == "WAIT"
        assert runner._empty_route_polls == 1
        win_ctrl.advance()
        assert runner.step_once() == "WAIT"
        assert runner._empty_route_polls == 2
        win_ctrl.advance()
        res = runner.step_once()
        assert "fallback" in res.lower()
        assert runner._empty_route_polls == 0
    finally:
        logger.close()

    assert input_ctrl.canonical_points == [(1720, 935), ROUTE_SELECT_BTN_PT]


def test_rest_two_phase_and_repeated_action_stall_guard(
    tmp_path: Path, ocr_engine: OcrEngine
):
    from muvluv_assist.vision.roi import EVENT_CHOICE_BOXES

    capture_dir = _find_capture_dir()
    rest_choice = Image.open(capture_dir / "frame_0191_083823_306.png").convert("RGB")
    rest_next = Image.open(capture_dir / "frame_0194_083825_454.png").convert("RGB")

    win_ctrl = FakeWindowController([rest_choice, rest_next])
    input_ctrl = RecordingInput(on_click=lambda _xy: win_ctrl.advance())
    cfg = AppConfig(window=WindowConfig(screenshot_interval_sec=0.0))

    logger = AssistLogger(tmp_path / "logs1")
    try:
        runner = MazeRunner(
            cfg,
            win_ctrl,
            input_ctrl,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _sec: None,
        )
        assert runner.step_once() == "Rest -> Rest"
        assert runner.step_once() == "Rest -> Next"
    finally:
        logger.close()

    assert input_ctrl.canonical_points == [EVENT_CHOICE_BOXES[0].center, (1720, 935)]

    # Verify repeated identical non-combat action stops cleanly after 25 repeats and saves a stall PNG.
    stuck_win = FakeWindowController([rest_choice] * 30)
    stuck_input = RecordingInput()
    logger2 = AssistLogger(tmp_path / "logs2")
    try:
        runner2 = MazeRunner(
            cfg,
            stuck_win,
            stuck_input,
            ocr_engine,
            logger2,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _sec: None,
        )
        runner2.run_loop(max_steps=40)
        assert runner2.stopped is True
        assert len(stuck_input.canonical_points) == 25
        assert list((tmp_path / "logs2" / "stalls").glob("*_stuck_rest.png"))
    finally:
        logger2.close()


def test_title_signin_home_quest_pathing_into_lobby(tmp_path: Path, ocr_engine: OcrEngine):
    from PIL import ImageFont

    font_lg = ImageFont.load_default(size=44)

    def _make_signin_error() -> Image.Image:
        img = Image.new("RGB", (1920, 1013), (95, 95, 95))
        draw = ImageDraw.Draw(img)
        draw.rectangle((450, 190, 1470, 275), fill=(15, 135, 245))
        draw.text((780, 210), "Sign in failed", fill=(255, 255, 255), font=font_lg)
        draw.rectangle((450, 275, 1470, 820), fill=(242, 244, 248))
        draw.text((620, 460), "Connection failed", fill=(210, 40, 40), font=font_lg)
        return img

    def _make_title() -> Image.Image:
        img = Image.new("RGB", (1920, 1013), (75, 55, 85))
        draw = ImageDraw.Draw(img)
        draw.rectangle((600, 160, 1320, 780), fill=(245, 200, 215))
        draw.rectangle((180, 20, 620, 140), fill=(245, 240, 248))
        draw.text((200, 50), "MUV-LUV GIRLS", fill=(20, 20, 30), font=font_lg)
        draw.text((200, 95), "GARDEN X", fill=(20, 20, 30), font=font_lg)
        draw.rectangle((540, 815, 1380, 925), fill=(220, 90, 145))
        draw.text((700, 845), "TOUCH TO START", fill=(255, 255, 255), font=font_lg)
        return img

    def _make_home() -> Image.Image:
        img = Image.new("RGB", (1920, 1013), (85, 115, 155))
        draw = ImageDraw.Draw(img)
        draw.rectangle((600, 160, 1400, 820), fill=(245, 225, 235))
        draw.rectangle((140, 15, 620, 115), fill=(240, 245, 252))
        draw.text((155, 40), "Rhine RANK 33 Total Power", fill=(20, 40, 70), font=font_lg)
        return img

    def _make_quest() -> Image.Image:
        img = Image.new("RGB", (1920, 1013), (185, 165, 195))
        draw = ImageDraw.Draw(img)
        draw.rectangle((120, 160, 1050, 780), fill=(40, 60, 100))
        draw.rectangle((1420, 160, 1820, 440), fill=(240, 245, 250))
        draw.rectangle((140, 15, 420, 70), fill=(245, 245, 250))
        draw.text((165, 22), "Quest", fill=(25, 35, 55), font=ImageFont.load_default(size=32))
        return img

    win_ctrl = FakeWindowController([_make_signin_error(), _make_title(), _make_home(), _make_quest()])
    input_ctrl = RecordingInput(on_click=lambda _xy: win_ctrl.advance())
    cfg = AppConfig(window=WindowConfig(screenshot_interval_sec=0.0))

    logger = AssistLogger(tmp_path / "logs")
    try:
        runner = MazeRunner(
            cfg,
            win_ctrl,
            input_ctrl,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _sec: None,
        )
        assert runner.step_once() == "Title -> Close sign-in error"
        assert runner.step_once() == "Title -> Touch to Start"
        assert runner.step_once() == "Nav -> Quest tab"
        assert runner.step_once() == "Nav -> MAZE DIVE"
    finally:
        logger.close()

    assert input_ctrl.canonical_points == [
        (960, 760),
        (960, 870),
        BOTTOM_NAV_QUEST_PT,
        QUEST_MAZE_DIVE_PT,
    ]


def test_maze_mode_normal_overlay_and_transient_click_error(
    tmp_path: Path, ocr_engine: OcrEngine
):
    from PIL import ImageFont

    font_lg = ImageFont.load_default(size=44)
    img = Image.new("RGB", (1920, 1013), (65, 75, 95))
    draw = ImageDraw.Draw(img)
    # Top-right white X matching PROMO_CLOSE_X region
    draw.line((1805, 62, 1857, 108), fill=(255, 255, 255), width=12)
    draw.line((1805, 108, 1857, 62), fill=(255, 255, 255), width=12)
    # Left NORMAL card label inside _MAZE_MODE_NORMAL_BOX (485, 690, 945, 815)
    draw.rectangle((485, 185, 945, 815), fill=(235, 242, 250))
    draw.text((545, 735), "NORMAL", fill=(10, 120, 210), font=font_lg)

    win_ctrl = FakeWindowController([img, img])
    calls = {"n": 0}

    class FlakyInput:
        def click_client(self, hwnd, xy, client_size):
            calls["n"] += 1
            if calls["n"] == 1:
                raise OSError("Failed to set foreground window")
            return True

    logger = AssistLogger(tmp_path / "logs")
    try:
        runner = MazeRunner(
            AppConfig(window=WindowConfig(screenshot_interval_sec=0.0)),
            win_ctrl,
            FlakyInput(),
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _sec: None,
        )
        # First attempt hits transient OSError -> WAIT without crashing
        assert runner.step_once() == "WAIT"
        # Second attempt succeeds -> clicks NORMAL card
        assert runner.step_once() == "Nav -> Maze Mode NORMAL"
    finally:
        logger.close()


def test_progression_mode_auto_starts_from_lobby_area_and_advances_on_win_only(
    tmp_path: Path, ocr_engine: OcrEngine
):
    from muvluv_assist.config import StartAreaConfig

    lobby_27 = _make_lobby_frame(27)
    lobby_28 = _make_lobby_frame(28)

    font_lg = ImageFont.load_default(size=44)
    font_hdr = ImageFont.load_default(size=36)
    search_res = Image.new("RGB", CANONICAL_SIZE, (22, 46, 98))
    sr_draw = ImageDraw.Draw(search_res)
    sr_draw.rectangle((660, 20, 1260, 100), fill=(245, 248, 252))
    sr_draw.text((760, 36), "SEARCH RESULTS", fill=(30, 40, 60), font=font_hdr)
    sr_draw.rectangle((400, 220, 1520, 760), fill=(245, 248, 252))
    sr_draw.rectangle((1540, 810, 1840, 960), fill=(245, 70, 145))
    sr_draw.text((1640, 865), "Next", fill=(255, 255, 255), font=font_lg)

    defeat_frame = Image.new("RGB", CANONICAL_SIZE, (22, 46, 98))
    df_draw = ImageDraw.Draw(defeat_frame)
    df_draw.rectangle((660, 20, 1260, 100), fill=(245, 248, 252))
    df_draw.text((860, 36), "DEFEAT", fill=(30, 40, 60), font=font_hdr)
    df_draw.rectangle((400, 220, 1520, 760), fill=(245, 248, 252))
    df_draw.rectangle((1540, 810, 1840, 960), fill=(245, 70, 145))
    df_draw.text((1640, 865), "Next", fill=(255, 255, 255), font=font_lg)

    # Progression with target_area=0 adopts 27 on Run #1 -> completes run -> advances target to 28
    # -> clicks '>' on Lobby(27) -> reaches 28 -> clicks Prepare -> Defeat keeps target at 28.
    win_ctrl = FakeWindowController(
        [lobby_27, search_res, lobby_27, lobby_28, defeat_frame, lobby_28]
    )
    input_ctrl = RecordingInput(on_click=lambda _xy: win_ctrl.advance())
    cfg = AppConfig(
        window=WindowConfig(screenshot_interval_sec=0.0),
        start_area=StartAreaConfig(mode="progression", target_area=0),
    )

    logger = AssistLogger(tmp_path / "logs")
    try:
        runner = MazeRunner(
            cfg,
            win_ctrl,
            input_ctrl,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _sec: None,
        )
        assert runner.step_once() == "Lobby -> Prepare"
        assert runner._progression_target_area == 27
        assert runner.step_once() == "Search Results -> Next"
        assert runner.step_once() == "Start Area 027 -> 028 (>)"
        assert runner._progression_target_area == 28
        assert runner.step_once() == "Lobby -> Prepare"
        assert runner.step_once() == "Defeat -> retry"
        assert runner.step_once() == "Lobby -> Prepare"
        assert runner._progression_target_area == 28
    finally:
        logger.close()


def test_tuneup_exit_confirmation_clicks_ok_without_rerunning_session(
    tmp_path: Path, ocr_engine: OcrEngine
):
    tuneup_frame = _make_tuneup_frame(524)

    confirm_frame = _make_tuneup_frame(524)
    d = ImageDraw.Draw(confirm_frame)
    font_md = ImageFont.load_default(size=32)
    d.rectangle((520, 220, 1400, 780), fill=(245, 248, 252))
    d.text((620, 435), "Quit with Tatsumiya Ore remaining?", fill=(40, 50, 65), font=font_md)
    d.rectangle((975, 725, 1275, 795), fill=(245, 70, 145))
    d.text((1095, 745), "OK", fill=(255, 255, 255), font=font_md)

    lobby_frame = _make_lobby_frame(50)

    class _CountingSpender:
        def __init__(self) -> None:
            self.calls = 0

        def run_spend_session(self, _hwnd, _client_size, _capture_fn) -> int:
            self.calls += 1
            win_ctrl.advance()
            return 524

    win_ctrl = FakeWindowController([tuneup_frame, confirm_frame, lobby_frame])
    input_ctrl = RecordingInput(on_click=lambda _xy: win_ctrl.advance())
    spender = _CountingSpender()
    logger = AssistLogger(tmp_path / "logs")
    try:
        runner = MazeRunner(
            AppConfig(window=WindowConfig(screenshot_interval_sec=0.0)),
            win_ctrl,
            input_ctrl,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _sec: None,
            tuneup_spender=spender,  # type: ignore[arg-type]
        )
        assert runner.step_once() == "Tune-up complete (ore=524)"
        assert runner.step_once() == "Tune-up -> confirm exit"
        assert spender.calls == 1
        assert [xy for _, xy, _ in input_ctrl.clicks] == [(1125, 760)]
        assert runner.step_once() == "Lobby -> Prepare"
        assert runner._tuneup_done_for_run is False
    finally:
        logger.close()


def test_maze_direct_bridge_skip_fallback_and_pacing(tmp_path: Path, ocr_engine: OcrEngine, monkeypatch):
    import numpy as np
    from muvluv_assist.vision.roi import COMBAT_SKIP_BOX

    monkeypatch.setattr("muvluv_assist.maze.runner.has_skip_button", lambda _b: True)
    combat_bgr = np.zeros((1013, 1920, 3), dtype=np.uint8)
    combat_img = Image.fromarray(combat_bgr)

    class BridgeInput(RecordingInput):
        def __init__(self, skip_res):
            super().__init__()
            self.skip_res = skip_res
            self.skip_calls = 0

        def trigger_battle_skip(self):
            self.skip_calls += 1
            return self.skip_res

    sleeps: list[float] = []
    now_t = [10.0]

    def _mono():
        return now_t[0]

    # 1. trigger_battle_skip returns skipped=True -> skips COMBAT_SKIP_BOX click
    inp_ok = BridgeInput({"ok": True, "skipped": True, "reason": "HandleSkipAction"})
    logger1 = AssistLogger(tmp_path / "l1")
    try:
        r1 = MazeRunner(
            AppConfig(window=WindowConfig(bypass_skip_lock=True, min_battle_interval_sec=3.0)),
            FakeWindowController([combat_img]),
            inp_ok,
            ocr_engine,
            logger1,
            hotkey_checker=lambda _vk: False,
            sleep_fn=sleeps.append,
            monotonic_fn=_mono,
        )
        assert r1._handle_combat(combat_bgr, 1, (1920, 1013), 10.0) == "Combat -> SKIP"
        assert inp_ok.skip_calls == 1
        assert inp_ok.clicks == []

        # Pacing enforcement: last_battle_at=10.0, now=11.2, min_interval=3.0 -> sleeps ~1.8s
        r1._last_battle_at = 10.0
        now_t[0] = 11.2
        r1._enforce_battle_pacing()
        assert len(sleeps) == 1 and abs(sleeps[0] - 1.8) < 1e-6
    finally:
        logger1.close()

    # 2. trigger_battle_skip returns skipped=False -> falls back to COMBAT_SKIP_BOX click
    inp_fb = BridgeInput({"ok": True, "skipped": False, "reason": "Not in active battle"})
    logger2 = AssistLogger(tmp_path / "l2")
    try:
        r2 = MazeRunner(
            AppConfig(window=WindowConfig(bypass_skip_lock=True)),
            FakeWindowController([combat_img]),
            inp_fb,
            ocr_engine,
            logger2,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        assert r2._handle_combat(combat_bgr, 1, (1920, 1013), 20.0) == "Combat -> SKIP"
        assert inp_fb.skip_calls == 1
        assert len(inp_fb.clicks) == 1
        assert inp_fb.clicks[0][1] == COMBAT_SKIP_BOX.center
    finally:
        logger2.close()


def test_maze_hybrid_live_state_override_and_ocr_fallback(tmp_path: Path, ocr_engine: OcrEngine):
    import numpy as np
    from muvluv_assist.maze.tuneup import TuneUpSpender
    from muvluv_assist.vision.roi import RELIC_CARD_BOXES

    class LiveStateInput(RecordingInput):
        def __init__(self, state_payload):
            super().__init__()
            self.state_payload = state_payload
            self.state_calls = 0

        def get_state(self):
            self.state_calls += 1
            return self.state_payload

    relic_frame = _load_rgb_frame("frame_0034")
    state_ok = {
        "ok": True,
        "maze": {"area": 49, "ore": 777, "relic_ids": [101, 102, 103], "tuneup_levels": {}},
    }
    inp = LiveStateInput(state_ok)
    logger = AssistLogger(tmp_path / "hybrid")
    try:
        r = MazeRunner(
            AppConfig(
                relic_priority=["Reflect"],
                window=WindowConfig(screenshot_interval_sec=0.0),
                tune_up=TuneUpConfig(use_tracker=False),
            ),
            FakeWindowController([relic_frame]),
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        r._relic_names_by_id = {101: "Other", 102: "Reflect", 103: "Burst"}
        desc = r.step_once()
        assert inp.state_calls == 1  # cached once per tick
        assert r.current_area == 49
        assert "Reflect (MemoryDB)" in desc
        assert inp.clicks[0][1] == RELIC_CARD_BOXES[1].center

        # TuneUpSpender.read_ore uses live Ore over OCR, and falls back when None
        sp = TuneUpSpender(TuneUpConfig(use_tracker=False), ocr_engine, inp, logger)
        blank = np.zeros((1013, 1920, 3), dtype=np.uint8)
        assert sp.read_ore(blank) == 777
        inp.state_payload = None
        assert sp.read_ore(blank) is None
    finally:
        logger.close()


def test_ui_graph_resolution_and_area_zero_guard(tmp_path: Path, ocr_engine: OcrEngine):
    from muvluv_assist.maze.ui_graph import resolve_ui_graph

    ui_payload = {
        "ok": True,
        "active_screen": "Lobby",
        "buttons": [
            {"name": "Button Variant Preparation (1)", "path": "Panel/Buttons/PreparationButtonContainer/Button Variant Preparation (1)", "text": "Prepare", "x": 1669, "y": 835, "interactable": True},
            {"name": "Button Variant TuneUp (1)", "path": "Panel/Buttons/Button Variant TuneUp (1)", "text": "Tune-up Status", "x": 1152, "y": 835, "interactable": True},
        ],
    }
    match = resolve_ui_graph(ui_payload, {"in_battle": False})
    assert match.state == ScreenState.LOBBY
    assert match.buttons["prepare"] == (1669, 835)

    # Verify area=0 from /state does NOT clobber Lobby OCR area
    lobby_frame = _load_rgb_frame("frame_0007")
    class ZeroAreaInput(RecordingInput):
        def get_state(self):
            return {"ok": True, "maze": {"area": 0, "ore": 50}}
        def get_ui(self):
            return ui_payload

    inp = ZeroAreaInput()
    logger = AssistLogger(tmp_path / "zero_area")
    try:
        r = MazeRunner(
            AppConfig(start_area=StartAreaConfig(mode="fixed", target_area=20), window=WindowConfig(screenshot_interval_sec=0.0)),
            FakeWindowController([lobby_frame]),
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        res = r.step_once()
        assert r.current_area == 20
        assert res == "Lobby -> Prepare"
        assert inp.clicks[0][1] == (1669, 835)  # clicked via UI graph!
        status_text = (tmp_path / "zero_area" / "status.log").read_text(encoding="utf-8")
        assert "[OCR/UI]" in status_text
    finally:
        logger.close()


def test_ui_graph_reward_modal_over_lobby_and_arrow_directions(
    tmp_path: Path, ocr_engine: OcrEngine
):
    from muvluv_assist.maze.ui_graph import resolve_ui_graph

    modal_over_lobby_payload = {
        "ok": True,
        "active_screen": "Home",
        "buttons": [
            {
                "name": "Button Variant RightArrow",
                "path": "AreaContainer/Area/RightArrowContainer/Button Variant RightArrow",
                "text": "",
                "x": 1827,
                "y": 357,
                "interactable": True,
            },
            {
                "name": "Button Variant LeftArrow",
                "path": "AreaContainer/Area/LeftArrowContainer/Button Variant LeftArrow",
                "text": "",
                "x": 988,
                "y": 357,
                "interactable": True,
            },
            {
                "name": "Button Variant Preparation (1)",
                "path": "Panel/Buttons/PreparationButtonContainer/Button Variant Preparation (1)",
                "text": "Prepare",
                "x": 1669,
                "y": 835,
                "interactable": True,
            },
            {
                "name": "Ok Button Variant",
                "path": "SafeArea/GameUi/RewardModalWindow/ModalFrame Reward Variant/Frame/UnderCenter/Buttons/Ok Button Variant",
                "text": "OK",
                "x": 960,
                "y": 915,
                "interactable": True,
            },
            {
                "name": "DialogCloseButton",
                "path": "SafeArea/GameUi/RewardModalWindow/ModalFrame Reward Variant/Frame/UpperRight/DialogCloseButtonContainer/DialogCloseButton",
                "text": "",
                "x": 1397,
                "y": 84,
                "interactable": True,
            },
        ],
    }

    match = resolve_ui_graph(modal_over_lobby_payload, {"in_battle": False})
    assert match.state == ScreenState.PROMO_POPUP
    assert match.buttons["popup_close"] == (960, 915)
    assert match.buttons["arrow_left"] == (988, 357)
    assert match.buttons["arrow_right"] == (1827, 357)

    lobby_only_payload = {
        "ok": True,
        "active_screen": "Home",
        "buttons": modal_over_lobby_payload["buttons"][:3],
    }

    class ModalThenLobbyInput(RecordingInput):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def get_state(self):
            return {"ok": True, "maze": {"area": 0, "ore": 50}}

        def get_ui(self):
            self.calls += 1
            return modal_over_lobby_payload if self.calls == 1 else lobby_only_payload

    lobby_frame = _load_rgb_frame("frame_0007")  # Area 020
    inp = ModalThenLobbyInput()
    logger = AssistLogger(tmp_path / "modal_and_arrows")
    try:
        r = MazeRunner(
            AppConfig(
                start_area=StartAreaConfig(mode="fixed", target_area=19),
                window=WindowConfig(screenshot_interval_sec=0.0),
            ),
            FakeWindowController([lobby_frame, lobby_frame]),
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        res1 = r.step_once()
        assert res1 == "Promo -> OK"
        assert inp.clicks[0][1] == (960, 915)

        res2 = r.step_once()
        assert res2 == "Start Area 020 -> 019 (<)"
        assert inp.clicks[1][1] == (988, 357)

        status_text = (tmp_path / "modal_and_arrows" / "status.log").read_text(
            encoding="utf-8"
        )
        assert "[UI] Dismissed UI Modal -> clicked OK" in status_text
        assert "[OCR/UI] Start Area 020 != target 019 -> clicking <" in status_text
    finally:
        logger.close()


def test_party_setup_with_explore_clicks_explore_instead_of_quest_hub_loop(
    tmp_path: Path, ocr_engine: OcrEngine
):
    font_lg = ImageFont.load_default(size=36)
    font_sm = ImageFont.load_default(size=28)
    party_img = Image.new("RGB", CANONICAL_SIZE, (24, 42, 82))
    draw = ImageDraw.Draw(party_img)
    draw.rectangle((180, 180, 1740, 760), fill=(215, 225, 240), outline=(90, 140, 200), width=4)
    draw.rectangle((240, 240, 620, 700), fill=(48, 72, 118))
    # Simulate top-left badge OCR reading only "Quest" while [Explore] button is visible.
    draw.rectangle((130, 18, 460, 84), fill=(245, 248, 252))
    draw.text((150, 32), "Quest", fill=(30, 40, 60), font=font_sm)
    draw.rectangle((1540, 820, 1850, 975), fill=(245, 70, 145))
    draw.text((1660, 912), "Explore", fill=(255, 255, 255), font=font_lg)

    inp = RecordingInput()
    logger = AssistLogger(tmp_path / "party_setup_explore")
    try:
        runner = MazeRunner(
            AppConfig(window=WindowConfig(screenshot_interval_sec=0.0)),
            FakeWindowController([party_img]),
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        res = runner.step_once()
        assert res == "Quest Prep -> Explore"
        assert inp.clicks[0][1] == PREP_EXPLORE_PT
        status_text = (tmp_path / "party_setup_explore" / "status.log").read_text(encoding="utf-8")
        assert "Quest hub -> clicking MAZE DIVE" not in status_text
    finally:
        logger.close()

    # Also verify Direct Bridge UI graph overrides OUTSIDE_MAZE -> QUEST_PREP when Explore is present.
    class _UiExploreInput(RecordingInput):
        def get_state(self):
            return {"ok": True, "in_battle": False, "maze": {"area": 20, "ore": 0}}

        def get_ui(self):
            return {
                "ok": True,
                "active_screen": "PartySetup",
                "buttons": [
                    {"name": "ExploreButton", "path": "Footer/ExploreButton", "text": "Explore", "x": 1730, "y": 940, "interactable": True},
                ],
            }

    quest_only_img = Image.new("RGB", CANONICAL_SIZE, (24, 42, 82))
    q_draw = ImageDraw.Draw(quest_only_img)
    q_draw.rectangle((180, 180, 1740, 760), fill=(215, 225, 240), outline=(90, 140, 200), width=4)
    q_draw.rectangle((240, 240, 620, 700), fill=(48, 72, 118))
    q_draw.rectangle((130, 18, 460, 84), fill=(245, 248, 252))
    q_draw.text((150, 32), "Quest", fill=(30, 40, 60), font=font_sm)

    ui_inp = _UiExploreInput()
    logger_ui = AssistLogger(tmp_path / "party_setup_ui_override")
    try:
        runner_ui = MazeRunner(
            AppConfig(window=WindowConfig(screenshot_interval_sec=0.0)),
            FakeWindowController([quest_only_img]),
            ui_inp,
            ocr_engine,
            logger_ui,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        res_ui = runner_ui.step_once()
        assert res_ui == "Quest Prep -> Explore"
        assert ui_inp.clicks[0][1] == (1730, 940)
    finally:
        logger_ui.close()


def test_maze_runner_routes_from_sim_hub_via_nav_graph(
    tmp_path: Path, ocr_engine: OcrEngine
):
    assert MazeRunner.ENTRY_NODES == frozenset({"MazeTop"})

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
    shop_win_ui = {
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
                "name": "MazeDive",
                "path": "GameUi/QuestTop/Container/Maze/Maze",
                "text": "MAZE DIVE",
                "x": 1577,
                "y": 400,
                "interactable": True,
            },
        ],
    }
    maze_mode_ui = {
        "ok": True,
        "nav": {
            "in_transition": False,
            "active_node": "GameUi/QuestTop",
            "active_window": "GameUi/MazeTopWindow",
            "ui_stack": [{"type": "Scene", "key": "Home"}, {"type": "Component", "key": "GameUi/QuestTop"}],
            "window_stack": [{"type": "Window", "key": "GameUi/MazeTopWindow"}],
        },
        "buttons": [
            {
                "name": "NormalButton",
                "path": "SafeArea/GameUi/MazeTopWindow/Normal",
                "text": "NORMAL",
                "x": 715,
                "y": 752,
                "interactable": True,
            },
        ],
    }

    blank = Image.new("RGB", CANONICAL_SIZE, (24, 42, 82))
    uis = [sim_hub_ui, quest_ui, maze_mode_ui, _make_lobby_frame(20)]
    win_ctrl = FakeWindowController([blank, blank, blank, _make_lobby_frame(20)])

    class _MazeNavInput(RecordingInput):
        def get_state(self) -> dict[str, Any]:
            return {"ok": True, "in_battle": False, "maze": {"lobby_area": 20}}

        def get_ui(self) -> dict[str, Any]:
            idx = win_ctrl.idx
            if idx < 3:
                return uis[idx]
            return {"ok": True, "active_screen": "MazeTop", "buttons": [{"name": "PrepareButton", "path": "PreparationButton", "text": "Prepare", "x": 1720, "y": 830}]}

    inp = _MazeNavInput(on_click=lambda _xy: win_ctrl.advance())
    logger = AssistLogger(tmp_path / "maze_from_sim")
    try:
        runner = MazeRunner(
            AppConfig(window=WindowConfig(screenshot_interval_sec=0.0)),
            win_ctrl,
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        res1 = runner.step_once()
        assert "Back out" in res1 or res1.startswith("Nav -> ")
        res2 = runner.step_once()
        assert res2 == "Nav -> MAZE DIVE"
        res3 = runner.step_once()
        assert res3 == "Nav -> Maze Mode NORMAL"
        res4 = runner.step_once()
        assert res4 == "Lobby -> Prepare"
        assert inp.canonical_points == [(70, 50), (1577, 400), (715, 752), (1720, 830)]
    finally:
        logger.close()

    # ShopTopWindow (non-home OUTSIDE_MAZE node) delegates via ScreenNavigator
    win_shop = FakeWindowController([blank])

    class _ShopInput(RecordingInput):
        def get_state(self) -> dict[str, Any]:
            return {"ok": True, "in_battle": False}

        def get_ui(self) -> dict[str, Any]:
            return shop_win_ui

    inp_shop = _ShopInput()
    logger_shop = AssistLogger(tmp_path / "maze_from_shop")
    try:
        runner_shop = MazeRunner(
            AppConfig(window=WindowConfig(screenshot_interval_sec=0.0)),
            win_shop,
            inp_shop,
            ocr_engine,
            logger_shop,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        res_shop = runner_shop.step_once()
        assert res_shop.startswith("Nav -> ")
        assert inp_shop.canonical_points == [(1800, 60)]
    finally:
        logger_shop.close()


def test_handle_tune_up_stale_reentry_guard_returns_wait_on_maze_lobby(
    tmp_path: Path, ocr_engine: OcrEngine, monkeypatch: pytest.MonkeyPatch
):
    from muvluv_assist.maze.ui_graph import UiNodeMatch

    blank = Image.new("RGB", CANONICAL_SIZE, (20, 30, 40))
    win = FakeWindowController([blank])
    inp = RecordingInput()
    logger = AssistLogger(tmp_path / "stale_tuneup_guard")
    try:
        runner = MazeRunner(
            AppConfig(window=WindowConfig(screenshot_interval_sec=0.0)),
            win,
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        called = {"count": 0}

        def _fail_if_called(*_args, **_kwargs):
            called["count"] += 1
            return 0

        monkeypatch.setattr(runner.tuneup_spender, "run_spend_session", _fail_if_called)

        runner._tick_live_state = {
            "ok": True,
            "maze": {"phase": "TuneUp", "tuneup_store": {"active": False}},
        }
        runner._tick_ui_match = UiNodeMatch(
            state=ScreenState.TUNE_UP,
            node_id="MazeTuneUp",
            buttons={"prepare": (1669, 835)},
            button_paths={
                "prepare": "Panel/Buttons/PreparationButtonContainer/Button Variant Preparation (1)"
            },
        )
        assert runner._handle_tune_up(None, 101, CANONICAL_SIZE) == "WAIT"
        assert called["count"] == 0

        # Also guard when tuneup_store is None and prepare is visible
        runner._tick_live_state = {
            "ok": True,
            "maze": {"phase": "TuneUp", "tuneup_store": None},
        }
        assert runner._handle_tune_up(None, 101, CANONICAL_SIZE) == "WAIT"
        assert called["count"] == 0
    finally:
        logger.close()


def test_maze_combat_respects_last_battle_outcome_guard(tmp_path: Path, ocr_engine: OcrEngine):
    from muvluv_assist.maze.ui_graph import UiNodeMatch

    combat_bgr = np.zeros((1013, 1920, 3), dtype=np.uint8)
    combat_img = Image.fromarray(combat_bgr)

    class _OutcomeInput(RecordingInput):
        def __init__(self) -> None:
            super().__init__()
            self.skip_calls = 0

        def trigger_battle_skip(self):
            self.skip_calls += 1
            return {"ok": True, "skipped": True}

    inp = _OutcomeInput()
    logger = AssistLogger(tmp_path / "maze_outcome_guard")
    try:
        runner = MazeRunner(
            AppConfig(window=WindowConfig(bypass_skip_lock=True)),
            FakeWindowController([combat_img]),
            inp,
            ocr_engine,
            logger,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        runner._tick_live_state = {"ok": True, "in_battle": False, "last_battle_outcome": "Victory"}
        runner._tick_ui_match = UiNodeMatch(
            state=ScreenState.COMBAT,
            node_id="Battle",
            buttons={"skip": (1807, 94)},
        )
        assert runner._handle_combat(combat_bgr, 1, CANONICAL_SIZE, 10.0) == "WAIT"
        assert inp.skip_calls == 0
        assert inp.clicks == []
    finally:
        logger.close()


def test_maze_tuneup_failure_retry_cap_modal_ok_combat_cap_and_unreachable_stall(
    tmp_path: Path, ocr_engine: OcrEngine, monkeypatch: pytest.MonkeyPatch
):
    from muvluv_assist.maze.states import ScreenObservation
    from muvluv_assist.maze.ui_graph import UiNodeMatch

    # 1. _handle_tune_up returning -1 does NOT latch _tuneup_done_for_run=True and stops after 3 attempts
    tuneup_frame = _make_tuneup_frame(50)

    class _FailSpender:
        def __init__(self) -> None:
            self.calls = 0

        def run_spend_session(self, _hwnd, _client_size, _capture_fn) -> int:
            self.calls += 1
            return -1

    win_fail = FakeWindowController([tuneup_frame] * 5)
    inp_fail = RecordingInput()
    spender_fail = _FailSpender()
    logger1 = AssistLogger(tmp_path / "tu_fail")
    try:
        r_fail = MazeRunner(
            AppConfig(window=WindowConfig(screenshot_interval_sec=0.0)),
            win_fail,
            inp_fail,
            ocr_engine,
            logger1,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
            tuneup_spender=spender_fail,  # type: ignore[arg-type]
        )
        assert r_fail.step_once() == "WAIT"
        assert r_fail._tuneup_done_for_run is False
        assert r_fail.step_once() == "WAIT"
        assert r_fail._tuneup_done_for_run is False
        assert r_fail.step_once() == "STOP"
        assert r_fail.stopped is True
        assert r_fail.aborted is True
        assert spender_fail.calls == 3
        assert TUNEUP_DONE_PT in inp_fail.canonical_points
    finally:
        logger1.close()

    # 2. Exit confirmation modal prefers modal_ok over popup_close (Cancel) and skips done short-circuit
    class _DoneWithModalInput(RecordingInput):
        def get_ui(self) -> dict[str, Any]:
            return {"ok": True}

    win_modal = FakeWindowController([tuneup_frame])
    inp_modal = _DoneWithModalInput()
    logger2 = AssistLogger(tmp_path / "tu_modal_ok")
    try:
        r_modal = MazeRunner(
            AppConfig(window=WindowConfig(screenshot_interval_sec=0.0)),
            win_modal,
            inp_modal,
            ocr_engine,
            logger2,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        r_modal._tuneup_done_for_run = True
        r_modal._tick_ui_match = UiNodeMatch(
            state=ScreenState.TUNE_UP,
            node_id="MazeTuneUp",
            buttons={
                "done": TUNEUP_DONE_PT,
                "popup_close": (795, 760),  # Cancel button mapped to popup_close
                "modal_ok": (1125, 760),    # OK button mapped to modal_ok
            },
        )
        assert r_modal._handle_tune_up(pil_to_bgr(tuneup_frame), 1, CANONICAL_SIZE) == "Tune-up -> confirm exit"
        assert inp_modal.canonical_points == [(1125, 760)]
    finally:
        logger2.close()

    # 3. MazeRunner._handle_combat stops after 20 consecutive SKIP clicks
    monkeypatch.setattr("muvluv_assist.maze.runner.has_skip_button", lambda _b: True)
    combat_img = Image.new("RGB", CANONICAL_SIZE, (16, 36, 92))
    combat_bgr = np.zeros((1013, 1920, 3), dtype=np.uint8)
    win_c = FakeWindowController([combat_img] * 25)
    inp_c = RecordingInput()
    logger3 = AssistLogger(tmp_path / "maze_combat_cap")
    try:
        r_c = MazeRunner(
            AppConfig(
                window=WindowConfig(screenshot_interval_sec=0.0),
                combat=CombatConfig(skip_retry_sec=0.0, auto_skip=True),
            ),
            win_c,
            inp_c,
            ocr_engine,
            logger3,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        for _ in range(19):
            assert r_c._handle_combat(combat_bgr, 1, CANONICAL_SIZE, 10.0) == "Combat -> SKIP"
        assert r_c._handle_combat(combat_bgr, 1, CANONICAL_SIZE, 10.0) == "STOP"
        assert r_c.stopped is True
        assert r_c.aborted is True
    finally:
        logger3.close()

    # 4. MazeRunner._handle_select_route stops after 6 empty fallback retries
    empty_route = _make_route_frame([], [80, 90])
    win_r = FakeWindowController([empty_route] * 20)
    inp_r = RecordingInput()
    logger4 = AssistLogger(tmp_path / "maze_route_cap")
    try:
        r_r = MazeRunner(
            AppConfig(window=WindowConfig(screenshot_interval_sec=0.0)),
            win_r,
            inp_r,
            ocr_engine,
            logger4,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
        )
        results = [r_r.step_once() for _ in range(20)]
        assert "STOP" in results
        assert r_r.stopped is True
        assert r_r.aborted is True
        assert results.count("Route -> fallback Select Route") == 5
    finally:
        logger4.close()

    # 5. UNREACHABLE unexpected state accumulates stall timer via _check_stall instead of wiping unknown_since
    now_u = [0.0]
    monkeypatch.setattr(
        "muvluv_assist.maze.runner.classify_screen",
        lambda *_a, **_kw: ScreenObservation(state=ScreenState.SIM_HUB, header_text="Unmapped"),
    )
    logger5 = AssistLogger(tmp_path / "maze_unreach")
    try:
        r_u = MazeRunner(
            AppConfig(
                window=WindowConfig(screenshot_interval_sec=0.0),
                runner=RunnerConfig(stall_timeout_sec=10.0),
            ),
            FakeWindowController([combat_img] * 5),
            RecordingInput(),
            ocr_engine,
            logger5,
            hotkey_checker=lambda _vk: False,
            sleep_fn=lambda _s: None,
            monotonic_fn=lambda: now_u[0],
        )
        assert r_u.step_once() == "WAIT"
        assert r_u.unknown_since == 0.0
        now_u[0] = 5.0
        assert r_u.step_once() == "WAIT"
        assert r_u.unknown_since == 0.0
        now_u[0] = 11.0
        assert r_u.step_once() == "STOP"
        assert r_u.stopped is True
        assert r_u.aborted is True
    finally:
        logger5.close()

