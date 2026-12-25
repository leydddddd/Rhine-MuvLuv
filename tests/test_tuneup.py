from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import pytest

from muvluv_assist.config import TuneUpConfig, TuneUpRule
from muvluv_assist.logging_setup import AssistLogger
from muvluv_assist.maze.tuneup import TuneUpCard, TuneUpSpender
from muvluv_assist.vision.ocr import OcrEngine
from muvluv_assist.vision.roi import (
    CANONICAL_SIZE,
    TUNEUP_CARD_SLOTS,
    TUNEUP_DONE_PT,
    TUNEUP_MULT_CYCLE_PT,
    TUNEUP_SUBTAB_PTS,
    TUNEUP_TAB_PTS,
    pil_to_bgr,
)
from muvluv_assist.win32.input import DryRunInputController, scale_client_point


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


def _load_frame(prefix: str) -> np.ndarray:
    cap_dir = _find_capture_dir()
    matches = sorted(cap_dir.glob(f"{prefix}_*.png"))
    assert matches, f"Missing capture frame with prefix {prefix}"
    bgr = cv2.imread(str(matches[0]), cv2.IMREAD_COLOR)
    assert bgr is not None
    return bgr


@pytest.fixture(scope="module")
def ocr_engine() -> OcrEngine:
    return OcrEngine()


class RecordingInput:
    """Fake InputController recording canonical clicks and scaled client coordinates."""

    def __init__(self, succeed: bool = True) -> None:
        self.clicks: list[tuple[int, tuple[int, int], tuple[int, int]]] = []
        self.scaled_clicks: list[tuple[int, int]] = []
        self.succeed = succeed
        self.on_click = None

    def click_client(
        self,
        hwnd: int,
        canonical_xy: tuple[int, int],
        client_size: tuple[int, int],
    ) -> bool:
        self.clicks.append((hwnd, canonical_xy, client_size))
        self.scaled_clicks.append(scale_client_point(canonical_xy, client_size))
        if self.on_click is not None:
            self.on_click(canonical_xy)
        return self.succeed


def _make_logger(tmp_path: Path) -> AssistLogger:
    return AssistLogger(tmp_path / "logs")


def _make_synthetic_tuneup_frame(
    *,
    ore: int,
    mult: str,
    active_tab: str,
    subtabs: list[str] | None = None,
    active_subtab_idx: int = 0,
    daily_limit: str | None = None,
    cards: list[tuple[str, str, str, int | None]] | None = None,
    show_toast: bool = False,
) -> np.ndarray:
    """Render a synthetic 1920x1013 Tune-up frame compatible with real ROI detectors."""
    img = Image.new("RGB", CANONICAL_SIZE, (185, 200, 220))
    draw = ImageDraw.Draw(img)
    font_lg = ImageFont.load_default(size=30)
    font_md = ImageFont.load_default(size=24)
    font_sm = ImageFont.load_default(size=20)

    # Top-left badge & Ore pill
    draw.rectangle((130, 18, 445, 84), fill=(245, 248, 252))
    draw.text((155, 32), "Tune-up", fill=(30, 35, 45), font=font_lg)
    draw.rectangle((1650, 45, 1860, 108), fill=(240, 245, 250))
    draw.text((1740, 58), str(ore), fill=(30, 35, 45), font=font_lg)

    # Multiplier pill
    draw.rectangle((1515, 148, 1835, 198), fill=(235, 242, 248))
    draw.text((1535, 160), "Multiplier", fill=(40, 45, 55), font=font_sm)
    draw.rectangle((1650, 152, 1785, 194), fill=(115, 130, 145))
    draw.text((1695, 160), mult, fill=(255, 255, 255), font=font_sm)

    # Left tabs
    for tab_name, (tx, ty) in TUNEUP_TAB_PTS.items():
        fill = (25, 145, 245) if tab_name == active_tab else (245, 248, 252)
        fg = (255, 255, 255) if tab_name == active_tab else (40, 45, 55)
        draw.rectangle((tx - 80, ty - 35, tx + 80, ty + 35), fill=fill)
        draw.text((tx - 55, ty - 14), tab_name, fill=fg, font=font_sm)

    # Subtabs
    if subtabs:
        for idx, label in enumerate(subtabs[:4]):
            sx, sy = TUNEUP_SUBTAB_PTS[idx]
            is_active = idx == active_subtab_idx
            fill = (60, 165, 245) if is_active else (225, 232, 240)
            fg = (255, 255, 255) if is_active else (50, 55, 65)
            draw.rectangle((sx - 95, sy - 24, sx + 95, sy + 24), fill=fill)
            draw.text((sx - 75, sy - 12), label, fill=fg, font=font_sm)

    # Daily limit pill
    if daily_limit is not None:
        draw.rectangle((295, 815, 625, 870), fill=(95, 105, 120))
        draw.text((315, 830), daily_limit, fill=(255, 255, 255), font=font_sm)

    # Cards
    for idx, (title, level_text, state, cost) in enumerate((cards or [])[:6]):
        slot = TUNEUP_CARD_SLOTS[idx]
        draw.rectangle((slot.x1 + 10, slot.y1 + 6, slot.x2 - 1, slot.y2), fill=(252, 253, 255))
        draw.text((slot.x1 + 178, slot.y1 + 16), title, fill=(35, 40, 50), font=font_md)
        draw.rectangle((slot.x1 + 176, slot.y1 + 56, slot.x1 + 415, slot.y1 + 92), fill=(35, 145, 235))
        draw.text((slot.x1 + 186, slot.y1 + 62), level_text, fill=(255, 255, 255), font=font_sm)

        bx1, by1, bx2, by2 = slot.x1 + 435, slot.y1 + 52, slot.x2 - 12, slot.y2 - 14
        if state == "action":
            draw.rectangle((bx1, by1, bx2, by2), fill=(240, 55, 135))
            draw.text((bx1 + 65, by1 + 10), "Power-up", fill=(255, 255, 255), font=font_md)
            if cost is not None:
                draw.rectangle((bx1 + 45, by1 + 52, bx2 - 12, by2 - 8), fill=(42, 46, 52))
                draw.text((bx1 + 115, by1 + 58), str(cost), fill=(255, 255, 255), font=font_sm)
        elif state == "lvmax":
            draw.rectangle((bx1, by1, bx2, by2), fill=(245, 115, 25))
            draw.text((bx1 + 75, by1 + 32), "LvMAX", fill=(255, 255, 255), font=font_lg)
        elif state == "not_enough":
            draw.rectangle((bx1, by1, bx2, by2), fill=(10, 165, 185))
            draw.text((bx1 + 16, by1 + 35), "Not enough materials", fill=(255, 255, 255), font=font_sm)
        elif state == "disabled":
            draw.rectangle((bx1, by1, bx2, by2), fill=(95, 45, 65))
            draw.text((bx1 + 68, by1 + 10), "Purchase", fill=(160, 140, 150), font=font_md)
            if cost is not None:
                draw.rectangle((bx1 + 45, by1 + 52, bx2 - 12, by2 - 8), fill=(35, 25, 30))
                draw.text((bx1 + 115, by1 + 58), str(cost), fill=(170, 160, 165), font=font_sm)

    if show_toast:
        draw.rectangle((180, 460, 1740, 540), fill=(225, 115, 170))
        draw.text((700, 482), "Not enough Tatsumiya Ore", fill=(255, 255, 255), font=font_lg)

    return pil_to_bgr(img)


def test_find_capture_dir_skips_when_explore_captures_absent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    fake_test_file = tmp_path / "tests" / "test_tuneup.py"
    fake_test_file.parent.mkdir(parents=True)
    monkeypatch.setattr(sys.modules[__name__], "__file__", str(fake_test_file))

    with pytest.raises(pytest.skip.Exception, match="explore_captures"):
        _find_capture_dir()

    (tmp_path / "explore_captures").mkdir()
    with pytest.raises(AssertionError, match="run_20261127_083507"):
        _find_capture_dir()


def test_real_capture_tuneup_inspection(ocr_engine: OcrEngine, tmp_path: Path):
    logger = _make_logger(tmp_path)
    try:
        spender = TuneUpSpender(
            TuneUpConfig(),
            ocr_engine,
            RecordingInput(),
            logger,
        )

        # frame_0118: Daily (Today's Limit 0/10, Ore=296, 6 disabled cards)
        f0118 = _load_frame("frame_0118")
        assert spender.read_ore(f0118) == 296
        assert spender.read_multiplier(f0118) == "x1"
        assert spender.read_daily_limit(f0118) == (0, 10)
        cards_0118 = spender.inspect_cards(f0118)
        assert len(cards_0118) == 6
        assert all(isinstance(c, TuneUpCard) for c in cards_0118)
        assert all(c.button_state == "disabled" for c in cards_0118)
        assert "Aggressive Skill Report I" in cards_0118[0].title
        assert all(c.cost == 20 for c in cards_0118)

        # frame_0119: Type Gear -> Physical (Ore=296, 4 action cards)
        f0119 = _load_frame("frame_0119")
        assert spender.read_ore(f0119) == 296
        assert spender.read_daily_limit(f0119) is None
        cards_0119 = spender.inspect_cards(f0119)
        assert len(cards_0119) == 4
        assert [c.button_state for c in cards_0119] == ["action"] * 4
        assert "Sensor" in cards_0119[0].title
        assert [c.cost for c in cards_0119] == [100, 42, 34, 34]

        # frame_0216: Artifacts -> Physical (Ore=246, 5 action cards)
        f0216 = _load_frame("frame_0216")
        assert spender.read_ore(f0216) == 246
        cards_0216 = spender.inspect_cards(f0216)
        assert len(cards_0216) == 5
        assert [c.button_state for c in cards_0216] == ["action"] * 5
        assert [c.cost for c in cards_0216] == [5, 10, 5, 5, 5]

        # frame_0217: Mining (Ore=246, Training Report LvMAX, Funds & Technical Report action)
        f0217 = _load_frame("frame_0217")
        assert spender.read_ore(f0217) == 246
        assert spender.read_multiplier(f0217) == "x1"
        cards_0217 = spender.inspect_cards(f0217)
        assert len(cards_0217) == 3
        by_title_0217 = {c.title: c for c in cards_0217}
        assert by_title_0217["Mining Rate (Training Report)"].button_state == "lvmax"
        assert by_title_0217["Mining Rate (Technical Report)"].button_state == "action"
        assert by_title_0217["Mining Rate (Technical Report)"].cost == 25
        assert by_title_0217["Mining Rate (Funds)"].button_state == "action"
        assert by_title_0217["Mining Rate (Funds)"].cost == 8

        # frame_0425: Mining (Ore=344, Technical Report Lv12/20 cost 14, Training Report LvMAX)
        f0425 = _load_frame("frame_0425")
        assert spender.read_ore(f0425) == 344
        assert spender.read_multiplier(f0425) == "x1"
        cards_0425 = spender.inspect_cards(f0425)
        assert len(cards_0425) == 3
        by_title_0425 = {c.title: c for c in cards_0425}
        assert by_title_0425["Mining Rate (Training Report)"].button_state == "lvmax"
        assert by_title_0425["Mining Rate (Technical Report)"].button_state == "action"
        assert by_title_0425["Mining Rate (Technical Report)"].cost == 14
        assert by_title_0425["Mining Rate (Funds)"].button_state == "action"

        # frame_0426: Mining after empty (Ore=0, Not enough materials + pink toast)
        f0426 = _load_frame("frame_0426")
        assert spender.read_ore(f0426) == 0
        cards_0426 = spender.inspect_cards(f0426)
        assert len(cards_0426) == 3
        by_title_0426 = {c.title: c for c in cards_0426}
        assert by_title_0426["Mining Rate (Training Report)"].button_state == "lvmax"
        assert by_title_0426["Mining Rate (Funds)"].button_state == "not_enough"
        assert by_title_0426["Mining Rate (Technical Report)"].button_state == "not_enough"

        # Scaled non-1920x1013 resolution check on frame_0217
        scaled_0217 = cv2.resize(f0217, (1280, 675), interpolation=cv2.INTER_AREA)
        assert spender.read_ore(scaled_0217) == 246
        assert spender.read_multiplier(scaled_0217) == "x1"
        scaled_cards = spender.inspect_cards(scaled_0217)
        assert len(scaled_cards) == 3
        scaled_by_title = {c.title: c for c in scaled_cards}
        assert scaled_by_title["Mining Rate (Training Report)"].button_state == "lvmax"
        assert scaled_by_title["Mining Rate (Technical Report)"].button_state == "action"
        # button_xy stays canonical (1920x1013) so InputController scales uniformly
        assert scaled_by_title["Mining Rate (Technical Report)"].button_xy == (
            by_title_0217["Mining Rate (Technical Report)"].button_xy
        )
    finally:
        logger.close()


def test_synthetic_frame_inspection_and_scaled_clicks(
    ocr_engine: OcrEngine, tmp_path: Path
):
    logger = _make_logger(tmp_path)
    try:
        dry_ctrl = DryRunInputController(logger, cooldown_sec=0.0)
        cfg = TuneUpConfig(
            spend_mode="single",
            priority_queue=[
                TuneUpRule(tab="Mining", item="Mining Rate (Technical Report)"),
            ],
        )
        spender = TuneUpSpender(cfg, ocr_engine, dry_ctrl, logger, settle_sec=0.0)

        synth_1 = _make_synthetic_tuneup_frame(
            ore=14,
            mult="×1",
            active_tab="Mining",
            cards=[
                ("Mining Rate (Funds)", "Lv1/20", "action", 8),
                ("Mining Rate (Training Report)", "Lv20/20", "lvmax", None),
                ("Mining Rate (Technical Report)", "Lv8/20", "action", 14),
            ],
        )
        synth_2 = _make_synthetic_tuneup_frame(
            ore=0,
            mult="×1",
            active_tab="Mining",
            cards=[
                ("Mining Rate (Funds)", "Lv1/20", "not_enough", None),
                ("Mining Rate (Training Report)", "Lv20/20", "lvmax", None),
                ("Mining Rate (Technical Report)", "Lv9/20", "not_enough", None),
            ],
            show_toast=True,
        )
        # Resize to non-canonical 1280x675 to verify full end-to-end scaling
        frames = iter(
            [
                cv2.resize(synth_1, (1280, 675), interpolation=cv2.INTER_AREA),
                cv2.resize(synth_2, (1280, 675), interpolation=cv2.INTER_AREA),
                cv2.resize(synth_2, (1280, 675), interpolation=cv2.INTER_AREA),
            ]
        )
        remaining = spender.run_spend_session(
            hwnd=1234,
            client_size=(1280, 675),
            capture_fn=lambda: next(frames),
        )
        assert remaining == 0
        log_text = (tmp_path / "logs" / "status.log").read_text(encoding="utf-8")
        assert "size=(1280, 675)" in log_text
        assert str(scale_client_point(TUNEUP_DONE_PT, (1280, 675))) in log_text
    finally:
        logger.close()


def test_session_priority_lvmax_spillover_and_session_cache(
    ocr_engine: OcrEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    logger = _make_logger(tmp_path)
    try:
        cfg = TuneUpConfig(
            spend_mode="single",
            priority_queue=[
                TuneUpRule(tab="Mining", item="Mining Rate (Training Report)"),
                # Duplicate entry verifies session LvMAX cache skips without re-inspecting/clicking
                TuneUpRule(tab="Mining", item="Mining Rate (Training Report)"),
                TuneUpRule(tab="Mining", item="Mining Rate (Technical Report)"),
            ],
        )
        rec = RecordingInput()
        spender = TuneUpSpender(cfg, ocr_engine, rec, logger, settle_sec=0.0)

        state = {"ore": 50, "tech_lvl": 8, "tab": "Mining", "mult": "x1"}
        btn_tech = (906, 512)
        btn_train = (1641, 326)

        def on_click(xy: tuple[int, int]) -> None:
            if xy == btn_tech and state["ore"] >= 25:
                state["ore"] -= 25
                state["tech_lvl"] += 1

        rec.on_click = on_click
        dummy = np.zeros((1013, 1920, 3), dtype=np.uint8)

        monkeypatch.setattr(spender, "read_ore", lambda _bgr: state["ore"])
        monkeypatch.setattr(spender, "read_multiplier", lambda _bgr: state["mult"])
        monkeypatch.setattr(
            spender,
            "inspect_cards",
            lambda _bgr: [
                TuneUpCard(
                    title="Mining Rate (Training Report)",
                    level_text="Lv20/20",
                    button_state="lvmax",
                    button_xy=btn_train,
                    cost=None,
                ),
                TuneUpCard(
                    title="Mining Rate (Technical Report)",
                    level_text=f"Lv{state['tech_lvl']}/20",
                    button_state="action" if state["ore"] >= 25 else "not_enough",
                    button_xy=btn_tech,
                    cost=25 if state["ore"] >= 25 else None,
                ),
            ],
        )

        remaining = spender.run_spend_session(
            hwnd=101,
            client_size=CANONICAL_SIZE,
            capture_fn=lambda: dummy,
        )
        assert remaining == 0
        clicked_pts = [xy for _, xy, _ in rec.clicks]
        assert btn_train not in clicked_pts
        assert clicked_pts.count(btn_tech) == 2
        assert clicked_pts[-1] == TUNEUP_DONE_PT
    finally:
        logger.close()


def test_session_daily_limit_zero_spillover(
    ocr_engine: OcrEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    logger = _make_logger(tmp_path)
    try:
        cfg = TuneUpConfig(
            spend_mode="single",
            priority_queue=[
                TuneUpRule(
                    tab="Daily",
                    sub_tab="Skill Report I",
                    item="Aggressive Skill Report I",
                ),
                TuneUpRule(
                    tab="Daily",
                    sub_tab="Skill Report II",
                    item="Aggressive Skill Report II",
                ),
                TuneUpRule(
                    tab="Artifacts",
                    sub_tab="Physical",
                    item="Artifact - ATK",
                ),
            ],
        )
        rec = RecordingInput()
        spender = TuneUpSpender(cfg, ocr_engine, rec, logger, settle_sec=0.0)

        state = {"ore": 10, "tab": "Daily", "sub_tab": "Skill Report I", "atk_lvl": 1}
        btn_daily = (906, 326)
        btn_atk = (1641, 326)

        def on_click(xy: tuple[int, int]) -> None:
            if xy == TUNEUP_TAB_PTS["Daily"]:
                state["tab"] = "Daily"
            elif xy == TUNEUP_TAB_PTS["Artifacts"]:
                state["tab"] = "Artifacts"
                state["sub_tab"] = "Physical"
            elif xy == TUNEUP_SUBTAB_PTS[1]:
                state["sub_tab"] = "Skill Report II"
            elif xy == btn_atk and state["ore"] >= 10:
                state["ore"] -= 10
                state["atk_lvl"] += 1

        rec.on_click = on_click
        dummy = np.zeros((1013, 1920, 3), dtype=np.uint8)

        monkeypatch.setattr(spender, "read_ore", lambda _bgr: state["ore"])
        monkeypatch.setattr(spender, "read_multiplier", lambda _bgr: "x1")
        monkeypatch.setattr(
            spender,
            "read_daily_limit",
            lambda _bgr: (0, 10) if state["tab"] == "Daily" else None,
        )

        def fake_inspect(_bgr: np.ndarray) -> list[TuneUpCard]:
            if state["tab"] == "Daily":
                return [
                    TuneUpCard(
                        title="Aggressive Skill Report I",
                        level_text="Stock: 12",
                        button_state="disabled",
                        button_xy=btn_daily,
                        cost=20,
                    )
                ]
            return [
                TuneUpCard(
                    title="Artifact - ATK",
                    level_text=f"Lv{state['atk_lvl']}/20",
                    button_state="action" if state["ore"] >= 10 else "not_enough",
                    button_xy=btn_atk,
                    cost=10 if state["ore"] >= 10 else None,
                )
            ]

        monkeypatch.setattr(spender, "inspect_cards", fake_inspect)

        remaining = spender.run_spend_session(
            hwnd=102,
            client_size=CANONICAL_SIZE,
            capture_fn=lambda: dummy,
        )
        assert remaining == 0
        clicked_pts = [xy for _, xy, _ in rec.clicks]
        # Each Daily sub-tab checks its own limit without ever clicking Daily purchase cards
        artifacts_idx = clicked_pts.index(TUNEUP_TAB_PTS["Artifacts"])
        daily_phase_clicks = clicked_pts[:artifacts_idx]
        assert TUNEUP_SUBTAB_PTS[0] in daily_phase_clicks
        assert TUNEUP_SUBTAB_PTS[1] in daily_phase_clicks
        assert btn_daily not in clicked_pts
        assert TUNEUP_TAB_PTS["Artifacts"] in clicked_pts
        assert btn_atk in clicked_pts
        assert clicked_pts[-1] == TUNEUP_DONE_PT

        # Also verify zero TUNEUP_SUBTAB_PTS clicks across whole session when spillover has no subtab
        cfg_mining = TuneUpConfig(
            spend_mode="single",
            priority_queue=[
                TuneUpRule(
                    tab="Daily",
                    sub_tab="Skill Report II",
                    item="Aggressive Skill Report II",
                ),
                TuneUpRule(tab="Mining", item="Mining Rate (Technical Report)"),
            ],
        )
        rec_mining = RecordingInput()
        spender_mining = TuneUpSpender(cfg_mining, ocr_engine, rec_mining, logger, settle_sec=0.0)
        m_state = {"ore": 25, "tab": "Daily"}

        def on_click_mining(xy: tuple[int, int]) -> None:
            if xy == TUNEUP_TAB_PTS["Mining"]:
                m_state["tab"] = "Mining"
            elif xy == (906, 512) and m_state["ore"] >= 25:
                m_state["ore"] -= 25

        rec_mining.on_click = on_click_mining
        monkeypatch.setattr(spender_mining, "read_ore", lambda _bgr: m_state["ore"])
        monkeypatch.setattr(spender_mining, "read_multiplier", lambda _bgr: "x1")
        monkeypatch.setattr(
            spender_mining,
            "read_daily_limit",
            lambda _bgr: (0, 10) if m_state["tab"] == "Daily" else None,
        )
        monkeypatch.setattr(
            spender_mining,
            "inspect_cards",
            lambda _bgr: [
                TuneUpCard(
                    title="Mining Rate (Technical Report)",
                    level_text="Lv8/20",
                    button_state="action" if m_state["ore"] >= 25 else "not_enough",
                    button_xy=(906, 512),
                    cost=25 if m_state["ore"] >= 25 else None,
                )
            ],
        )
        assert spender_mining.run_spend_session(103, CANONICAL_SIZE, lambda: dummy) == 0
        mining_clicks = [xy for _, xy, _ in rec_mining.clicks]
        mining_phase_clicks = mining_clicks[mining_clicks.index(TUNEUP_TAB_PTS["Mining"]) :]
        assert not any(pt in mining_phase_clicks for pt in TUNEUP_SUBTAB_PTS)
        assert mining_clicks[-1] == TUNEUP_DONE_PT
    finally:
        logger.close()


def test_daily_per_subtab_limit_does_not_skip_other_daily_subtabs(
    ocr_engine: OcrEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    logger = _make_logger(tmp_path)
    try:
        cfg = TuneUpConfig(
            spend_mode="single",
            sweep_type_gear_fallback=False,
            priority_queue=[
                TuneUpRule(
                    tab="Daily",
                    sub_tab="Skill Report I",
                    item="Aggressive Skill Report I",
                ),
                TuneUpRule(
                    tab="Daily",
                    sub_tab="Skill Report I",
                    item="Smart Skill Report I",
                ),
                TuneUpRule(
                    tab="Daily",
                    sub_tab="Skill Report II",
                    item="Aggressive Skill Report II",
                ),
            ],
        )
        rec = RecordingInput()
        spender = TuneUpSpender(cfg, ocr_engine, rec, logger, settle_sec=0.0)

        state = {
            "ore": 40,
            "tab": "Daily",
            "sub_tab": "Skill Report I",
            "limits": {"Skill Report I": 1, "Skill Report II": 20},
        }
        btn_agg_1 = (906, 326)
        btn_smart_1 = (1641, 326)
        btn_agg_2 = (906, 512)
        daily_limit_reads: list[str] = []

        def on_click(xy: tuple[int, int]) -> None:
            if xy == TUNEUP_SUBTAB_PTS[0]:
                state["sub_tab"] = "Skill Report I"
            elif xy == TUNEUP_SUBTAB_PTS[1]:
                state["sub_tab"] = "Skill Report II"
            elif xy == btn_agg_1 and state["ore"] >= 20 and state["limits"]["Skill Report I"] > 0:
                state["ore"] -= 20
                state["limits"]["Skill Report I"] -= 1
            elif xy == btn_agg_2 and state["ore"] >= 20 and state["limits"]["Skill Report II"] > 0:
                state["ore"] -= 20
                state["limits"]["Skill Report II"] -= 1

        rec.on_click = on_click
        dummy = np.zeros((1013, 1920, 3), dtype=np.uint8)

        monkeypatch.setattr(spender, "read_ore", lambda _bgr: state["ore"])
        monkeypatch.setattr(spender, "read_multiplier", lambda _bgr: "x1")

        def fake_read_daily_limit(_bgr: np.ndarray) -> tuple[int, int] | None:
            daily_limit_reads.append(state["sub_tab"])
            return (state["limits"][state["sub_tab"]], 20)

        monkeypatch.setattr(spender, "read_daily_limit", fake_read_daily_limit)

        def fake_inspect(_bgr: np.ndarray) -> list[TuneUpCard]:
            if state["sub_tab"] == "Skill Report I":
                lim = state["limits"]["Skill Report I"]
                return [
                    TuneUpCard(
                        title="Aggressive Skill Report I",
                        level_text="Stock: 10",
                        button_state="action" if lim > 0 else "disabled",
                        button_xy=btn_agg_1,
                        cost=20,
                    ),
                    TuneUpCard(
                        title="Smart Skill Report I",
                        level_text="Stock: 10",
                        button_state="action" if lim > 0 else "disabled",
                        button_xy=btn_smart_1,
                        cost=20,
                    ),
                ]
            return [
                TuneUpCard(
                    title="Aggressive Skill Report II",
                    level_text="Stock: 10",
                    button_state="action" if state["ore"] >= 20 else "not_enough",
                    button_xy=btn_agg_2,
                    cost=20,
                )
            ]

        monkeypatch.setattr(spender, "inspect_cards", fake_inspect)

        remaining = spender.run_spend_session(
            hwnd=201,
            client_size=CANONICAL_SIZE,
            capture_fn=lambda: dummy,
        )
        assert remaining == 0
        clicked_pts = [xy for _, xy, _ in rec.clicks]
        assert btn_agg_1 in clicked_pts
        assert btn_smart_1 not in clicked_pts
        assert TUNEUP_SUBTAB_PTS[1] in clicked_pts
        assert btn_agg_2 in clicked_pts
        # read_daily_limit for Skill Report II happened AFTER clicking Skill Report II subtab
        assert "Skill Report II" in daily_limit_reads
        assert clicked_pts.index(TUNEUP_SUBTAB_PTS[1]) < clicked_pts.index(btn_agg_2)
        assert clicked_pts[-1] == TUNEUP_DONE_PT
    finally:
        logger.close()


def test_ensure_multiplier_cycling_and_safety_cap(
    ocr_engine: OcrEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    logger = _make_logger(tmp_path)
    try:
        rec = RecordingInput()
        spender = TuneUpSpender(TuneUpConfig(), ocr_engine, rec, logger, settle_sec=0.0)
        dummy = np.zeros((1013, 1920, 3), dtype=np.uint8)

        cycle_order = ["x1", "x5", "x10", "Max"]
        idx = {"val": 0}
        rec.on_click = lambda xy: idx.__setitem__("val", (idx["val"] + 1) % len(cycle_order))
        monkeypatch.setattr(spender, "read_multiplier", lambda _bgr: cycle_order[idx["val"]])

        # Cycles x1 -> x5 -> x10 (2 clicks)
        assert spender.ensure_multiplier("x10", 200, CANONICAL_SIZE, lambda: dummy, max_cycles=6)
        assert len(rec.clicks) == 2
        assert all(xy == TUNEUP_MULT_CYCLE_PT for _, xy, _ in rec.clicks)

        # Already on x10 -> 0 extra clicks
        rec.clicks.clear()
        assert spender.ensure_multiplier("x10", 200, CANONICAL_SIZE, lambda: dummy, max_cycles=6)
        assert len(rec.clicks) == 0

        # Cycles x10 -> Max (1 click, case-insensitive)
        assert spender.ensure_multiplier("max", 200, CANONICAL_SIZE, lambda: dummy, max_cycles=6)
        assert len(rec.clicks) == 1

        # Missing label aborts cleanly at max_cycles without hanging
        rec.clicks.clear()
        assert not spender.ensure_multiplier("x99", 200, CANONICAL_SIZE, lambda: dummy, max_cycles=4)
        assert len(rec.clicks) == 4
    finally:
        logger.close()


def test_step_down_to_x1_and_per_rule_spend_mode(
    ocr_engine: OcrEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    logger = _make_logger(tmp_path)
    try:
        # 1. step_down_to_x1=True: x10 shows not_enough at Ore=35 -> drops to x1 -> buys 2x (cost=15 each -> Ore=5) -> moves to Artifact (cost=5)
        cfg = TuneUpConfig(
            spend_mode="multiple",
            multiple_label="x10",
            maximal_label="Max",
            step_down_to_x1=True,
            priority_queue=[
                TuneUpRule(tab="Mining", item="Mining Rate (Technical Report)"),
                TuneUpRule(tab="Artifacts", sub_tab="Physical", item="Artifact - ATK"),
            ],
        )
        rec = RecordingInput()
        spender = TuneUpSpender(cfg, ocr_engine, rec, logger, settle_sec=0.0)
        cycle_order = ["x1", "x10", "Max"]
        state = {"ore": 35, "mult_idx": 0, "tab": "Mining", "tech_lvl": 10, "atk_lvl": 0}
        btn_tech = (906, 512)
        btn_atk = (1641, 326)

        def on_click(xy: tuple[int, int]) -> None:
            if xy == TUNEUP_MULT_CYCLE_PT:
                state["mult_idx"] = (state["mult_idx"] + 1) % len(cycle_order)
            elif xy == TUNEUP_TAB_PTS["Mining"]:
                state["tab"] = "Mining"
            elif xy == TUNEUP_TAB_PTS["Artifacts"]:
                state["tab"] = "Artifacts"
            elif xy == btn_tech and cycle_order[state["mult_idx"]] == "x1" and state["ore"] >= 15:
                state["ore"] -= 15
                state["tech_lvl"] += 1
            elif xy == btn_atk and state["ore"] >= 5:
                state["ore"] -= 5
                state["atk_lvl"] += 1

        rec.on_click = on_click
        dummy = np.zeros((1013, 1920, 3), dtype=np.uint8)
        monkeypatch.setattr(spender, "read_ore", lambda _bgr: state["ore"])
        monkeypatch.setattr(spender, "read_multiplier", lambda _bgr: cycle_order[state["mult_idx"]])

        def fake_inspect(_bgr: np.ndarray) -> list[TuneUpCard]:
            mult = cycle_order[state["mult_idx"]]
            if state["tab"] == "Mining":
                if mult == "x1" and state["ore"] >= 15:
                    return [
                        TuneUpCard(
                            "Mining Rate (Technical Report)",
                            f"Lv{state['tech_lvl']}/20",
                            "action",
                            btn_tech,
                            15,
                        )
                    ]
                return [
                    TuneUpCard(
                        "Mining Rate (Technical Report)",
                        f"Lv{state['tech_lvl']}/20",
                        "not_enough",
                        btn_tech,
                        None,
                    )
                ]
            return [
                TuneUpCard(
                    "Artifact - ATK",
                    f"Lv{state['atk_lvl']}/20",
                    "action" if state["ore"] >= 5 else "not_enough",
                    btn_atk,
                    5 if state["ore"] >= 5 else None,
                )
            ]

        monkeypatch.setattr(spender, "inspect_cards", fake_inspect)

        remaining = spender.run_spend_session(300, CANONICAL_SIZE, lambda: dummy)
        assert remaining == 0
        assert state["tech_lvl"] == 12
        assert state["atk_lvl"] == 1
        clicked = [xy for _, xy, _ in rec.clicks]
        assert clicked.count(btn_tech) == 2
        assert clicked.count(btn_atk) == 1
        assert clicked[-1] == TUNEUP_DONE_PT

        # 2. step_down_to_x1=False: does NOT cycle back to x1 when x10 is not_enough
        cfg_no_step = TuneUpConfig(
            spend_mode="multiple",
            multiple_label="x10",
            step_down_to_x1=False,
            priority_queue=[
                TuneUpRule(tab="Mining", item="Mining Rate (Technical Report)"),
            ],
        )
        rec2 = RecordingInput()
        spender2 = TuneUpSpender(cfg_no_step, ocr_engine, rec2, logger, settle_sec=0.0)
        state2 = {"ore": 35, "mult": "x10"}
        monkeypatch.setattr(spender2, "read_ore", lambda _bgr: state2["ore"])
        monkeypatch.setattr(spender2, "read_multiplier", lambda _bgr: state2["mult"])
        monkeypatch.setattr(
            spender2,
            "inspect_cards",
            lambda _bgr: [
                TuneUpCard("Mining Rate (Technical Report)", "Lv10/20", "not_enough", btn_tech, None)
            ],
        )
        assert spender2.run_spend_session(301, CANONICAL_SIZE, lambda: dummy) == 35
        assert TUNEUP_MULT_CYCLE_PT not in [xy for _, xy, _ in rec2.clicks]
        assert btn_tech not in [xy for _, xy, _ in rec2.clicks]
        assert rec2.clicks[-1][1] == TUNEUP_DONE_PT

        # 3. Per-rule spend_mode override ("single" -> "multiple" -> default "maximal")
        cfg_per_rule = TuneUpConfig(
            spend_mode="maximal",
            multiple_label="x10",
            maximal_label="Max",
            step_down_to_x1=False,
            sweep_type_gear_fallback=False,
            priority_queue=[
                TuneUpRule(tab="Mining", item="Item A", spend_mode="single"),
                TuneUpRule(tab="Mining", item="Item B", spend_mode="multiple"),
                TuneUpRule(tab="Mining", item="Item C"),
            ],
        )
        rec3 = RecordingInput()
        spender3 = TuneUpSpender(cfg_per_rule, ocr_engine, rec3, logger, settle_sec=0.0)
        seen_targets: list[str] = []
        orig_ensure = spender3.ensure_multiplier

        def spy_ensure(target: str, *args, **kwargs) -> bool:
            seen_targets.append(target)
            return True

        monkeypatch.setattr(spender3, "ensure_multiplier", spy_ensure)
        monkeypatch.setattr(spender3, "read_ore", lambda _bgr: 50)
        monkeypatch.setattr(spender3, "inspect_cards", lambda _bgr: [])
        assert spender3.run_spend_session(302, CANONICAL_SIZE, lambda: dummy) == 50
        assert seen_targets == ["x1", "x10", "Max"]
        assert orig_ensure is not None
    finally:
        logger.close()


def test_ore_zero_max_clicks_guard_disabled_and_capture_failure(
    ocr_engine: OcrEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    logger = _make_logger(tmp_path)
    try:
        dummy = np.zeros((1013, 1920, 3), dtype=np.uint8)

        # 1. Ore == 0 -> immediately clicks Done and returns 0
        rec_zero = RecordingInput()
        spender_zero = TuneUpSpender(TuneUpConfig(), ocr_engine, rec_zero, logger, settle_sec=0.0)
        monkeypatch.setattr(spender_zero, "read_ore", lambda _bgr: 0)
        assert spender_zero.run_spend_session(400, CANONICAL_SIZE, lambda: dummy) == 0
        assert [xy for _, xy, _ in rec_zero.clicks] == [TUNEUP_DONE_PT]

        # 2. capture_fn() -> None returns -1 without crashing
        rec_none = RecordingInput()
        spender_none = TuneUpSpender(TuneUpConfig(), ocr_engine, rec_none, logger, settle_sec=0.0)
        assert spender_none.run_spend_session(401, CANONICAL_SIZE, lambda: None) == -1
        assert rec_none.clicks == []

        # 3. cfg.enabled == False -> skips spending and clicks Done
        rec_off = RecordingInput()
        spender_off = TuneUpSpender(
            TuneUpConfig(enabled=False), ocr_engine, rec_off, logger, settle_sec=0.0
        )
        monkeypatch.setattr(spender_off, "read_ore", lambda _bgr: 200)
        assert spender_off.run_spend_session(402, CANONICAL_SIZE, lambda: dummy) == 200
        assert [xy for _, xy, _ in rec_off.clicks] == [TUNEUP_DONE_PT]

        # 4. max_clicks_per_item safety guard halts runaway clicks
        rec_guard = RecordingInput()
        cfg_guard = TuneUpConfig(
            spend_mode="single",
            sweep_type_gear_fallback=False,
            max_clicks_per_item=3,
            priority_queue=[TuneUpRule(tab="Mining", item="Mining Rate (Funds)")],
        )
        spender_guard = TuneUpSpender(cfg_guard, ocr_engine, rec_guard, logger, settle_sec=0.0)
        monkeypatch.setattr(spender_guard, "read_ore", lambda _bgr: 999)
        monkeypatch.setattr(spender_guard, "read_multiplier", lambda _bgr: "x1")
        monkeypatch.setattr(
            spender_guard,
            "inspect_cards",
            lambda _bgr: [
                TuneUpCard("Mining Rate (Funds)", "Lv1/20", "action", (906, 326), 8),
            ],
        )
        assert spender_guard.run_spend_session(403, CANONICAL_SIZE, lambda: dummy) == 999
        clicked_guard = [xy for _, xy, _ in rec_guard.clicks]
        assert clicked_guard.count((906, 326)) == 3
        assert clicked_guard[-1] == TUNEUP_DONE_PT
    finally:
        logger.close()


def test_subtab_ocr_stock_zero_and_toast_recovery(
    ocr_engine: OcrEngine, tmp_path: Path
):
    logger = _make_logger(tmp_path)
    try:
        sleeps: list[float] = []
        rec = RecordingInput()
        cfg = TuneUpConfig(
            spend_mode="multiple",
            multiple_label="x10",
            step_down_to_x1=True,
            priority_queue=[
                TuneUpRule(
                    tab="Daily",
                    sub_tab="Skill Report II",
                    item="Aggressive Skill Report II",
                    spend_mode="single",
                ),
                TuneUpRule(
                    tab="Type Gear",
                    sub_tab="Agile",
                    item="Agile Type Sensor",
                ),
            ],
        )
        spender = TuneUpSpender(
            cfg,
            ocr_engine,
            rec,
            logger,
            settle_sec=0.0,
            toast_wait_sec=0.75,
            sleep_fn=sleeps.append,
        )

        # Synthetic frames:
        # 0: Daily -> Skill Report I active, Today's Limit 2/10, subtab 1 says "Skill Report Il"
        f_daily_1 = _make_synthetic_tuneup_frame(
            ore=50,
            mult="×1",
            active_tab="Daily",
            subtabs=["Skill Report I", "Skill Report Il", "Disk", "Unit"],
            active_subtab_idx=0,
            daily_limit="Today's Limit: 2/10",
            cards=[("Aggressive Skill Report I", "Stock: 5", "action", 20)],
        )
        # 1: Daily -> Skill Report II active, Stock: 0 (disabled) -> spills over to Type Gear
        f_daily_2 = _make_synthetic_tuneup_frame(
            ore=50,
            mult="×1",
            active_tab="Daily",
            subtabs=["Skill Report I", "Skill Report Il", "Disk", "Unit"],
            active_subtab_idx=1,
            daily_limit="Today's Limit: 2/10",
            cards=[("Aggressive Skill Report II", "Stock: 0", "disabled", 20)],
        )
        # 2: Type Gear -> Physical active, x1 -> cycles to x10, switches subtab to Agile
        f_tg_phys = _make_synthetic_tuneup_frame(
            ore=50,
            mult="×1",
            active_tab="Type Gear",
            subtabs=["Physical", "EN", "Agile"],
            active_subtab_idx=0,
            cards=[("Phys. Type Sensor", "Lv1/30", "action", 40)],
        )
        # 3: Type Gear -> Agile active, mult x1 -> clicks cycle -> mult x10
        f_tg_agile_x1 = _make_synthetic_tuneup_frame(
            ore=50,
            mult="×1",
            active_tab="Type Gear",
            subtabs=["Physical", "EN", "Agile"],
            active_subtab_idx=2,
            cards=[("Agile Type Sensor", "Lv1/30", "action", 25)],
        )
        # 4: Type Gear -> Agile active, mult x10, action click triggers toast while Ore=50 -> wait -> not_enough -> step down to x1
        f_tg_agile_x10 = _make_synthetic_tuneup_frame(
            ore=50,
            mult="×10",
            active_tab="Type Gear",
            subtabs=["Physical", "EN", "Agile"],
            active_subtab_idx=2,
            cards=[("Agile Type Sensor", "Lv1/30", "action", 50)],
        )
        f_tg_toast = _make_synthetic_tuneup_frame(
            ore=50,
            mult="×10",
            active_tab="Type Gear",
            subtabs=["Physical", "EN", "Agile"],
            active_subtab_idx=2,
            cards=[("Agile Type Sensor", "Lv1/30", "not_enough", None)],
            show_toast=True,
        )
        f_tg_not_enough_x10 = _make_synthetic_tuneup_frame(
            ore=50,
            mult="×10",
            active_tab="Type Gear",
            subtabs=["Physical", "EN", "Agile"],
            active_subtab_idx=2,
            cards=[("Agile Type Sensor", "Lv1/30", "not_enough", None)],
        )
        f_tg_x1_after = _make_synthetic_tuneup_frame(
            ore=0,
            mult="×1",
            active_tab="Type Gear",
            subtabs=["Physical", "EN", "Agile"],
            active_subtab_idx=2,
            cards=[("Agile Type Sensor", "Lv2/30", "not_enough", None)],
        )

        sim_state = {"tab": "Daily", "sub": 0, "mult": "x1", "phase": "init"}

        def on_click(xy: tuple[int, int]) -> None:
            if xy == TUNEUP_SUBTAB_PTS[1] and sim_state["tab"] == "Daily":
                sim_state["sub"] = 1
            elif xy == TUNEUP_TAB_PTS["Type Gear"]:
                sim_state["tab"] = "Type Gear"
                sim_state["sub"] = 0
            elif xy == TUNEUP_SUBTAB_PTS[2] and sim_state["tab"] == "Type Gear":
                sim_state["sub"] = 2
            elif xy == TUNEUP_MULT_CYCLE_PT:
                sim_state["mult"] = "x10" if sim_state["mult"] == "x1" else "x1"
            elif xy == (906, 326) and sim_state["tab"] == "Type Gear":
                if sim_state["mult"] == "x10":
                    sim_state["phase"] = "toast"
                else:
                    sim_state["phase"] = "done"

        def capture_fn() -> np.ndarray:
            if sim_state["tab"] == "Daily":
                return f_daily_1 if sim_state["sub"] == 0 else f_daily_2
            if sim_state["sub"] == 0:
                return f_tg_phys
            if sim_state["phase"] == "toast":
                sim_state["phase"] = "after_toast"
                return f_tg_toast
            if sim_state["phase"] == "after_toast":
                if sim_state["mult"] == "x10":
                    return f_tg_not_enough_x10
                return _make_synthetic_tuneup_frame(
                    ore=50,
                    mult="×1",
                    active_tab="Type Gear",
                    subtabs=["Physical", "EN", "Agile"],
                    active_subtab_idx=2,
                    cards=[("Agile Type Sensor", "Lv1/30", "action", 50)],
                )
            if sim_state["phase"] == "done":
                return f_tg_x1_after
            return f_tg_agile_x10 if sim_state["mult"] == "x10" else f_tg_agile_x1

        rec.on_click = on_click
        remaining = spender.run_spend_session(500, CANONICAL_SIZE, capture_fn)
        assert remaining == 0
        assert 0.75 in sleeps
        clicked = [xy for _, xy, _ in rec.clicks]
        assert TUNEUP_SUBTAB_PTS[1] in clicked
        assert TUNEUP_TAB_PTS["Type Gear"] in clicked
        assert TUNEUP_SUBTAB_PTS[2] in clicked
        assert clicked.count(TUNEUP_MULT_CYCLE_PT) == 2
        assert clicked[-1] == TUNEUP_DONE_PT
    finally:
        logger.close()


def test_click_cooldown_retry_and_done_failure_logging(
    ocr_engine: OcrEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    class CooldownInput:
        def __init__(self, cooldown_sec: float, outcomes: list[bool]) -> None:
            self.cooldown_sec = cooldown_sec
            self._outcomes = list(outcomes)
            self.calls: list[tuple[int, tuple[int, int], tuple[int, int]]] = []

        def click_client(
            self,
            hwnd: int,
            canonical_xy: tuple[int, int],
            client_size: tuple[int, int],
        ) -> bool:
            self.calls.append((hwnd, canonical_xy, client_size))
            return self._outcomes.pop(0) if self._outcomes else False

    dummy = np.zeros((1013, 1920, 3), dtype=np.uint8)

    # 1. Attempt 1 rejected by cooldown_sec=0.8 -> sleeps >= 0.85s -> attempt 2 succeeds
    logger_ok = AssistLogger(tmp_path / "logs_ok")
    try:
        sleeps_ok: list[float] = []
        ctrl_ok = CooldownInput(cooldown_sec=0.8, outcomes=[False, True])
        spender_ok = TuneUpSpender(
            TuneUpConfig(),
            ocr_engine,
            ctrl_ok,
            logger_ok,
            settle_sec=0.45,
            sleep_fn=sleeps_ok.append,
        )
        monkeypatch.setattr(spender_ok, "read_ore", lambda _bgr: 0)
        assert spender_ok.run_spend_session(700, CANONICAL_SIZE, lambda: dummy) == 0
        assert len(ctrl_ok.calls) == 2
        assert all(xy == TUNEUP_DONE_PT for _, xy, _ in ctrl_ok.calls)
        assert any(delay >= 0.85 for delay in sleeps_ok)
        ok_log = (tmp_path / "logs_ok" / "status.log").read_text(encoding="utf-8")
        assert "Clicking Done" in ok_log
        assert "Failed to click Done" not in ok_log
    finally:
        logger_ok.close()

    # 2. Both attempts fail across normal finish and early exits -> logs failure, not false success
    for case_name, cfg, ore_val, expected_ret in (
        ("normal_queue_empty", TuneUpConfig(priority_queue=[], sweep_type_gear_fallback=False), 50, 50),
        ("ore_zero", TuneUpConfig(), 0, 0),
        ("disabled", TuneUpConfig(enabled=False), 75, 75),
        ("ore_none", TuneUpConfig(), None, -1),
    ):
        log_dir = tmp_path / f"logs_{case_name}"
        logger_fail = AssistLogger(log_dir)
        try:
            sleeps_fail: list[float] = []
            ctrl_fail = CooldownInput(cooldown_sec=0.8, outcomes=[False, False])
            spender_fail = TuneUpSpender(
                cfg,
                ocr_engine,
                ctrl_fail,
                logger_fail,
                settle_sec=0.0,
                sleep_fn=sleeps_fail.append,
            )
            monkeypatch.setattr(spender_fail, "read_ore", lambda _bgr, v=ore_val: v)
            ret = spender_fail.run_spend_session(701, CANONICAL_SIZE, lambda: dummy)
            assert ret == expected_ret
            assert len(ctrl_fail.calls) == 2
            assert any(delay >= 0.85 for delay in sleeps_fail)
            fail_log = (log_dir / "status.log").read_text(encoding="utf-8")
            assert "Failed to click Done" in fail_log
            assert "Clicking Done" not in fail_log
        finally:
            logger_fail.close()


def test_navigate_tab_and_subtab_failure_recovery(
    ocr_engine: OcrEngine, tmp_path: Path
):
    logger = _make_logger(tmp_path)
    try:
        # 1. _navigate_tab returns tab_changed=False when both click attempts stay on a different active tab
        f_daily = _make_synthetic_tuneup_frame(
            ore=100,
            mult="x1",
            active_tab="Daily",
            subtabs=["Skill Report I", "Skill Report II", "Disk", "Unit"],
            active_subtab_idx=0,
        )
        rec_tab = RecordingInput(succeed=True)
        spender_tab = TuneUpSpender(TuneUpConfig(), ocr_engine, rec_tab, logger, settle_sec=0.0)
        res_frame, res_tab, tab_changed = spender_tab._navigate_tab(
            "Mining", f_daily, "Daily", 800, CANONICAL_SIZE, lambda: f_daily
        )
        assert res_frame is f_daily
        assert res_tab == "Daily"
        assert tab_changed is False
        assert len(rec_tab.clicks) == 2

        # 2. _navigate_subtab returns assumed_subtab when click suppressed, and logs debug on unresolvable subtab
        f_tg = _make_synthetic_tuneup_frame(
            ore=100,
            mult="x1",
            active_tab="Type Gear",
            subtabs=["Physical", "EN", "Agile"],
            active_subtab_idx=0,
        )
        rec_sup = RecordingInput(succeed=False)
        spender_sup = TuneUpSpender(TuneUpConfig(), ocr_engine, rec_sup, logger, settle_sec=0.0)
        sub_frame, sub_name = spender_sup._navigate_subtab(
            "EN", f_tg, "physical", 801, CANONICAL_SIZE, lambda: f_tg
        )
        assert sub_frame is f_tg
        assert sub_name == "physical"

        rec_miss = RecordingInput(succeed=True)
        spender_miss = TuneUpSpender(TuneUpConfig(), ocr_engine, rec_miss, logger, settle_sec=0.0)
        miss_frame, miss_name = spender_miss._navigate_subtab(
            "Nonexistent Subtab", f_tg, "physical", 802, CANONICAL_SIZE, lambda: f_tg
        )
        assert miss_frame is f_tg
        assert miss_name == "physical"
        assert rec_miss.clicks == []
    finally:
        logger.close()

    debug_txt = (tmp_path / "logs" / "debug.log").read_text(encoding="utf-8")
    assert "Nonexistent Subtab" in debug_txt


def test_spend_rule_loop_refreshes_final_level_and_guards_max_clicks_log(
    ocr_engine: OcrEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    dummy = np.zeros((1013, 1920, 3), dtype=np.uint8)
    btn_tech = (906, 512)

    def _run_case(
        case_name: str, *, start_ore: int, cost: int, max_clicks: int
    ) -> str:
        log_dir = tmp_path / case_name
        logger = AssistLogger(log_dir)
        try:
            cfg = TuneUpConfig(
                spend_mode="single",
                max_clicks_per_item=max_clicks,
                priority_queue=[
                    TuneUpRule(tab="Mining", item="Mining Rate (Technical Report)")
                ],
            )
            rec = RecordingInput()
            spender = TuneUpSpender(cfg, ocr_engine, rec, logger, settle_sec=0.0)
            state = {"ore": start_ore, "lvl": 8}

            def on_click(xy: tuple[int, int]) -> None:
                if xy == btn_tech and state["ore"] >= cost:
                    state["ore"] -= cost
                    state["lvl"] += 1

            rec.on_click = on_click
            monkeypatch.setattr(spender, "read_ore", lambda _bgr: state["ore"])
            monkeypatch.setattr(spender, "read_multiplier", lambda _bgr: "x1")
            monkeypatch.setattr(
                spender,
                "inspect_cards",
                lambda _bgr: [
                    TuneUpCard(
                        title="Mining Rate (Technical Report)",
                        level_text=f"Lv{state['lvl']}/20",
                        button_state="action" if state["ore"] >= cost else "not_enough",
                        button_xy=btn_tech,
                        cost=cost if state["ore"] >= cost else None,
                    )
                ],
            )
            spender.run_spend_session(900, CANONICAL_SIZE, lambda: dummy)
        finally:
            logger.close()
        return (log_dir / "status.log").read_text(encoding="utf-8")

    # A. Final click drops ore to 0 before max_clicks -> logs Lv8/20 -> Lv9/20
    log_zero = _run_case("ore_zero_final", start_ore=25, cost=25, max_clicks=5)
    assert "(Lv8/20 -> Lv9/20)" in log_zero
    assert "Hit max_clicks_per_item" not in log_zero

    # B. Final click #max_clicks drops ore to 0 -> logs Lv8/20 -> Lv10/20 and NO false max_clicks warning
    log_exact = _run_case("exact_max_and_zero", start_ore=50, cost=25, max_clicks=2)
    assert "(Lv8/20 -> Lv10/20)" in log_exact
    assert "Hit max_clicks_per_item" not in log_exact

    # C. Hits max_clicks with remaining ore > 0 -> logs Lv8/20 -> Lv10/20 AND emits max_clicks warning
    log_capped = _run_case("capped_with_ore_left", start_ore=80, cost=25, max_clicks=2)
    assert "(Lv8/20 -> Lv10/20)" in log_capped
    assert "Hit max_clicks_per_item=2" in log_capped


def test_type_gear_white_use_button_classified_as_action(tmp_path: Path):
    img = Image.new("RGB", CANONICAL_SIZE, (220, 232, 245))
    draw = ImageDraw.Draw(img)
    slot = TUNEUP_CARD_SLOTS[0]
    draw.rectangle((slot.x1 + 170, slot.y1 + 8, slot.x2 - 15, slot.y1 + 58), fill=(250, 250, 250))
    draw.rectangle((slot.x1 + 435, slot.y1 + 52, slot.x2 - 12, slot.y2 - 14), fill=(245, 245, 245))
    bgr = pil_to_bgr(img)

    class _FakeOcr:
        def read_text(self, crop: np.ndarray, enhance: bool = True) -> str:
            h, w = crop.shape[:2]
            if w > 450:
                return "EN Type Sensor"
            if w > 250:
                return "Use 16"
            return "Lv20/30"

        def read_int(self, crop: np.ndarray) -> int | None:
            return 16

    logger = AssistLogger(tmp_path / "logs")
    try:
        spender = TuneUpSpender(
            TuneUpConfig(),
            _FakeOcr(),
            RecordingInput(),
            logger,
            sleep_fn=lambda _sec: None,
        )
        cards = spender.inspect_cards(bgr)
        assert len(cards) == 1
        assert cards[0].title == "EN Type Sensor"
        assert cards[0].button_state == "action"
        assert cards[0].cost == 16
    finally:
        logger.close()


def test_post_queue_type_gear_sweep_spends_remaining_ore_to_zero(
    tmp_path: Path, monkeypatch
):
    dummy = np.zeros((1013, 1920, 3), dtype=np.uint8)
    state = {"ore": 16, "tab": "Mining"}
    btn_xy = (906, 326)
    rec = RecordingInput()

    def on_click(xy):
        if xy == TUNEUP_TAB_PTS["Type Gear"]:
            state["tab"] = "Type Gear"
        elif xy == btn_xy and state["tab"] == "Type Gear":
            state["ore"] = 0

    rec.on_click = on_click
    cfg = TuneUpConfig(
        spend_mode="maximal",
        priority_queue=[TuneUpRule(tab="Mining", item="Mining Rate (Funds)")],
    )

    class _NoopOcr:
        def read_text(self, crop, enhance=True):
            return ""

        def read_int(self, crop):
            return None

    logger = AssistLogger(tmp_path / "logs")
    try:
        spender = TuneUpSpender(
            cfg,
            _NoopOcr(),  # type: ignore[arg-type]
            rec,
            logger,
            sleep_fn=lambda _sec: None,
        )
        monkeypatch.setattr(spender, "read_ore", lambda _bgr: state["ore"])
        monkeypatch.setattr(spender, "read_multiplier", lambda _bgr: "Max")
        monkeypatch.setattr(
            spender,
            "_navigate_tab",
            lambda target, frame, assumed, hwnd, csize, cap: (
                (rec.click_client(hwnd, TUNEUP_TAB_PTS[target], csize) or True)
                and (frame, target, True)
            ),
        )
        monkeypatch.setattr(
            spender,
            "_navigate_subtab",
            lambda sub_tab, frame, assumed, hwnd, csize, cap: (frame, sub_tab),
        )

        def _inspect(_bgr):
            if state["tab"] == "Mining":
                return [
                    TuneUpCard(
                        title="Mining Rate (Funds)",
                        level_text="Lv14/20",
                        button_state="not_enough",
                        button_xy=btn_xy,
                        cost=None,
                    )
                ]
            return [
                TuneUpCard(
                    title="Phys. Type Sensor",
                    level_text="Lv21/30",
                    button_state="action" if state["ore"] > 0 else "disabled",
                    button_xy=btn_xy,
                    cost=state["ore"] if state["ore"] > 0 else None,
                )
            ]

        monkeypatch.setattr(spender, "inspect_cards", _inspect)
        rem = spender.run_spend_session(16, CANONICAL_SIZE, lambda: dummy)
        assert rem == 0
        clicked = [xy for _, xy, _ in rec.clicks]
        assert btn_xy in clicked
        assert TUNEUP_DONE_PT in clicked
    finally:
        logger.close()


def test_type_gear_white_use_with_unreadable_single_digit_cost_is_action(tmp_path: Path):
    img = Image.new("RGB", CANONICAL_SIZE, (220, 232, 245))
    draw = ImageDraw.Draw(img)
    slot = TUNEUP_CARD_SLOTS[2]
    draw.rectangle((slot.x1 + 170, slot.y1 + 8, slot.x2 - 15, slot.y1 + 58), fill=(250, 250, 250))
    draw.rectangle((slot.x1 + 435, slot.y1 + 52, slot.x2 - 12, slot.y2 - 14), fill=(245, 245, 245))
    bgr = pil_to_bgr(img)

    class _FakeOcr:
        def read_text(self, crop: np.ndarray, enhance: bool = True) -> str:
            h, w = crop.shape[:2]
            if w > 450:
                return "Phys. Type Battery"
            if w > 250:
                return "Use"
            return "Lv14/30"

        def read_int(self, crop: np.ndarray) -> int | None:
            return None

    logger = AssistLogger(tmp_path / "logs")
    try:
        spender = TuneUpSpender(
            TuneUpConfig(),
            _FakeOcr(),  # type: ignore[arg-type]
            RecordingInput(),
            logger,
            sleep_fn=lambda _sec: None,
        )
        cards = spender.inspect_cards(bgr)
        assert len(cards) == 1
        assert cards[0].title == "Phys. Type Battery"
        assert cards[0].button_state == "action"
        assert cards[0].cost is None
    finally:
        logger.close()


def test_multiplier_normalization_and_early_bailout_when_max_unavailable(
    ocr_engine: OcrEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from muvluv_assist.maze.tuneup import _normalize_multiplier

    assert _normalize_multiplier("Max") == "Max"
    assert _normalize_multiplier("MAX") == "Max"
    assert _normalize_multiplier("×Max") == "Max"
    assert _normalize_multiplier("xMax") == "Max"

    # 1. Stuck on x1 across clicks bails out in 2 clicks instead of 6.
    logger1 = AssistLogger(tmp_path / "stuck_x1")
    try:
        rec1 = RecordingInput()
        spender1 = TuneUpSpender(TuneUpConfig(), ocr_engine, rec1, logger1, settle_sec=0.0)
        dummy = np.zeros((1013, 1920, 3), dtype=np.uint8)
        monkeypatch.setattr(spender1, "read_multiplier", lambda _bgr: "x1")
        assert not spender1.ensure_multiplier("Max", 10, CANONICAL_SIZE, lambda: dummy, max_cycles=6)
        assert len(rec1.clicks) == 2
    finally:
        logger1.close()

    # 2. Full cycle without Max (x1 -> x5 -> x10 -> x1) bails out in 3 clicks instead of 6.
    logger2 = AssistLogger(tmp_path / "cycle_no_max")
    try:
        rec2 = RecordingInput()
        spender2 = TuneUpSpender(TuneUpConfig(), ocr_engine, rec2, logger2, settle_sec=0.0)
        dummy = np.zeros((1013, 1920, 3), dtype=np.uint8)
        order = ["x1", "x5", "x10"]
        idx = {"val": 0}
        rec2.on_click = lambda _xy: idx.__setitem__("val", (idx["val"] + 1) % len(order))
        monkeypatch.setattr(spender2, "read_multiplier", lambda _bgr: order[idx["val"]])
        assert not spender2.ensure_multiplier("Max", 11, CANONICAL_SIZE, lambda: dummy, max_cycles=6)
        assert len(rec2.clicks) == 3
    finally:
        logger2.close()

    # 3. In run_spend_session (spend_mode='maximal', step_down_to_x1=True), when Max is stuck on x1
    #    on Mining and Type Gear, Max is only attempted ONCE per tab (never repeated across rules or sweep subtabs).
    logger3 = AssistLogger(tmp_path / "session_max_unavailable")
    try:
        cfg = TuneUpConfig(
            spend_mode="maximal",
            step_down_to_x1=True,
            sweep_type_gear_fallback=True,
            use_tracker=False,
            priority_queue=[
                TuneUpRule(tab="Daily", sub_tab="Skill Report I", item="Aggressive Skill Report I"),
                TuneUpRule(tab="Mining", item="Mining Rate (Training Report)"),
                TuneUpRule(tab="Mining", item="Mining Rate (Technical Report)"),
                TuneUpRule(tab="Mining", item="Mining Rate (Funds)"),
            ],
        )
        rec3 = RecordingInput()
        spender3 = TuneUpSpender(cfg, ocr_engine, rec3, logger3, settle_sec=0.0)
        dummy = np.zeros((1013, 1920, 3), dtype=np.uint8)
        state = {"ore": 302, "tab": "Daily", "sub": "Physical"}
        btn_funds = (906, 326)
        btn_gear = (1641, 326)

        def on_click3(xy: tuple[int, int]) -> None:
            if xy == TUNEUP_TAB_PTS["Mining"]:
                state["tab"] = "Mining"
            elif xy == TUNEUP_TAB_PTS["Type Gear"]:
                state["tab"] = "Type Gear"
            elif xy == btn_funds and state["tab"] == "Mining" and state["ore"] >= 302:
                state["ore"] -= 200
            elif xy == btn_gear and state["tab"] == "Type Gear" and state["ore"] >= 102:
                state["ore"] = 0

        rec3.on_click = on_click3
        monkeypatch.setattr(spender3, "read_ore", lambda _bgr: state["ore"])
        monkeypatch.setattr(spender3, "read_multiplier", lambda _bgr: "x1")
        monkeypatch.setattr(
            spender3,
            "read_daily_limit",
            lambda _bgr: (0, 10) if state["tab"] == "Daily" else None,
        )
        monkeypatch.setattr(
            spender3,
            "_navigate_tab",
            lambda target, frame, assumed, hwnd, csize, cap: (
                (rec3.click_client(hwnd, TUNEUP_TAB_PTS[target], csize) or True)
                and (frame, target, True)
            ),
        )
        monkeypatch.setattr(
            spender3,
            "_navigate_subtab",
            lambda sub_tab, frame, assumed, hwnd, csize, cap: (frame, sub_tab),
        )

        def fake_inspect3(_bgr: np.ndarray) -> list[TuneUpCard]:
            if state["tab"] == "Mining":
                return [
                    TuneUpCard("Mining Rate (Training Report)", "Lv20/20", "lvmax", (1641, 326), None),
                    TuneUpCard("Mining Rate (Technical Report)", "Lv20/20", "lvmax", (906, 512), None),
                    TuneUpCard(
                        "Mining Rate (Funds)",
                        "Lv10/20",
                        "action" if state["ore"] >= 200 else "not_enough",
                        btn_funds,
                        200 if state["ore"] >= 200 else None,
                    ),
                ]
            return [
                TuneUpCard(
                    "Phys. Type Sensor",
                    "Lv10/30",
                    "action" if state["ore"] >= 102 else "not_enough",
                    btn_gear,
                    102 if state["ore"] >= 102 else None,
                )
            ]

        monkeypatch.setattr(spender3, "inspect_cards", fake_inspect3)
        rem = spender3.run_spend_session(12, CANONICAL_SIZE, lambda: dummy)
        assert rem == 0
        clicked = [xy for _, xy, _ in rec3.clicks]
        # Only 2 cycle clicks on Mining (first rule) + 2 cycle clicks on Type Gear = 4 total
        assert clicked.count(TUNEUP_MULT_CYCLE_PT) == 4
        assert btn_funds in clicked
        assert btn_gear in clicked
        assert clicked[-1] == TUNEUP_DONE_PT
    finally:
        logger3.close()


def test_prevalidated_tuneup_skips_unaffordable_queue_with_zero_tab_clicks(tmp_path: Path):
    from muvluv_assist.maze.tuneup_tracker import TuneUpTracker

    tracker_path = tmp_path / "tuneup_state.json"
    tracker = TuneUpTracker.load(tracker_path)
    tracker.record_item("Daily", "Disk", "Disk", last_cost=50)
    tracker.record_item("Daily", "Skill Report II", "Aggressive Skill Report II", last_cost=40)

    cfg = TuneUpConfig(
        enabled=True,
        use_tracker=True,
        tracker_path=str(tracker_path),
        sweep_type_gear_fallback=False,
        priority_queue=[
            TuneUpRule(tab="Daily", sub_tab="Disk", item="Disk"),
            TuneUpRule(tab="Daily", sub_tab="Skill Report II", item="Aggressive Skill Report II"),
        ],
    )
    clicks: list[tuple[int, int]] = []

    class _FakeInput:
        def click_client(self, _hwnd, pt, _client_size):
            clicks.append(pt)
            return True

    class _FakeLogger:
        def status(self, _msg: str) -> None:
            pass

        def debug(self, _msg: str) -> None:
            pass

    spender = TuneUpSpender(
        cfg=cfg, input_ctrl=_FakeInput(), ocr=None, logger=_FakeLogger(), tracker=tracker
    )
    spender.read_ore = lambda _frame: 15  # Below both Daily fixed costs (50 and 40)

    blank = np.zeros((1013, 1920, 3), dtype=np.uint8)
    remaining = spender.run_spend_session(1, (1920, 1013), lambda: blank)
    assert remaining == 15
    # Only a single Done click — zero tab/subtab/card clicks!
    assert len(clicks) == 1

    # Partial-Ore tabs (Type Gear / Artifacts) with last_cost=500 and ore=120 are NOT pre-skipped!
    tracker.record_item("Type Gear", "EN", "EN Type Actuator", current_lv=10, max_lv=50, last_cost=500)
    tracker.record_item("Artifacts", "EN", "Artifact - ATK", current_lv=5, max_lv=50, last_cost=400)
    partial_cfg = TuneUpConfig(
        enabled=True,
        use_tracker=True,
        tracker_path=str(tracker_path),
        sweep_type_gear_fallback=False,
        priority_queue=[
            TuneUpRule(tab="Type Gear", sub_tab="EN", item="EN Type Actuator"),
            TuneUpRule(tab="Artifacts", sub_tab="EN", item="Artifact - ATK"),
        ],
    )
    partial_spender = TuneUpSpender(
        cfg=partial_cfg, input_ctrl=_FakeInput(), ocr=None, logger=_FakeLogger(), tracker=tracker
    )
    planned, min_unaff = partial_spender._plan_spend_queue(
        ore=120,
        session_lvmax=set(),
        daily_exhausted=False,
        live_options=None,
    )
    assert [r.item for r, _, _ in planned] == ["EN Type Actuator", "Artifact - ATK"]
    assert min_unaff is None


def test_background_tuneup_planner_respects_all_user_rules_and_live_options():
    cfg = TuneUpConfig(
        enabled=True,
        use_tracker=False,
        priority_queue=[
            TuneUpRule(tab="Mining", sub_tab=None, item="Mining Rate (Funds)", target_mode="max"),
            TuneUpRule(tab="Artifacts", sub_tab="Physical", item="Artifact - HP", target_mode="level", target_level=50),
            TuneUpRule(tab="Type Gear", sub_tab="EN", item="EN Type Sensor", target_mode="skip"),
            TuneUpRule(tab="Type Gear", sub_tab="EN", item="EN Type Actuator", target_mode="max"),
            TuneUpRule(tab="Daily", sub_tab="Disk", item="Disk", target_mode="max"),
            TuneUpRule(tab="Artifacts", sub_tab="EN", item="Artifact - ATK", target_mode="max"),
            TuneUpRule(tab="Artifacts", sub_tab="Agile", item="Unmatched Custom Item", target_mode="max"),
        ],
    )

    class _DummyLogger:
        def status(self, _msg: str) -> None:
            pass

        def debug(self, _msg: str) -> None:
            pass

    spender = TuneUpSpender(cfg=cfg, input_ctrl=None, ocr=None, logger=_DummyLogger())
    live_options = [
        {"kind": "mining", "name": "Mining Rate (Funds)", "sub_tab": "", "current_level": 90, "max_level": 90, "cost_x1": None},
        {"kind": "artifact", "name": "Artifact - HP", "sub_tab": "Physical", "current_level": 55, "max_level": 100, "cost_x1": 100, "allows_partial_ore": True, "min_spend_cost": 1},
        {"kind": "type_gear", "name": "EN Type Sensor", "sub_tab": "Energy", "current_level": 10, "max_level": 110, "cost_x1": 80, "allows_partial_ore": True, "min_spend_cost": 1},
        {"kind": "type_gear", "name": "EN Type Actuator", "sub_tab": "Energy", "current_level": 80, "max_level": 110, "cost_x1": 500, "allows_partial_ore": True, "min_spend_cost": 1},
        {"kind": "daily", "name": "Update Disc", "sub_tab": "Disk", "current_level": None, "max_level": None, "cost_x1": 500, "min_spend_cost": 500, "allows_partial_ore": False, "remaining_limit": 1},
        {"kind": "artifact", "name": "Artifact - ATK", "sub_tab": "EN", "current_level": 91, "max_level": 100, "cost_x1": 120, "allows_partial_ore": True, "min_spend_cost": 1},
    ]

    planned, min_unaff = spender._plan_spend_queue(
        ore=300,
        session_lvmax=set(),
        daily_exhausted=False,
        live_options=live_options,
    )
    planned_names = [r.item for r, _, _ in planned]
    # Mining (LvMAX), Artifact - HP (Lv55 >= target Lv50), EN Type Sensor (skip), Daily Update Disc (fixed cost 500 > 300) skipped;
    # EN Type Actuator (partial-Ore min_spend_cost=1 <= 300), Artifact - ATK, and Unmatched Custom Item remain in user order.
    assert planned_names == ["EN Type Actuator", "Artifact - ATK", "Unmatched Custom Item"]
    assert min_unaff == 500


def test_background_tuneup_planner_distinguishes_artifact_subtabs():
    cfg = TuneUpConfig(
        enabled=True,
        use_tracker=False,
        priority_queue=[
            TuneUpRule(tab="Artifacts", sub_tab="Physical", item="Artifact - AS", target_mode="max"),
            TuneUpRule(tab="Artifacts", sub_tab="Agile", item="Artifact - AS", target_mode="max"),
            TuneUpRule(tab="Artifacts", sub_tab="Agile", item="Artifact - CRT", target_mode="max"),
        ],
    )

    class _DummyLogger:
        def status(self, _msg: str) -> None:
            pass

        def debug(self, _msg: str) -> None:
            pass

    spender = TuneUpSpender(cfg=cfg, input_ctrl=None, ocr=None, logger=_DummyLogger())
    live_options = [
        {"kind": "artifact", "name": "Artifact - AS", "sub_tab": "Physical", "current_level": 100, "max_level": 100, "cost_x1": None},
        {"kind": "artifact", "name": "Artifact - AS", "sub_tab": "Agility", "current_level": 90, "max_level": 100, "cost_x1": 100},
        {"kind": "artifact", "name": "Artifact - CRT", "sub_tab": "Physical", "current_level": 100, "max_level": 100, "cost_x1": None},
        {"kind": "artifact", "name": "Artifact - CRT", "sub_tab": "Agility", "current_level": 90, "max_level": 100, "cost_x1": 100},
    ]

    planned, _ = spender._plan_spend_queue(
        ore=500,
        session_lvmax=set(),
        daily_exhausted=False,
        live_options=live_options,
    )
    assert [(r.sub_tab, r.item) for r, _, _ in planned] == [
        ("Agile", "Artifact - AS"),
        ("Agile", "Artifact - CRT"),
    ]


def test_daily_exchange_limits_partial_exhaustion_keeps_remaining_subtabs():
    cfg = TuneUpConfig(
        enabled=True,
        use_tracker=False,
        priority_queue=[
            TuneUpRule(tab="Daily", sub_tab="Skill Report I", item="Aggressive Skill Report I"),
            TuneUpRule(tab="Daily", sub_tab="Skill Report II", item="Aggressive Skill Report II"),
        ],
    )

    class _DummyLogger:
        def status(self, _msg: str) -> None:
            pass

        def debug(self, _msg: str) -> None:
            pass

    spender = TuneUpSpender(cfg=cfg, input_ctrl=None, ocr=None, logger=_DummyLogger())
    planned, _ = spender._plan_spend_queue(
        ore=500,
        session_lvmax=set(),
        daily_exhausted=False,
        exhausted_daily_subtabs={"skill report i"},
    )
    assert [(r.sub_tab, r.item) for r, _, _ in planned] == [
        ("Skill Report II", "Aggressive Skill Report II"),
    ]


def test_match_card_rule_normalizes_roman_ii_and_single_card_daily_disk_fallback(
    tmp_path: Path,
):
    from muvluv_assist.maze.tuneup import _match_card_rule

    for ocr_variant in (
        "Aggressive Skill Report Il",
        "Aggressive Skill Report 11",
        "Aggressive Skill Report \u2161",
        "Aggressive Skill Report 2",
    ):
        cards = [
            TuneUpCard(
                title=ocr_variant,
                level_text="Today's Limit: 5/5",
                button_state="action",
                button_xy=(600, 300),
                cost=20,
            )
        ]
        matched = _match_card_rule(cards, "Aggressive Skill Report II")
        assert matched is not None
        assert matched.title == ocr_variant

    # Single-card Daily sub-tab fallback when OCR misreads short "Disk" as "Oisk"
    dummy_frame = np.zeros((1013, 1920, 3), dtype=np.uint8)

    class _DailyDiskOcr:
        def read_text(self, _bgr, enhance: bool = True) -> str:
            return ""

        def read_int(self, _bgr) -> int | None:
            return None

    class _DiskUiInput:
        def __init__(self) -> None:
            self.button_clicks: list[tuple[str, str]] = []
            self.client_clicks: list[tuple[int, int]] = []
            self._ore = 100

        def get_state(self):
            return {
                "ok": True,
                "maze": {
                    "ore": self._ore,
                    "tuneup_store": {
                        "active": True,
                        "ore": self._ore,
                        "category": "Daily",
                        "magnification": "Single",
                    },
                },
            }

        def get_ui(self):
            return {
                "ok": True,
                "screen_width": 1920,
                "screen_height": 1013,
                "buttons": [
                    {
                        "name": "DiskTab",
                        "path": "TuneUp/SubTabs/Disk",
                        "text": "Disk",
                        "x": 840,
                        "y": 175,
                        "interactable": True,
                    }
                ],
            }

        def click_button(self, path, fallback_canonical_xy=None, client_size=None, text=""):
            self.button_clicks.append((path, text))
            return True

        def click_client(self, hwnd, canonical_xy, client_size):
            self.client_clicks.append(canonical_xy)
            self._ore = 0
            return True

    cfg = TuneUpConfig(
        enabled=True,
        spend_mode="single",
        use_tracker=False,
        sweep_type_gear_fallback=False,
        priority_queue=[TuneUpRule(tab="Daily", sub_tab="Disk", item="Disk")],
    )
    logger = _make_logger(tmp_path)
    inp = _DiskUiInput()
    try:
        spender = TuneUpSpender(
            cfg,
            _DailyDiskOcr(),  # type: ignore[arg-type]
            inp,  # type: ignore[arg-type]
            logger,
            settle_sec=0.0,
            toast_wait_sec=0.0,
            sleep_fn=lambda _s: None,
        )
        oisk_card = TuneUpCard(
            title="Oisk",
            level_text="Stock: 10",
            button_state="action",
            button_xy=(777, 333),
            cost=50,
        )
        spender.inspect_cards = lambda _bgr: [oisk_card]  # type: ignore[method-assign]
        spender.read_daily_limit = lambda _bgr: (1, 1)  # type: ignore[method-assign]

        remaining = spender.run_spend_session(101, CANONICAL_SIZE, lambda: dummy_frame)
    finally:
        logger.close()

    assert remaining == 0
    assert inp.button_clicks == [("TuneUp/SubTabs/Disk", "Disk")]
    assert inp.client_clicks == [(777, 333), TUNEUP_DONE_PT]


def test_tuneup_spender_chrome_buttons_use_click_button_when_ui_has_them(tmp_path: Path):
    dummy_frame = np.zeros((1013, 1920, 3), dtype=np.uint8)

    class _NoopOcr:
        def read_text(self, _bgr, enhance: bool = True) -> str:
            return ""

        def read_int(self, _bgr) -> int | None:
            return None

    class _ChromeUiInput:
        def __init__(self) -> None:
            self.button_clicks: list[tuple[str, tuple[int, int] | None, tuple[int, int] | None, str]] = []
            self.client_clicks: list[tuple[int, tuple[int, int], tuple[int, int]]] = []
            self.category = "Mining"
            self.mag = "Single"

        def get_state(self):
            return {
                "ok": True,
                "maze": {
                    "ore": 100,
                    "tuneup_store": {
                        "active": True,
                        "ore": 100,
                        "category": self.category,
                        "magnification": self.mag,
                    },
                },
            }

        def get_ui(self):
            return {
                "ok": True,
                "screen_width": 1920,
                "screen_height": 1080,
                "buttons": [
                    {
                        "name": "ArtifactsTab",
                        "path": "TuneUp/Tabs/Artifacts",
                        "text": "Artifacts",
                        "x": 105,
                        "y": 768,
                        "interactable": True,
                    },
                    {
                        "name": "MagnificationButton",
                        "path": "TuneUp/Header/MagnificationButton",
                        "text": "x1" if self.mag == "Single" else "Max",
                        "x": 1720,
                        "y": 186,
                        "interactable": True,
                    },
                    {
                        "name": "DoneButton",
                        "path": "TuneUp/Footer/DoneButton",
                        "text": "Done",
                        "x": 1755,
                        "y": 992,
                        "interactable": True,
                    },
                ],
            }

        def click_button(self, path, fallback_canonical_xy=None, client_size=None, text=""):
            self.button_clicks.append((path, fallback_canonical_xy, client_size, text))
            if path == "TuneUp/Tabs/Artifacts":
                self.category = "Artifact"
            elif path == "TuneUp/Header/MagnificationButton":
                self.mag = "Max"
            return True

        def click_client(self, hwnd, canonical_xy, client_size):
            self.client_clicks.append((hwnd, canonical_xy, client_size))
            return True

    logger = _make_logger(tmp_path)
    inp = _ChromeUiInput()
    try:
        spender = TuneUpSpender(
            TuneUpConfig(),
            _NoopOcr(),  # type: ignore[arg-type]
            inp,  # type: ignore[arg-type]
            logger,
            settle_sec=0.0,
            toast_wait_sec=0.0,
            sleep_fn=lambda _s: None,
        )

        # 1. _navigate_tab("Artifacts") clicks via click_button
        frame_out, active_tab, changed = spender._navigate_tab(
            "Artifacts", dummy_frame, "Mining", 101, (1920, 1080), lambda: dummy_frame
        )
        assert frame_out is not None
        assert active_tab == "Artifacts"
        assert changed is True

        # 2. ensure_multiplier("Max") clicks via click_button and updates _last_capture
        spender._last_capture = None
        assert spender.ensure_multiplier("Max", 101, (1920, 1080), lambda: dummy_frame) is True
        assert spender._last_capture is not None

        # 3. _finish_with_done clicks Done via click_button
        assert spender._finish_with_done(100, 101, (1920, 1080)) == 100
    finally:
        logger.close()

    assert inp.client_clicks == []
    assert [p for p, _, _, _ in inp.button_clicks] == [
        "TuneUp/Tabs/Artifacts",
        "TuneUp/Header/MagnificationButton",
        "TuneUp/Footer/DoneButton",
    ]
    assert inp.button_clicks[0][1] == (105, 720)
    assert inp.button_clicks[2][1] == (1755, 930)


def test_stale_affordable_count_zero_with_live_ore_above_min_cost_does_not_skip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    dummy = np.zeros((1013, 1920, 3), dtype=np.uint8)
    btn_funds = (906, 326)

    class _NoopOcr:
        def read_text(self, _crop, enhance: bool = True) -> str:
            return ""

        def read_int(self, _crop) -> int | None:
            return None

    def _run_case(name: str, include_options: bool) -> tuple[int, list[tuple[int, int]]]:
        state = {"ore": 80, "lv": 110}

        class _BridgeInput(RecordingInput):
            def get_state(self):
                tu_phase: dict[str, object] = {
                    "exchange_limits": [],
                    "min_option_cost": 50,
                    "affordable_count": 0,  # Stale C# count!
                    "options_count": 1,
                }
                if include_options:
                    tu_phase["options"] = [
                        {
                            "option_id": 1,
                            "kind": "mining",
                            "category": "Mining",
                            "name": "Mining Rate (Funds)",
                            "sub_tab": "",
                            "current_level": state["lv"],
                            "max_level": 120,
                            "cost_x1": 50,
                            "remaining_limit": None,
                        }
                    ]
                return {
                    "ok": True,
                    "maze": {
                        "ore": state["ore"],
                        "tuneup_store": {
                            "active": True,
                            "ore": state["ore"],
                            "category": "Mining",
                            "magnification": "Single",
                            "limit_was_increased": False,
                        },
                        "tuneup_phase": tu_phase,
                    },
                }

        inp = _BridgeInput()
        inp.on_click = lambda xy: (
            state.__setitem__("ore", state["ore"] - 50) or state.__setitem__("lv", state["lv"] + 1)
            if xy == btn_funds and state["ore"] >= 50
            else None
        )
        cfg = TuneUpConfig(
            spend_mode="single",
            use_tracker=False,
            sweep_type_gear_fallback=False,
            priority_queue=[TuneUpRule(tab="Mining", item="Mining Rate (Funds)")],
        )
        logger = AssistLogger(tmp_path / name)
        try:
            spender = TuneUpSpender(
                cfg,
                _NoopOcr(),  # type: ignore[arg-type]
                inp,  # type: ignore[arg-type]
                logger,
                settle_sec=0.0,
                toast_wait_sec=0.0,
                sleep_fn=lambda _s: None,
            )
            monkeypatch.setattr(
                spender,
                "inspect_cards",
                lambda _bgr: [
                    TuneUpCard(
                        title="Mining Rate (Funds)",
                        level_text=f"Lv{state['lv']}/120",
                        button_state="action" if state["ore"] >= 50 else "not_enough",
                        button_xy=btn_funds,
                        cost=50 if state["ore"] >= 50 else None,
                    )
                ],
            )
            rem = spender.run_spend_session(501, CANONICAL_SIZE, lambda: dummy)
        finally:
            logger.close()
        return rem, [xy for _, xy, _ in inp.clicks]

    rem_with_opts, clicks_with_opts = _run_case("stale_aff_with_opts", include_options=True)
    assert rem_with_opts == 30
    assert clicks_with_opts == [btn_funds, TUNEUP_DONE_PT]

    rem_no_opts, clicks_no_opts = _run_case("stale_aff_no_opts", include_options=False)
    assert rem_no_opts == 30
    assert clicks_no_opts == [btn_funds, TUNEUP_DONE_PT]

    # When all live_options are LvMAX or daily-exhausted, cleanly exit with Done only.
    class _AllDoneBridgeInput(RecordingInput):
        def get_state(self):
            return {
                "ok": True,
                "maze": {
                    "ore": 80,
                    "tuneup_store": {
                        "active": True,
                        "ore": 80,
                        "category": "Mining",
                        "magnification": "Single",
                    },
                    "tuneup_phase": {
                        "exchange_limits": [],
                        "min_option_cost": None,
                        "affordable_count": 0,
                        "options_count": 2,
                        "options": [
                            {
                                "option_id": 1,
                                "kind": "mining",
                                "category": "Mining",
                                "name": "Mining Rate (Funds)",
                                "sub_tab": "",
                                "current_level": 120,
                                "max_level": 120,
                                "cost_x1": None,
                                "remaining_limit": None,
                            },
                            {
                                "option_id": 2,
                                "kind": "daily",
                                "category": "Daily",
                                "name": "Aggressive Skill Report I",
                                "sub_tab": "Skill Report I",
                                "current_level": None,
                                "max_level": None,
                                "cost_x1": 20,
                                "remaining_limit": 0,
                            },
                        ],
                    },
                },
            }

    inp_done = _AllDoneBridgeInput()
    logger_done = AssistLogger(tmp_path / "all_done_opts")
    try:
        spender_done = TuneUpSpender(
            TuneUpConfig(spend_mode="single", use_tracker=False, sweep_type_gear_fallback=True),
            _NoopOcr(),  # type: ignore[arg-type]
            inp_done,  # type: ignore[arg-type]
            logger_done,
            settle_sec=0.0,
            toast_wait_sec=0.0,
            sleep_fn=lambda _s: None,
        )
        assert spender_done.run_spend_session(502, CANONICAL_SIZE, lambda: dummy) == 80
        assert [xy for _, xy, _ in inp_done.clicks] == [TUNEUP_DONE_PT]
    finally:
        logger_done.close()


def test_sweep_remaining_ore_when_already_on_type_gear_checks_all_subtabs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    dummy = np.zeros((1013, 1920, 3), dtype=np.uint8)
    btn_xy = (906, 326)
    state = {"ore": 70, "sub_tab": "Physical", "en_lv": 109}
    inspected_subtabs: list[str] = []

    class _NoopOcr:
        def read_text(self, _crop, enhance: bool = True) -> str:
            return ""

        def read_int(self, _crop) -> int | None:
            return None

    class _TypeGearBridgeInput(RecordingInput):
        def get_state(self):
            return {
                "ok": True,
                "maze": {
                    "ore": state["ore"],
                    "tuneup_store": {
                        "active": True,
                        "ore": state["ore"],
                        "category": "TypeEquipment",
                        "magnification": "Single",
                    },
                },
            }

    inp = _TypeGearBridgeInput()

    def on_click(xy: tuple[int, int]) -> None:
        if xy == btn_xy:
            if state["sub_tab"] == "EN" and state["ore"] >= 30 and state["en_lv"] < 110:
                state["ore"] -= 30
                state["en_lv"] += 1
            elif state["sub_tab"] == "Agile" and state["ore"] >= 40:
                state["ore"] -= 40

    inp.on_click = on_click
    cfg = TuneUpConfig(
        spend_mode="single",
        use_tracker=False,
        sweep_type_gear_fallback=True,
        priority_queue=[],
    )
    logger = AssistLogger(tmp_path / "sweep_already_tg")
    try:
        spender = TuneUpSpender(
            cfg,
            _NoopOcr(),  # type: ignore[arg-type]
            inp,  # type: ignore[arg-type]
            logger,
            settle_sec=0.0,
            toast_wait_sec=0.0,
            sleep_fn=lambda _s: None,
        )

        # Already on Type Gear -> real _navigate_tab returns tab_changed=False!
        def fake_nav_subtab(sub_tab, frame, assumed_subtab, hwnd, csize, cap):
            state["sub_tab"] = sub_tab
            return (frame, sub_tab.lower())

        def fake_inspect(_bgr):
            inspected_subtabs.append(state["sub_tab"])
            if state["sub_tab"] == "Physical":
                return [
                    TuneUpCard("Phys. Type Sensor", "Lv110/110", "lvmax", btn_xy, None),
                ]
            if state["sub_tab"] == "EN":
                if state["en_lv"] >= 110:
                    return [TuneUpCard("EN Type Sensor", "Lv110/110", "lvmax", btn_xy, None)]
                return [
                    TuneUpCard(
                        "EN Type Sensor",
                        f"Lv{state['en_lv']}/110",
                        "action" if state["ore"] >= 30 else "not_enough",
                        btn_xy,
                        30 if state["ore"] >= 30 else None,
                    ),
                ]
            return [
                TuneUpCard(
                    "Agile Type Sensor",
                    "Lv10/110",
                    "action" if state["ore"] >= 40 else "not_enough",
                    btn_xy,
                    40 if state["ore"] >= 40 else None,
                ),
            ]

        monkeypatch.setattr(spender, "_navigate_subtab", fake_nav_subtab)
        monkeypatch.setattr(spender, "inspect_cards", fake_inspect)

        rem = spender.run_spend_session(601, CANONICAL_SIZE, lambda: dummy)
        assert rem == 0
        assert "Physical" in inspected_subtabs
        assert "EN" in inspected_subtabs
        assert "Agile" in inspected_subtabs
        assert [xy for _, xy, _ in inp.clicks].count(btn_xy) == 2
        assert inp.clicks[-1][1] == TUNEUP_DONE_PT
    finally:
        logger.close()


@pytest.mark.parametrize("start_ore", [6, 9, 11])
def test_partial_ore_artifacts_spend_to_zero_zero_ocr_live_cards(tmp_path: Path, start_ore: int):
    """Ore=6/9/11 when cost_x1=100 spends to 0 via live tuneup_store.cards with zero OCR."""
    dummy_frame = np.zeros((1013, 1920, 3), dtype=np.uint8)
    card_path = "1/Container/UpgradeButtonContainer/Button Variant Purchase"
    state = {"ore": start_ore, "category": "Artifact", "mag": "Single"}

    class _StrictZeroOcr:
        def read_text(self, _crop, enhance: bool = True) -> str:
            raise AssertionError("OCR read_text must not be called when live tuneup_store.cards are present")

        def read_int(self, _crop) -> int | None:
            raise AssertionError("OCR read_int must not be called when live tuneup_store.cards are present")

    class _LiveCardBridgeInput:
        def __init__(self) -> None:
            self.button_clicks: list[tuple[str, tuple[int, int] | None]] = []
            self.client_clicks: list[tuple[int, int]] = []

        def get_state(self):
            return {
                "ok": True,
                "maze": {
                    "ore": state["ore"],
                    "tuneup_store": {
                        "active": True,
                        "ore": state["ore"],
                        "category": state["category"],
                        "magnification": state["mag"],
                        "limit_was_increased": False,
                        "cards": [
                            {
                                "option_id": 101,
                                "name": "Artifact - ATK",
                                "current_level": 112,
                                "status_text": "Lv112/120",
                                "is_max": False,
                                "disable_reason": "Shortage" if state["ore"] <= 0 else "None",
                                "amount": 100,
                                "button_path": card_path,
                                "button_text": "Use",
                                "interactable": state["ore"] > 0,
                                "x": 1641,
                                "y": 326,
                            }
                        ],
                    },
                    "tuneup_phase": {
                        "exchange_limits": [],
                        "min_option_cost": 1,
                        "affordable_count": 1 if state["ore"] >= 1 else 0,
                        "options_count": 1,
                        "options": [
                            {
                                "option_id": 101,
                                "kind": "artifact",
                                "category": "Artifact",
                                "name": "Artifact - ATK",
                                "sub_tab": "Physical",
                                "current_level": 112,
                                "max_level": 120,
                                "level_progress": 0.4,
                                "allows_partial_ore": True,
                                "min_spend_cost": 1,
                                "cost_x1": 100,
                                "remaining_limit": None,
                            }
                        ],
                    },
                },
            }

        def get_ui(self):
            return {
                "ok": True,
                "screen_width": 1920,
                "screen_height": 1013,
                "buttons": [
                    {
                        "name": "Physical",
                        "path": "TuneUp/SubTabs/Physical",
                        "text": "Physical",
                        "x": 300,
                        "y": 175,
                        "interactable": True,
                    },
                    {
                        "name": "DoneButton",
                        "path": "TuneUp/Footer/DoneButton",
                        "text": "Done",
                        "x": 1755,
                        "y": 931,
                        "interactable": True,
                    },
                ],
            }

        def click_button(self, path, fallback_canonical_xy=None, client_size=None, text=""):
            self.button_clicks.append((path, fallback_canonical_xy))
            if path == card_path:
                state["ore"] = 0
            return True

        def click_client(self, hwnd, canonical_xy, client_size):
            self.client_clicks.append(canonical_xy)
            return True

    inp = _LiveCardBridgeInput()
    cfg = TuneUpConfig(
        enabled=True,
        spend_mode="single",
        use_tracker=False,
        sweep_type_gear_fallback=False,
        priority_queue=[TuneUpRule(tab="Artifacts", sub_tab="Physical", item="Artifact - ATK")],
    )
    logger = _make_logger(tmp_path / f"partial_{start_ore}")
    try:
        spender = TuneUpSpender(
            cfg,
            _StrictZeroOcr(),  # type: ignore[arg-type]
            inp,  # type: ignore[arg-type]
            logger,
            settle_sec=0.0,
            toast_wait_sec=0.0,
            sleep_fn=lambda _s: None,
        )
        rem = spender.run_spend_session(701, CANONICAL_SIZE, lambda: dummy_frame)
        assert rem == 0
        assert inp.client_clicks == []
        assert (card_path, (1641, 326)) in inp.button_clicks
        assert inp.button_clicks[-1][0] == "TuneUp/Footer/DoneButton"
    finally:
        logger.close()


def test_daily_alias_matching_and_skip_when_below_fixed_cost(tmp_path: Path):
    dummy_frame = np.zeros((1013, 1920, 3), dtype=np.uint8)

    class _NoopOcr:
        def read_text(self, _crop, enhance: bool = True) -> str:
            return ""

        def read_int(self, _crop) -> int | None:
            return None

    # 1. Older DLL with empty sub_tab on daily still matches exact Daily alias ("Disk" <-> "Update Disc"),
    #    and when ore=15 < fixed cost=50 with no partial-Ore targets remaining, cleanly exits with Done.
    cfg = TuneUpConfig(
        enabled=True,
        spend_mode="single",
        use_tracker=False,
        sweep_type_gear_fallback=False,
        priority_queue=[
            TuneUpRule(tab="Daily", sub_tab="Disk", item="Disk"),
            TuneUpRule(tab="Daily", sub_tab="Unit", item="Unit"),
        ],
    )
    old_style_opts = [
        {
            "option_id": 10,
            "kind": "daily",
            "category": "Daily",
            "name": "Update Disc",
            "sub_tab": "",  # older DLL omitted sub_tab
            "cost_x1": 50,
            "remaining_limit": 2,
        },
        {
            "option_id": 11,
            "kind": "daily",
            "category": "Daily",
            "name": "Update Unit",
            "sub_tab": "Unit",
            "cost_x1": 40,
            "remaining_limit": 2,
        },
    ]
    matched_disk = TuneUpSpender._match_live_option(cfg.priority_queue[0], "Daily", old_style_opts)
    matched_unit = TuneUpSpender._match_live_option(cfg.priority_queue[1], "Daily", old_style_opts)
    assert matched_disk is not None and matched_disk["option_id"] == 10
    assert matched_unit is not None and matched_unit["option_id"] == 11

    class _LowOreDailyInput(RecordingInput):
        def get_state(self):
            return {
                "ok": True,
                "maze": {
                    "ore": 15,
                    "tuneup_store": {
                        "active": True,
                        "ore": 15,
                        "category": "Daily",
                        "magnification": "Single",
                    },
                    "tuneup_phase": {
                        "exchange_limits": [
                            {"group_id": 1, "group_name": "Disk", "remaining_limit": 2},
                            {"group_id": 2, "group_name": "Unit", "remaining_limit": 2},
                        ],
                        "min_option_cost": 40,
                        "affordable_count": 0,
                        "options_count": 2,
                        "options": old_style_opts,
                    },
                },
            }

    inp = _LowOreDailyInput()
    logger = _make_logger(tmp_path / "daily_skip_low_ore")
    try:
        spender = TuneUpSpender(
            cfg,
            _NoopOcr(),  # type: ignore[arg-type]
            inp,  # type: ignore[arg-type]
            logger,
            settle_sec=0.0,
            toast_wait_sec=0.0,
            sleep_fn=lambda _s: None,
        )
        rem = spender.run_spend_session(702, CANONICAL_SIZE, lambda: dummy_frame)
        assert rem == 15
        assert [xy for _, xy, _ in inp.clicks] == [TUNEUP_DONE_PT]
    finally:
        logger.close()


def test_classify_card_button_recognizes_use_across_white_pink_cyan(tmp_path: Path):
    from muvluv_assist.vision.roi import Box

    logger = _make_logger(tmp_path / "classify_use")
    try:
        for color_bgr, label in (
            ((245, 245, 245), "Use"),   # white
            ((160, 80, 235), "Use"),    # pink
            ((235, 195, 45), "Use"),    # cyan
        ):
            frame = np.zeros((1013, 1920, 3), dtype=np.uint8)
            btn_box = Box(800, 300, 1000, 360)
            cost_box = Box(840, 365, 960, 405)
            frame[btn_box.y1 : btn_box.y2, btn_box.x1 : btn_box.x2] = color_bgr

            class _UseOcr:
                def read_text(self, _crop, enhance: bool = True) -> str:
                    return label

                def read_int(self, _crop) -> int | None:
                    return 100

            spender = TuneUpSpender(
                TuneUpConfig(),
                _UseOcr(),  # type: ignore[arg-type]
                RecordingInput(),  # type: ignore[arg-type]
                logger,
            )
            btn_state, cost = spender._classify_card_button(frame, btn_box, cost_box, "Lv112/120")
            assert btn_state == "action"
            assert cost == 100

        # Cyan with "Not enough Ore" must still classify as not_enough
        frame_ne = np.zeros((1013, 1920, 3), dtype=np.uint8)
        btn_box = Box(800, 300, 1000, 360)
        cost_box = Box(840, 365, 960, 405)
        frame_ne[btn_box.y1 : btn_box.y2, btn_box.x1 : btn_box.x2] = (235, 195, 45)

        class _NotEnoughOcr:
            def read_text(self, _crop, enhance: bool = True) -> str:
                return "Not enough Ore"

            def read_int(self, _crop) -> int | None:
                return None

        spender_ne = TuneUpSpender(
            TuneUpConfig(),
            _NotEnoughOcr(),  # type: ignore[arg-type]
            RecordingInput(),  # type: ignore[arg-type]
            logger,
        )
        btn_state_ne, _ = spender_ne._classify_card_button(frame_ne, btn_box, cost_box, "Lv112/120")
        assert btn_state_ne == "not_enough"
    finally:
        logger.close()


def test_artifact_crystal_tuneup_mappings_and_no_cross_match():
    from muvluv_assist.ui.app import _DEFAULT_SUBTAB_BY_ITEM, _TUNEUP_ITEMS_BY_TAB_SUBTAB

    crystal_items = (
        "Artifact Crystal - HP",
        "Artifact Crystal - ATK",
        "Artifact Crystal - DEF",
    )
    for subtab in ("Physical", "EN", "Agile"):
        tab_items = _TUNEUP_ITEMS_BY_TAB_SUBTAB[("Artifacts", subtab)]
        for item in crystal_items:
            assert item in tab_items

    for item in crystal_items:
        assert _DEFAULT_SUBTAB_BY_ITEM[item] == "Physical"

    live_opts = [
        {
            "option_id": 1,
            "kind": "artifact",
            "category": "Artifacts",
            "sub_tab": "Physical",
            "name": "Artifact - HP",
            "cost_x1": 10,
        },
        {
            "option_id": 2,
            "kind": "artifact",
            "category": "Artifacts",
            "sub_tab": "Physical",
            "name": "Artifact Crystal - HP",
            "cost_x1": 25,
        },
    ]
    rule_base = TuneUpRule(tab="Artifacts", sub_tab="Physical", item="Artifact - HP")
    rule_crystal = TuneUpRule(tab="Artifacts", sub_tab="Physical", item="Artifact Crystal - HP")

    matched_base = TuneUpSpender._match_live_option(rule_base, "Artifacts", live_opts)
    matched_crystal = TuneUpSpender._match_live_option(rule_crystal, "Artifacts", live_opts)
    assert matched_base is not None and matched_base["option_id"] == 1
    assert matched_crystal is not None and matched_crystal["option_id"] == 2

    # Ensure no cross-matching when only the sibling item is present
    assert TuneUpSpender._match_live_option(rule_crystal, "Artifacts", [live_opts[0]]) is None
    assert TuneUpSpender._match_live_option(rule_base, "Artifacts", [live_opts[1]]) is None


def test_issue1_unreadable_multiplier_early_abort_and_x1_tab_cache(
    ocr_engine: OcrEngine, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    dummy = np.zeros((1013, 1920, 3), dtype=np.uint8)

    # 1. ensure_multiplier aborts in 2 clicks on consecutive empty reads ("") and logs warning
    logger1 = AssistLogger(tmp_path / "empty_abort")
    try:
        rec1 = RecordingInput()
        spender1 = TuneUpSpender(TuneUpConfig(), ocr_engine, rec1, logger1, settle_sec=0.0)
        monkeypatch.setattr(spender1, "read_multiplier", lambda _bgr: "")
        assert not spender1.ensure_multiplier("Max", 10, CANONICAL_SIZE, lambda: dummy, max_cycles=6)
        assert len(rec1.clicks) == 2
        status1 = (tmp_path / "empty_abort" / "status.log").read_text(encoding="utf-8")
        assert "[WARNING]" in status1
        assert "Multiplier unreadable ('?') after 2 cycle(s)" in status1
    finally:
        logger1.close()

    # 2. run_spend_session with spend_mode='maximal', step_down_to_x1=True, and unreadable multiplier:
    #    must NOT repeat 6-cycle Max or 6-cycle x1 loops across rules or _sweep_remaining_ore!
    logger2 = AssistLogger(tmp_path / "session_unreadable")
    try:
        cfg2 = TuneUpConfig(
            spend_mode="maximal",
            step_down_to_x1=True,
            sweep_type_gear_fallback=True,
            use_tracker=False,
            priority_queue=[
                TuneUpRule(tab="Mining", item="Mining Rate (Funds)"),
                TuneUpRule(tab="Mining", item="Mining Rate (Technical Report)"),
                TuneUpRule(tab="Type Gear", sub_tab="Physical", item="Phys. Type Sensor"),
            ],
        )
        rec2 = RecordingInput()
        spender2 = TuneUpSpender(cfg2, ocr_engine, rec2, logger2, settle_sec=0.0)
        monkeypatch.setattr(spender2, "read_ore", lambda _bgr: 120)
        monkeypatch.setattr(spender2, "read_multiplier", lambda _bgr: "")
        monkeypatch.setattr(
            spender2,
            "_navigate_tab",
            lambda target, frame, assumed, hwnd, csize, cap: (frame, target, True),
        )
        monkeypatch.setattr(
            spender2,
            "_navigate_subtab",
            lambda sub_tab, frame, assumed, hwnd, csize, cap: (frame, sub_tab),
        )
        monkeypatch.setattr(spender2, "inspect_cards", lambda _bgr: [])
        rem = spender2.run_spend_session(11, CANONICAL_SIZE, lambda: dummy)
        assert rem == 120
        cycle_clicks = [xy for _, xy, _ in rec2.clicks if xy == TUNEUP_MULT_CYCLE_PT]
        assert len(cycle_clicks) == 2
        assert rec2.clicks[-1][1] == TUNEUP_DONE_PT
    finally:
        logger2.close()

    # 3. When Max fails (x10 only) AND x1 also fails/stays unreadable on a tab, (tab, "x1") is cached
    #    so subsequent rules / sweep subtabs on that tab do not repeat x1 cycles.
    logger3 = AssistLogger(tmp_path / "tab_x1_cache")
    try:
        cfg3 = TuneUpConfig(
            spend_mode="maximal",
            step_down_to_x1=True,
            sweep_type_gear_fallback=True,
            use_tracker=False,
            priority_queue=[
                TuneUpRule(tab="Type Gear", sub_tab="Physical", item="Phys. Type Sensor"),
                TuneUpRule(tab="Type Gear", sub_tab="EN", item="EN Type Sensor"),
            ],
        )
        rec3 = RecordingInput()
        spender3 = TuneUpSpender(cfg3, ocr_engine, rec3, logger3, settle_sec=0.0)
        monkeypatch.setattr(spender3, "read_ore", lambda _bgr: 120)
        monkeypatch.setattr(spender3, "read_multiplier", lambda _bgr: "x10")
        monkeypatch.setattr(
            spender3,
            "_navigate_tab",
            lambda target, frame, assumed, hwnd, csize, cap: (frame, target, True),
        )
        monkeypatch.setattr(
            spender3,
            "_navigate_subtab",
            lambda sub_tab, frame, assumed, hwnd, csize, cap: (frame, sub_tab),
        )
        monkeypatch.setattr(spender3, "inspect_cards", lambda _bgr: [])
        rem3 = spender3.run_spend_session(12, CANONICAL_SIZE, lambda: dummy)
        assert rem3 == 120
        cycle_clicks3 = [xy for _, xy, _ in rec3.clicks if xy == TUNEUP_MULT_CYCLE_PT]
        # 2 clicks on first rule for Max + 2 clicks on first rule for x1 = 4 total (EN + 3 sweep subtabs = 0!)
        assert len(cycle_clicks3) == 4
    finally:
        logger3.close()


def test_read_multiplier_ui_fallback_and_capture_transition_guard(tmp_path: Path):
    # 1. read_multiplier checks live /ui button containing "magnification", ignores "Multiplier" label
    class _UiMultInput:
        def __init__(self, buttons: list[dict[str, object]]) -> None:
            self._buttons = buttons

        def get_state(self):
            return {"ok": True, "maze": {"tuneup_store": {"active": True, "magnification": ""}}}

        def get_ui(self):
            return {"ok": True, "buttons": self._buttons}

    class _FailOcr:
        def read_text(self, _crop, enhance: bool = True) -> str:
            return ""

        def read_int(self, _crop) -> int | None:
            return None

    logger = AssistLogger(tmp_path / "ui_mult")
    try:
        inp_valid = _UiMultInput(
            [
                {"name": "MultiplierLabel", "path": "Header/Multiplier", "text": "Multiplier", "active": True},
                {"name": "MagnificationBtn", "path": "Header/MagnificationButton", "text": "×10", "active": True},
            ]
        )
        sp = TuneUpSpender(TuneUpConfig(), _FailOcr(), inp_valid, logger, settle_sec=0.0)  # type: ignore[arg-type]
        assert sp.read_multiplier(None) == "x10"

        inp_generic = _UiMultInput(
            [{"name": "MagnificationBtn", "path": "Header/MagnificationButton", "text": "Multiplier", "active": True}]
        )
        sp_gen = TuneUpSpender(TuneUpConfig(), _FailOcr(), inp_generic, logger, settle_sec=0.0)  # type: ignore[arg-type]
        assert sp_gen.read_multiplier(None) == ""

        # 2. _capture must still settle & recapture on transition frame even when MemoryDB read_ore is available
        class _MemInput:
            def get_state(self):
                return {"ok": True, "maze": {"tuneup_store": {"active": True, "ore": 250}}}

        sleeps: list[float] = []
        transition_frame = np.zeros((1013, 1920, 3), dtype=np.uint8)
        settled_frame = _make_synthetic_tuneup_frame(ore=250, mult="x1", active_tab="Mining")
        frames = iter([transition_frame, settled_frame])
        sp_cap = TuneUpSpender(
            TuneUpConfig(),
            _FailOcr(),  # type: ignore[arg-type]
            _MemInput(),  # type: ignore[arg-type]
            logger,
            settle_sec=0.45,
            sleep_fn=sleeps.append,
        )
        got = sp_cap._capture(lambda: next(frames))
        assert got is settled_frame
        assert sleeps == [0.45]
    finally:
        logger.close()


