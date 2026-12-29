"""Tests for PySide6 desktop UI, config round-tripping, and worker log streaming."""

from __future__ import annotations

import os
from pathlib import Path
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtGui import QFontDatabase
from PySide6.QtWidgets import QApplication

from muvluv_assist.config import AppConfig, TuneUpRule, load_config, save_config
from muvluv_assist.logging_setup import AssistLogger
from muvluv_assist.ui.app import MainWindow, MazeWorker


def _qt_app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    if not QFontDatabase.families():
        for font_path in (
            Path(r"C:\Windows\Fonts\CascadiaMono.ttf"),
            Path(r"C:\Windows\Fonts\consola.ttf"),
        ):
            if font_path.is_file():
                QFontDatabase.addApplicationFont(str(font_path))
                break
    return app


def test_save_config_round_trip_and_logger_callbacks(tmp_path: Path):
    cfg = AppConfig()
    cfg.start_area.mode = "fixed"
    cfg.start_area.target_area = 20
    cfg.combat.on_defeat = "stop"
    cfg.tune_up.spend_mode = "multiple"
    cfg.tune_up.priority_queue = [
        TuneUpRule(tab="Daily", sub_tab="Skill Report I", item="Aggressive Skill Report I"),
        TuneUpRule(tab="Mining", item="Mining Rate (Funds)"),
    ]

    out_yaml = tmp_path / "config.yaml"
    save_config(cfg, out_yaml)
    reloaded = load_config(out_yaml)

    assert reloaded.window.canonical_size == (1920, 1013)
    assert reloaded.start_area.mode == "fixed"
    assert reloaded.start_area.target_area == 20
    assert reloaded.combat.on_defeat == "stop"
    assert reloaded.tune_up.spend_mode == "multiple"
    assert reloaded.tune_up.priority_queue == cfg.tune_up.priority_queue

    statuses: list[str] = []
    debugs: list[str] = []
    panels: list[str] = []
    logger = AssistLogger(
        tmp_path / "logs",
        verbose=True,
        on_status=statuses.append,
        on_debug=debugs.append,
        on_panel=panels.append,
    )
    try:
        logger.status("hello")
        logger.debug("dbg")
        logger.update_panel(1, "020", "1/8", "100", "LOBBY", False)
    finally:
        logger.close()

    assert statuses == ["hello"]
    assert debugs == ["dbg"]
    assert len(panels) == 1
    assert "Area 020" in panels[0]


def test_main_window_navigation_and_config_editing(tmp_path: Path):
    app = _qt_app()
    cfg_path = tmp_path / "config.yaml"
    save_config(AppConfig(), cfg_path)

    win = MainWindow(config_path=cfg_path, log_dir=tmp_path / "logs")
    try:
        assert win.nav_buttons["Main"].isChecked()
        assert win.start_btn.text() == "Start Daily Routine"
        assert "Daily" in win.tuneup_tab_buttons
        assert bool(win.windowFlags() & win.windowFlags().FramelessWindowHint)
        if (Path(__file__).resolve().parents[1] / "mascot.png").is_file():
            assert win.mascot_label is not None

        for tab_name in ("Main", "Main Quest", "Simulation", "Exercises", "Event", "Setting", "Team Solver", "Maze Dive"):
            win.nav_buttons[tab_name].click()
            app.processEvents()
            assert win.nav_buttons[tab_name].isChecked()

        win.start_area_input.setText("20")
        win.area_mode_fixed.setChecked(True)
        win.auto_skip_check.setChecked(False)
        win.defeat_stop_radio.setChecked(True)
        win.dry_run_check.setChecked(True)

        # Tabbed Tune Up: Mining hides sub-tab column; Type Gear shows Physical/EN/Agile
        win.tuneup_tab_buttons["Mining"].click()
        app.processEvents()
        assert win.tuneup_subtab_col.isHidden()

        win.tuneup_tab_buttons["Type Gear"].click()
        app.processEvents()
        assert not win.tuneup_subtab_col.isHidden()
        win.tuneup_subtab_buttons["EN"].click()
        app.processEvents()
        win._tuneup_item_modes[("Type Gear", "EN", "EN Type Sensor")] = "Skip"

        win._on_panel_updated("Run #3 | Area 050 | Node 9/15 | Ore: 100 | State: LOBBY | Mode: RUNNING")
        assert win.tuneup_area_lbl.text() == "050"
        assert win.tuneup_node_lbl.text() == "9/15"
        assert win.tuneup_runs_lbl.text() == "3"

        win.save_current_config()
        reloaded = load_config(cfg_path)
        assert reloaded.start_area.mode == "fixed"
        assert reloaded.start_area.target_area == 20
        assert any(
            r.tab == "Type Gear" and r.sub_tab == "EN" and r.item == "EN Type Sensor" and r.target_mode == "skip"
            for r in reloaded.tune_up.priority_queue
        )
        assert reloaded.combat.auto_skip is False
        assert reloaded.combat.on_defeat == "stop"
        assert reloaded.window.dry_run is True
        assert reloaded.tune_up.priority_queue[-1].tab == "Type Gear"
        assert reloaded.tune_up.priority_queue[-1].sub_tab == "Agile"
        assert reloaded.tune_up.priority_queue[-1].item == "Agile Type Jet Engine"

        # Setting page: Reset restores defaults in UI, Load reloads saved file
        win.nav_buttons["Setting"].click()
        app.processEvents()
        win.setting_reset_btn.click()
        app.processEvents()
        assert win.dry_run_check.isChecked() is False
        assert win.auto_skip_check.isChecked() is True

        win.setting_load_btn.click()
        app.processEvents()
        assert win.dry_run_check.isChecked() is True
        assert win.auto_skip_check.isChecked() is False
        assert win.start_area_input.text() == "20"

        idx = win.execution_mode_combo.findData("direct_bridge")
        assert idx >= 0
        win.execution_mode_combo.setCurrentIndex(idx)
        app.processEvents()
        assert win.bridge_options_box.isEnabled() is True
        win.bridge_bypass_skip_check.setChecked(True)
        win.bridge_time_scale_spin.setValue(1.5)
        cfg_out = win.to_config()
        assert cfg_out.window.execution_mode == "direct_bridge"
        assert cfg_out.window.bypass_skip_lock is True
        assert cfg_out.window.battle_time_scale == 1.5
    finally:
        win.close()


def test_main_window_worker_streams_logs_and_handles_pause_stop(tmp_path: Path):
    app = _qt_app()
    cfg_path = tmp_path / "config.yaml"
    save_config(AppConfig(), cfg_path)

    seen_pause: list[bool] = []

    def fake_runner(cfg: AppConfig, logger: AssistLogger, hotkey_checker) -> int:
        logger.status("Worker started")
        logger.update_panel(1, "020", "1/8", "50", "LOBBY", False)
        deadline = time.monotonic() + 3.0
        pause_vk = 0x77
        stop_vk = 0x78
        while time.monotonic() < deadline:
            if hotkey_checker(pause_vk):
                seen_pause.append(True)
                logger.update_panel(1, "020", "1/8", "50", "LOBBY", True)
            if hotkey_checker(stop_vk):
                logger.status("Worker stopped by signal")
                return 0
            time.sleep(0.02)
        return 1

    win = MainWindow(
        config_path=cfg_path,
        log_dir=tmp_path / "logs",
        worker_factory=lambda cfg, log_dir, verbose: MazeWorker(
            cfg,
            log_dir,
            verbose=verbose,
            runner_fn=fake_runner,
        ),
    )
    try:
        win.start_runner()
        assert not win.start_btn.isEnabled()
        assert win.pause_btn.isEnabled()
        assert win.stop_btn.isEnabled()

        win.toggle_pause()
        time.sleep(0.08)
        win.stop_runner()

        deadline = time.monotonic() + 3.0
        while win._worker is not None and win._worker.isRunning() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.02)
        app.processEvents()

        assert seen_pause == [True]
        log_text = win.log_output.toPlainText()
        assert "Worker started" in log_text
        assert "Worker stopped by signal" in log_text
        assert win.start_btn.isEnabled()
        assert not win.pause_btn.isEnabled()
        assert not win.stop_btn.isEnabled()
        assert "Finished (exit=0)" in win.status_label.text()
    finally:
        win.close()


def test_main_tab_local_rdp_button_launches_elevated_script(tmp_path: Path, monkeypatch):
    app = _qt_app()
    cfg_path = tmp_path / "config.yaml"
    save_config(AppConfig(), cfg_path)

    launched: list[list[str]] = []
    monkeypatch.setattr(
        "muvluv_assist.ui.app.subprocess.Popen",
        lambda cmd: launched.append(list(cmd)),
    )

    win = MainWindow(config_path=cfg_path, log_dir=tmp_path / "logs")
    try:
        win.nav_buttons["Main"].click()
        app.processEvents()
        assert win.rdp_launch_btn.text() == "Setup && Launch Local RDP"
        assert win.rdp_host_input.text() == "127.0.0.1"
        win.rdp_host_input.setText("192.168.50.10")
        win.rdp_launch_btn.click()
        assert len(launched) == 1
        joined = " ".join(launched[0])
        assert "setup_local_rdp.ps1" in joined or "-EncodedCommand" in joined
        assert "Start-Process powershell -Verb RunAs -Wait" in joined
        assert "Requesting UAC elevation" in win.log_output.toPlainText()
    finally:
        win.close()


def test_ui_progression_mode_size_grip_and_no_wheel_combobox(tmp_path: Path):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent

    app = _qt_app()
    cfg_path = tmp_path / "config.yaml"
    save_config(AppConfig(), cfg_path)

    win = MainWindow(config_path=cfg_path, log_dir=tmp_path / "logs")
    try:
        assert win.size_grip is not None
        win.area_mode_progression.setChecked(True)
        win.start_area_input.clear()
        cfg = win.to_config()
        assert cfg.start_area.mode == "progression"
        assert cfg.start_area.target_area == 0

        # Wheel over closed _NoWheelComboBox must be ignored so scroll area receives it.
        combo = win.sim_tower_combo
        before_idx = combo.currentIndex()
        ev = QWheelEvent(
            QPointF(10, 10),
            QPointF(10, 10),
            QPoint(0, 0),
            QPoint(0, -120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        combo.wheelEvent(ev)
        assert not ev.isAccepted()
        assert combo.currentIndex() == before_idx
    finally:
        win.close()


def test_ui_simulation_tab_round_trip(tmp_path: Path):
    cfg_path = tmp_path / "config.yaml"
    save_config(AppConfig(), cfg_path)

    win = MainWindow(config_path=cfg_path, log_dir=tmp_path / "logs")
    try:
        win.nav_buttons["Simulation"].click()
        tower_idx = win.sim_tower_combo.findData("daily_then_all")
        win.sim_tower_combo.setCurrentIndex(tower_idx)
        win.sim_auto_run_check.setChecked(False)
        win.sim_auto_skip_check.setChecked(False)
        win.sim_stop_zero_attempts_check.setChecked(False)
        win.sim_max_defeat_spin.setValue(5)
        form_idx = win.sim_auto_form_combo.findData("balance")
        win.sim_auto_form_combo.setCurrentIndex(form_idx)
        win.sim_equip_memory_check.setChecked(False)

        cfg = win.to_config()
        assert cfg.simulation.tower == "daily_then_all"
        assert cfg.simulation.auto_run is False
        assert cfg.simulation.auto_skip is False
        assert cfg.simulation.stop_on_zero_attempts is False
        assert cfg.simulation.max_defeat_retries == 5
        assert cfg.simulation.auto_formation == "balance"
        assert cfg.simulation.equip_memory is False

        win.load_from_config(AppConfig())
        assert win.sim_tower_combo.currentData() == "all_attributes"
        assert win.sim_auto_run_check.isChecked() is True
        assert win.sim_auto_skip_check.isChecked() is True
        assert win.sim_max_defeat_spin.value() == 3
        assert win.sim_auto_form_combo.currentData() == "none"
        assert win.sim_equip_memory_check.isChecked() is True
    finally:
        win.close()


def test_ui_relic_search_picker_add_and_remove(tmp_path: Path):
    cfg_path = tmp_path / "config.yaml"
    save_config(AppConfig(), cfg_path)

    win = MainWindow(config_path=cfg_path, log_dir=tmp_path / "logs")
    try:
        assert hasattr(win, "relic_search_combo")
        assert hasattr(win, "relic_add_btn")
        assert hasattr(win.relic_editor, "remove_btn")
        assert win.relic_search_combo.count() > 0

        initial_count = win.relic_editor.list_widget.count()
        new_relic = "Test Custom Relic"
        win.relic_search_combo.setEditText(new_relic)
        win.relic_add_btn.click()

        assert win.relic_editor.list_widget.count() == initial_count + 1
        assert win.relic_editor.list_widget.item(initial_count).text() == new_relic
        assert win.relic_search_combo.currentText() == ""

        # Deduplicate: adding same relic again does not duplicate
        win.relic_search_combo.setEditText(new_relic)
        win.relic_add_btn.click()
        assert win.relic_editor.list_widget.count() == initial_count + 1

        # Remove via PriorityListEditor's × button
        win.relic_editor.list_widget.setCurrentRow(initial_count)
        win.relic_editor.remove_btn.click()
        assert win.relic_editor.list_widget.count() == initial_count
    finally:
        win.close()


def test_ui_relic_picker_parses_master_db_dicts(tmp_path: Path):
    from types import SimpleNamespace
    from PySide6.QtCore import Qt

    cfg_path = tmp_path / "config.yaml"
    save_config(AppConfig(), cfg_path)

    win = MainWindow(config_path=cfg_path, log_dir=tmp_path / "logs")
    try:
        win._solver_db = SimpleNamespace(
            tables={
                "MazeRelicMaster": [
                    {
                        "Names": {"2": "Vital Core"},
                        "Descriptions": {"2": "<color=#27D327>Heal 4%</color>", "3": "<color=#27D327>Heal 8%</color>"},
                    }
                ]
            }
        )
        win._populate_relic_picker()
        assert win.relic_search_combo.count() == 1
        assert win.relic_search_combo.itemText(0) == "Vital Core"
        assert win.relic_search_combo.itemData(0, Qt.ItemDataRole.ToolTipRole) == "Heal 8%"
    finally:
        win.close()


def test_exercises_tab_active_and_round_trip(tmp_path: Path):
    app = _qt_app()
    cfg_path = tmp_path / "config.yaml"
    save_config(AppConfig(), cfg_path)

    win = MainWindow(config_path=cfg_path, log_dir=tmp_path / "logs")
    try:
        assert win.nav_buttons["Exercises"].objectName() == "NavButton"
        win.nav_buttons["Exercises"].click()
        app.processEvents()
        assert win.start_btn.isEnabled() is True
        assert win.start_btn.text() == "Start Exercises"

        diff_idx = win.ex_difficulty_combo.findData("legend")
        assert diff_idx >= 0
        win.ex_difficulty_combo.setCurrentIndex(diff_idx)
        win.ex_auto_skip_check.setChecked(False)
        win.ex_stop_zero_attempts_check.setChecked(False)
        win.ex_max_defeat_spin.setValue(4)
        form_idx = win.ex_auto_form_combo.findData("attack")
        assert form_idx >= 0
        win.ex_auto_form_combo.setCurrentIndex(form_idx)
        win.ex_equip_memory_check.setChecked(False)

        cfg = win.to_config()
        assert cfg.exercises.difficulty == "legend"
        assert cfg.exercises.auto_skip is False
        assert cfg.exercises.stop_on_zero_attempts is False
        assert cfg.exercises.max_defeat_retries == 4
        assert cfg.exercises.auto_formation == "attack"
        assert cfg.exercises.equip_memory is False

        win.load_from_config(AppConfig())
        assert win.ex_difficulty_combo.currentData() == "highest"
        assert win.ex_auto_skip_check.isChecked() is True
        assert win.ex_stop_zero_attempts_check.isChecked() is True
        assert win.ex_max_defeat_spin.value() == 1
        assert win.ex_auto_form_combo.currentData() == "none"
        assert win.ex_equip_memory_check.isChecked() is True
    finally:
        win.close()


def test_main_tab_daily_extracurricular_round_trip_and_status(tmp_path: Path, monkeypatch):
    app = _qt_app()
    cfg_path = tmp_path / "config.yaml"
    save_config(AppConfig(), cfg_path)

    win = MainWindow(config_path=cfg_path, log_dir=tmp_path / "logs")
    try:
        win.nav_buttons["Main"].click()
        app.processEvents()
        assert win.start_btn.isEnabled() is True
        assert win.start_btn.text() == "Start Daily Routine"

        win.extra_collect_all_check.setChecked(False)
        win.extra_do_all_check.setChecked(False)
        win.extra_idle_collect_check.setChecked(False)

        win.daily_run_extracurricular.setChecked(False)
        win.daily_run_idle.setChecked(False)
        win.daily_run_sim.setChecked(False)
        win.daily_run_exercises.setChecked(False)
        win.daily_run_maze.setChecked(True)

        cfg = win.to_config()
        assert cfg.extracurricular.collect_all is False
        assert cfg.extracurricular.do_all is False
        assert cfg.extracurricular.idle_mining_collect is False
        assert cfg.daily.run_extracurricular is False
        assert cfg.daily.run_idle_mining is False
        assert cfg.daily.run_simulation is False
        assert cfg.daily.run_exercises is False
        assert cfg.daily.run_maze_dive is True

        win.load_from_config(AppConfig())
        assert win.extra_collect_all_check.isChecked() is True
        assert win.extra_do_all_check.isChecked() is True
        assert win.extra_idle_collect_check.isChecked() is True
        assert win.daily_run_extracurricular.isChecked() is True
        assert win.daily_run_idle.isChecked() is True
        assert win.daily_run_sim.isChecked() is True
        assert win.daily_run_exercises.isChecked() is True
        assert win.daily_run_maze.isChecked() is False

        # Non-blocking GET /state refresh summarizes extracurricular, mining, simulation, exercises
        class FakeBridge:
            def __init__(self, *args, **kwargs):
                pass

            def get_state(self):
                return {
                    "ok": True,
                    "extracurricular": {"done_count": 2, "doing_count": 1, "unset_count": 0},
                    "mining": {"current_level": 14, "point": 820},
                    "simulation": {
                        "towers": {
                            "aggressive": {"attempts_left": 2, "is_open_today": True},
                            "all_attributes": {"attempts_left": None, "is_open_today": True},
                        }
                    },
                    "exercises": {"attempts_left": 1, "daily_try_limit": 2, "best_damage": 99000},
                }

        monkeypatch.setattr("muvluv_assist.ui.app.DirectBridgeInputController", FakeBridge)
        win.refresh_main_status_btn.click()
        deadline = time.monotonic() + 2.0
        while not win.refresh_main_status_btn.isEnabled() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        app.processEvents()
        txt = win.main_status_lbl.text()
        assert "None" not in txt
        assert "Extracurricular\n  Done 2 · Doing 1 · Open 0" in txt
        assert "Idle Mining\n  Lv.14 · Points 820" in txt
        assert "Simulation\n  Aggressive 2 · All -" in txt
        assert "Exercises\n  Attempts 1/2 · Best 99,000" in txt

        # Safe fallback when bridge get_state raises or returns None
        class FailingBridge:
            def __init__(self, *args, **kwargs):
                pass

            def get_state(self):
                raise OSError("bridge offline")

        monkeypatch.setattr("muvluv_assist.ui.app.DirectBridgeInputController", FailingBridge)
        win.refresh_main_status_btn.click()
        deadline = time.monotonic() + 2.0
        while not win.refresh_main_status_btn.isEnabled() and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        app.processEvents()
        assert "unavailable" in win.main_status_lbl.text().lower()
    finally:
        win.close()


def test_start_runner_selects_expected_worker_mode(tmp_path: Path, monkeypatch):
    app = _qt_app()
    cfg_path = tmp_path / "config.yaml"
    save_config(AppConfig(), cfg_path)

    created_modes: list[str] = []

    class StubWorker:
        class _Sig:
            def connect(self, _fn):
                pass

        def __init__(self, cfg, log_dir, verbose=False, runner_fn=None, parent=None, mode="maze"):
            created_modes.append(mode)
            self.mode = mode
            self.log_line = self._Sig()
            self.panel_updated = self._Sig()
            self.run_finished = self._Sig()
            self.run_failed = self._Sig()

        def isRunning(self):
            return False

        def start(self):
            pass

        def request_stop(self):
            pass

        def wait(self, _ms=0):
            return True

    monkeypatch.setattr("muvluv_assist.ui.app.MazeWorker", StubWorker)

    win = MainWindow(config_path=cfg_path, log_dir=tmp_path / "logs")
    try:
        for tab_name, expected_mode in (
            ("Main", "daily"),
            ("Exercises", "exercises"),
            ("Simulation", "simulation"),
            ("Maze Dive", "maze"),
        ):
            win.nav_buttons[tab_name].click()
            app.processEvents()
            win.start_runner()
            assert created_modes[-1] == expected_mode
    finally:
        win.close()


def test_maze_worker_mode_dispatch_and_version(tmp_path: Path, monkeypatch):
    from muvluv_assist import __version__

    assert __version__ == "2.19.0"
    dispatched: list[tuple[str, Any]] = []

    class DummyWindowCtrl:
        def __init__(self, *args, **kwargs):
            pass

        def wake_and_send_back(self):
            pass

    class DummyDaily:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, *, max_steps_per_phase=None):
            dispatched.append(("daily", max_steps_per_phase))
            return {}

        def request_stop(self):
            pass

    class DummyExtra:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, *, max_steps=None):
            dispatched.append(("extracurricular", max_steps))
            return {}

    class DummyEx:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, *, max_steps=None):
            dispatched.append(("exercises", max_steps))
            return 0

    class DummySim:
        def __init__(self, *args, **kwargs):
            pass

        def run(self, *, max_steps=None):
            dispatched.append(("simulation", max_steps))
            return 0

    class DummyMaze:
        def __init__(self, *args, **kwargs):
            pass

        def run_loop(self, max_steps=None):
            dispatched.append(("maze", max_steps))
            return 0

    monkeypatch.setattr("muvluv_assist.ui.app.GameWindowController", DummyWindowCtrl)
    monkeypatch.setattr("muvluv_assist.ui.app.OcrEngine", lambda: object())
    monkeypatch.setattr("muvluv_assist.ui.app.DailyRoutineRunner", DummyDaily)
    monkeypatch.setattr("muvluv_assist.ui.app.ExtracurricularRunner", DummyExtra)
    monkeypatch.setattr("muvluv_assist.ui.app.ExercisesRunner", DummyEx)
    monkeypatch.setattr("muvluv_assist.ui.app.SimulationRunner", DummySim)
    monkeypatch.setattr("muvluv_assist.ui.app.MazeRunner", DummyMaze)

    cfg = AppConfig()
    cfg.window.dry_run = True
    for mode in ("daily", "extracurricular", "exercises", "simulation", "maze"):
        w = MazeWorker(cfg, tmp_path / f"logs_{mode}", mode=mode)
        w.run()

    assert dispatched == [
        ("daily", 1),
        ("extracurricular", 1),
        ("exercises", 1),
        ("simulation", 1),
        ("maze", 1),
    ]


def test_format_main_status_handles_none_and_memory_db_not_ready():
    assert (
        MainWindow._format_main_status(None)
        == "MemoryDB /state unavailable (ensure game + bridge plugin are running)."
    )

    txt = MainWindow._format_main_status(
        {
            "ok": True,
            "memory_db_ready": False,
            "extracurricular": {"done_count": None, "doing_count": None, "unset_count": None},
            "mining": {"current_level": None, "point": None},
            "simulation": {"attempts_left": {"aggressive": None}},
            "exercises": {"attempts_left": None, "daily_try_limit": None, "best_damage": None},
        }
    )
    assert "MemoryDB not ready (waiting for game initialization)." in txt
    assert "None" not in txt
    assert "Extracurricular\n  Done - · Doing - · Open -" in txt
    assert "Idle Mining\n  Lv.- · Points -" in txt
    assert "Simulation\n  Aggressive -" in txt
    assert "Exercises\n  Attempts -/- · Best -" in txt

    # Multi-line chunking (>3 towers) and fallbacks
    chunked_txt = MainWindow._format_main_status(
        {
            "extracurricular": None,
            "mining": None,
            "simulation": {
                "towers": {
                    "all_attributes": {"attempts_left": None},
                    "aggressive": {"attempts_left": 0},
                    "smart": {"attempts_left": 10},
                    "shy": {"attempts_left": 10},
                    "cute_custom": {"attempts_left": 5},
                }
            },
            "exercises": {"attempts_left": 2, "daily_try_limit": 5, "best_damage": 291210},
        }
    )
    assert "Extracurricular\n  Unavailable" in chunked_txt
    assert "Idle Mining\n  Unavailable" in chunked_txt
    assert (
        "Simulation\n"
        "  All - · Aggressive 0 · Smart 10\n"
        "  Shy 10 · Cute Custom 5"
    ) in chunked_txt
    assert "Exercises\n  Attempts 2/5 · Best 291,210" in chunked_txt

    ready_txt = MainWindow._format_main_status({"simulation": {"towers": {}}})
    assert "Simulation\n  Ready" in ready_txt
    connected_txt = MainWindow._format_main_status({"simulation": {}})
    assert "Simulation\n  Connected" in connected_txt
    unavail_txt = MainWindow._format_main_status({"simulation": "bad"})
    assert "Simulation\n  Unavailable" in unavail_txt


def test_bridge_time_scale_spin_accepts_up_to_10x_and_clamps_out_of_range(tmp_path: Path):
    app = _qt_app()
    cfg = AppConfig()
    cfg.window.battle_time_scale = 15.0
    cfg_path = tmp_path / "config.yaml"
    save_config(cfg, cfg_path)

    win = MainWindow(config_path=cfg_path, log_dir=tmp_path / "logs")
    try:
        assert win.bridge_time_scale_spin.minimum() == 1.0
        assert win.bridge_time_scale_spin.maximum() == 10.0
        assert "1.0x–10.0x" in win.bridge_time_scale_spin.toolTip()
        assert "5x–10x is experimental" in win.bridge_time_scale_spin.toolTip()
        # Out-of-range initial config value (15.0) is clamped to 10.0
        assert win.bridge_time_scale_spin.value() == 10.0

        win.bridge_time_scale_spin.setValue(4.0)
        assert win.to_config().window.battle_time_scale == 4.0

        win.bridge_time_scale_spin.setValue(10.0)
        assert win.to_config().window.battle_time_scale == 10.0

        low_cfg = AppConfig()
        low_cfg.window.battle_time_scale = 0.5
        win.load_from_config(low_cfg)
        assert win.bridge_time_scale_spin.value() == 1.0

        high_cfg = AppConfig()
        high_cfg.window.battle_time_scale = 12.5
        win.load_from_config(high_cfg)
        assert win.bridge_time_scale_spin.value() == 10.0
    finally:
        win.close()
        app.processEvents()


def test_legacy_bepinex_install_retired_and_cleanup_remains_enabled(tmp_path: Path):
    app = _qt_app()
    cfg = AppConfig()
    cfg.window.execution_mode = "semi_background"
    cfg_path = tmp_path / "config.yaml"
    save_config(cfg, cfg_path)

    win = MainWindow(config_path=cfg_path, log_dir=tmp_path / "logs")
    try:
        assert not hasattr(win, "bridge_install_plugin_btn")
        assert not hasattr(win, "_install_bridge_plugin_clicked")
        assert hasattr(win, "bridge_attach_native_btn")
        assert hasattr(win, "bridge_detach_native_btn")
        assert win.bridge_attach_native_btn.isEnabled() is True
        assert win.bridge_detach_native_btn.isEnabled() is True
        assert win.bridge_uninstall_plugin_btn.isEnabled() is True
        assert win.bridge_uninstall_plugin_btn.text() == "Clean Legacy BepInEx..."
        assert win.bridge_bypass_skip_check.isEnabled() is False
    finally:
        win.close()
        app.processEvents()


def test_resolve_ui_dir_supports_pyinstaller_frozen_bundle(tmp_path: Path, monkeypatch):
    import sys
    from muvluv_assist.ui import app as ui_app

    # Unfrozen: all 3 QSS SVGs exist in _UI_DIR
    assert (ui_app._UI_DIR / "check.svg").is_file()
    assert (ui_app._UI_DIR / "chevron_down.svg").is_file()
    assert (ui_app._UI_DIR / "chevron_up.svg").is_file()

    # Frozen: resolves sys._MEIPASS / "muvluv_assist" / "ui"
    fake_ui = tmp_path / "muvluv_assist" / "ui"
    fake_ui.mkdir(parents=True)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert ui_app._resolve_ui_dir() == fake_ui


def test_theme_qss_and_helpers_match_crisp_tactical_glass_spec(tmp_path: Path):
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QFont, QImage
    from PySide6.QtWidgets import QFrame, QLabel, QPushButton
    from muvluv_assist.ui import theme

    app = _qt_app()

    # Constants
    assert theme.DEFAULT_WINDOW_SIZE == (960, 600)
    assert theme.MIN_WINDOW_SIZE == (840, 500)
    assert theme.NAV_WIDTH == 128
    assert theme.LOG_WIDTH == 244
    assert theme.HEADER_HEIGHT == 30
    assert theme.GLASS_ALPHA == 199
    assert theme.MASCOT_HEIGHT == 225
    assert theme.MASCOT_OPACITY == 0.58
    assert theme.FONT_MONO == '"Cascadia Mono", "Consolas", monospace'

    # QSS structure & selectors
    qss = theme.build_app_qss("a/check.svg", "a/down.svg", "a/up.svg")
    assert "rgba(220, 238, 253, 199)" in qss
    assert theme.FONT_MONO in qss
    assert "outline: none;" in qss
    assert "QListWidget::item:selected" in qss
    assert "QListWidget::item:selected:!active" in qss
    for selector in (
        "#GlassContainer",
        "#SectionCard",
        "#SectionTitle",
        "#TuneUpTabBtn",
        "#TuneUpSubTabBtn",
        "#CompactToolBtn",
        "#PanelStatus",
        "#LogText",
        "#WindowCtrlBtn",
    ):
        assert selector in qss
    assert 'QPushButton#WindowCtrlBtn[closeBtn="true"]:hover' in qss
    assert "rgba(239, 68, 68, 46)" in qss
    assert qss.index("QWidget, QLabel, QCheckBox") < qss.index("#GlassContainer")

    # Font & focus helpers
    theme.apply_app_font(None)
    theme.apply_app_font(app)
    assert "Cascadia Mono" in app.font().family() or app.font().styleHint() == QFont.StyleHint.Monospace

    btn = QPushButton("Test")
    theme.apply_no_focus(btn)
    assert btn.focusPolicy() == Qt.FocusPolicy.NoFocus

    # Hairline & section card helpers
    hline = theme.make_hairline()
    assert isinstance(hline, QFrame)
    assert hline.objectName() == "HairlineH"
    assert hline.maximumHeight() == 1

    vline = theme.make_hairline(orientation="vertical")
    assert isinstance(vline, QFrame)
    assert vline.objectName() == "HairlineV"
    assert vline.maximumWidth() == 1

    card, body = theme.make_section_card("Area")
    assert card.objectName() == "SectionCard"
    assert body.count() == 2
    title_widget = body.itemAt(0).widget()
    assert isinstance(title_widget, QLabel)
    assert title_widget.objectName() == "SectionTitle"
    assert title_widget.text() == "AREA"
    divider_widget = body.itemAt(1).widget()
    assert isinstance(divider_widget, QFrame)
    assert divider_widget.maximumHeight() == 1

    # Mascot ARGB scaling/opacity & error handling
    img_path = tmp_path / "mascot.png"
    img = QImage(20, 40, QImage.Format.Format_ARGB32)
    img.fill(Qt.GlobalColor.cyan)
    assert img.save(str(img_path))
    pix = theme.make_mascot_pixmap(img_path, target_height=225, opacity=0.58)
    assert pix is not None
    assert not pix.isNull()
    assert pix.hasAlphaChannel()
    assert pix.height() == 225

    assert theme.make_mascot_pixmap(tmp_path / "missing.png") is None
    corrupt_path = tmp_path / "corrupt.png"
    corrupt_path.write_bytes(b"not-a-png")
    assert theme.make_mascot_pixmap(corrupt_path) is None


def test_shell_geometry_header_focus_mascot_and_priority_editor_polish(tmp_path: Path):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QFrame, QLabel, QPushButton
    from muvluv_assist.ui.app import MainWindow, PriorityListEditor

    app = _qt_app()
    cfg_path = tmp_path / "config.yaml"
    save_config(AppConfig(), cfg_path)

    win = MainWindow(config_path=cfg_path, log_dir=tmp_path / "logs")
    try:
        win.show()
        app.processEvents()

        assert (win.width(), win.height()) == (960, 600)
        assert (win.minimumWidth(), win.minimumHeight()) == (840, 500)

        header_bar = win.findChild(QFrame, "HeaderBar")
        assert header_bar is not None and header_bar.height() == 30
        header_title = win.findChild(QLabel, "HeaderTitle")
        assert header_title is not None
        assert header_title.text().startswith("Muv-LuvAssist")
        assert "▼" not in header_title.text()

        nav_panel = win.findChild(QFrame, "NavPanel")
        assert nav_panel is not None and nav_panel.width() == 128

        assert win.log_panel.width() == 244
        assert (win.size_grip.width(), win.size_grip.height()) == (14, 14)

        # Long telemetry & error lines wrap cleanly without widening LogPanel beyond 244px
        win._on_panel_updated("Run #3 | Area 050 | Node 9/15 | Ore: 100 | State: LOBBY | Mode: RUNNING")
        app.processEvents()
        assert win.log_panel.width() == 244
        assert win.status_label.wordWrap() is True

        win._on_worker_failed("Very long connection failure message from Direct Bridge at http://127.0.0.1:9999/state")
        app.processEvents()
        assert win.log_panel.width() == 244
        assert win.status_label.text().startswith("ERROR | ")

        # Translucent log viewport and mascot sizing/alpha
        assert win.log_output.viewport().autoFillBackground() is False
        if (Path(__file__).resolve().parents[1] / "mascot.png").is_file():
            assert win.mascot_label is not None
            pix = win.mascot_label.pixmap()
            assert not pix.isNull()
            assert pix.height() == 225
            assert pix.hasAlphaChannel()

        # Clickable shell & editor controls use NoFocus (no dotted focus rectangle)
        for ctrl in (
            win.nav_buttons["Maze Dive"],
            win.nav_buttons["Setting"],
            win.start_btn,
            win.pause_btn,
            win.stop_btn,
            win.dry_run_check,
            win.relic_editor.up_btn,
            win.relic_editor.down_btn,
            win.relic_editor.remove_btn,
            *win.findChildren(QPushButton, "WindowCtrlBtn"),
        ):
            assert ctrl.focusPolicy() == Qt.FocusPolicy.NoFocus

        # PriorityListEditor styling, height policy, default row-0 highlight & boundary safety
        assert win.relic_editor.up_btn.objectName() == "CompactToolBtn"
        assert (win.relic_editor.up_btn.width(), win.relic_editor.up_btn.height()) == (24, 24)
        assert win.relic_editor.list_widget.minimumHeight() == 96
        assert win.relic_editor.list_widget.maximumHeight() > 1000
        assert win.relic_editor.list_widget.currentRow() == 0
        assert win.route_editor.list_widget.currentRow() == 0

        ed = PriorityListEditor([], removable=True)
        assert ed.list_widget.currentRow() == -1
        ed.set_items([("Solo", True), ("Second", False)])
        assert ed.list_widget.currentRow() == 0
        ed._remove_selected()
        assert ed.list_widget.count() == 1
        assert ed.list_widget.currentRow() == 0
        ed._remove_selected()
        assert ed.list_widget.count() == 0
        assert ed.list_widget.currentRow() == -1

        ed.set_items([("A", True), ("B", False), ("C", True)])
        ed.list_widget.setCurrentRow(1)
        ed._remove_selected()
        assert ed.list_widget.count() == 2
        assert ed.list_widget.currentRow() == 1
        ed._remove_selected()
        assert ed.list_widget.count() == 1
        assert ed.list_widget.currentRow() == 0
    finally:
        win.close()


def test_maze_dive_uniform_route_card_and_no_mining_overflow_at_960x600(tmp_path: Path):
    from PySide6.QtCore import QPoint, Qt
    from PySide6.QtWidgets import QComboBox, QGroupBox, QLabel, QPushButton, QScrollArea, QSizePolicy
    from muvluv_assist.maze.tuneup_tracker import TuneUpTracker

    app = _qt_app()
    tracker_path = tmp_path / "tuneup_state.json"
    tracker = TuneUpTracker.load(tracker_path)
    tracker.record_item(
        "Mining",
        "",
        "Mining Rate (Technical Report)",
        current_lv=12,
        max_lv=20,
    )

    cfg = AppConfig()
    cfg.tune_up.use_tracker = True
    cfg.tune_up.tracker_path = str(tracker_path)
    cfg_path = tmp_path / "config.yaml"
    save_config(cfg, cfg_path)

    win = MainWindow(config_path=cfg_path, log_dir=tmp_path / "logs")
    try:
        win.show()
        win.nav_buttons["Maze Dive"].click()
        app.processEvents()

        scroll = win.stack.currentWidget()
        assert isinstance(scroll, QScrollArea)
        content = scroll.widget()
        assert content is not None
        assert content.findChildren(QGroupBox) == []

        area_box = win.start_area_input.parentWidget()
        combat_box = win.auto_skip_check.parentWidget()
        relic_box = win.relic_editor.parentWidget()
        route_box = win.route_editor.parentWidget()
        assert area_box is not None and combat_box is not None
        assert relic_box is not None and route_box is not None
        baseline_area_y = area_box.y()
        baseline_combat_y = combat_box.y()
        baseline_relic_y = relic_box.y()
        baseline_route_y = route_box.y()
        assert relic_box.height() == 234
        assert route_box.height() == 234

        # Uniform Relic & Route sizing: Route expands without max-height cap
        assert win.route_editor.list_widget.maximumHeight() > 1000
        assert win.route_editor.height() >= 96
        assert win.route_editor.height() >= win.relic_editor.height()
        assert win.relic_add_btn.objectName() == "CompactToolBtn"
        assert (win.relic_add_btn.width(), win.relic_add_btn.height()) == (24, 24)

        # Clickable controls on Maze Dive have NoFocus
        for ctrl in (
            win.area_mode_current,
            win.area_mode_fixed,
            win.area_mode_progression,
            win.auto_skip_check,
            win.defeat_retry_radio,
            win.defeat_stop_radio,
            win.relic_add_btn,
            win.relic_auto_fill_btn,
            win.route_smart_risk_check,
            win.tuneup_tracker_check,
            win.tuneup_reset_tracker_btn,
            *win.tuneup_tab_buttons.values(),
            *win.tuneup_subtab_buttons.values(),
        ):
            assert ctrl.focusPolicy() == Qt.FocusPolicy.NoFocus

        # Tune Up status strip and tabs sit visibly inside initial 960x600 viewport
        area_y = win.tuneup_area_lbl.mapTo(scroll.viewport(), QPoint(0, 0)).y()
        assert 0 <= area_y < scroll.viewport().height()
        daily_tab_btn = win.tuneup_tab_buttons["Daily"]
        tab_y = daily_tab_btn.mapTo(scroll.viewport(), QPoint(0, 0)).y()
        assert 0 <= tab_y
        assert tab_y + daily_tab_btn.height() <= scroll.viewport().height()

        assert win.tuneup_subtab_buttons["Skill Report I"].objectName() == "TuneUpSubTabBtn"

        # Switching to Mining with [Lv12/20] badge hides subtabs and prevents horizontal overflow
        win.tuneup_tab_buttons["Mining"].click()
        immediate_labels = [lbl.text() for lbl in win.tuneup_items_panel.findChildren(QLabel)]
        assert "Aggressive Skill Report I" not in immediate_labels
        assert len(immediate_labels) == 3
        assert all(text.startswith("Mining Rate") for text in immediate_labels)
        assert win.tuneup_subtab_col.findChildren(QPushButton) == []

        app.processEvents()
        assert win.tuneup_subtab_col.isHidden()

        item_labels = win.tuneup_items_panel.findChildren(QLabel)
        assert "Aggressive Skill Report I" not in [lbl.text() for lbl in item_labels]
        assert len(item_labels) == 3
        assert all(lbl.text().startswith("Mining Rate") for lbl in item_labels)
        assert any(
            "Mining Rate (Technical Report) [Lv12/20]" in lbl.text()
            for lbl in item_labels
        )
        for lbl in item_labels:
            assert lbl.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Ignored
        for combo in win.tuneup_items_panel.findChildren(QComboBox):
            assert combo.width() == 92

        for tab_name in ("Daily", "Mining", "Artifacts", "Type Gear"):
            win.tuneup_tab_buttons[tab_name].click()
            app.processEvents()
            assert relic_box.height() == 234
            assert route_box.height() == 234
            assert relic_box.y() == baseline_relic_y
            assert route_box.y() == baseline_route_y
            assert area_box.y() == baseline_area_y
            assert combat_box.y() == baseline_combat_y
            assert content.sizeHint().width() <= scroll.viewport().width()
    finally:
        win.close()


def test_all_tabs_fit_without_horizontal_overflow_at_960x600(tmp_path: Path, monkeypatch):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QGroupBox, QScrollArea
    from muvluv_assist.data.master_db import MasterDB

    app = _qt_app()
    fake_db = MasterDB(
        tables={
            "CharacterBaseMaster": [
                {"Id": 1, "Name": "Meiya Mitsurugi (Long Variant Suit Name)"},
            ],
            "CharacterMaster": [
                {
                    "Id": 101,
                    "CharacterBaseMasterId": 1,
                    "Name": "Takemikazuchi Type-00R",
                    "Attribute": 1,
                },
            ],
        },
        enums={},
    )
    monkeypatch.setattr("muvluv_assist.data.master_db.load_master_db", lambda **_kwargs: fake_db)

    cfg_path = tmp_path / "config.yaml"
    save_config(AppConfig(), cfg_path)

    win = MainWindow(config_path=cfg_path, log_dir=tmp_path / "logs")
    try:
        win.show()
        app.processEvents()

        assert win.findChildren(QGroupBox) == []

        for tab_name in ("Main", "Main Quest", "Maze Dive", "Simulation", "Exercises", "Team Solver", "Setting"):
            win.nav_buttons[tab_name].click()
            app.processEvents()
            page = win.stack.currentWidget()
            assert isinstance(page, QScrollArea), f"{tab_name} should be a QScrollArea"
            content = page.widget()
            assert content is not None
            assert content.sizeHint().width() <= page.viewport().width(), (
                f"{tab_name} overflowed: content={content.sizeHint().width()} > viewport={page.viewport().width()}"
            )
            if tab_name == "Team Solver":
                inner_scroll = page.findChild(QScrollArea)
                assert inner_scroll is not None
                assert inner_scroll.widget() is not None
                assert inner_scroll.widget().sizeHint().width() <= inner_scroll.viewport().width(), (
                    f"Team Solver roster overflowed: content={inner_scroll.widget().sizeHint().width()} "
                    f"> viewport={inner_scroll.viewport().width()}"
                )

        # Clickable controls across migrated pages have NoFocus
        for ctrl in (
            win.extra_collect_all_check,
            win.extra_do_all_check,
            win.extra_idle_collect_check,
            win.daily_run_extracurricular,
            win.daily_run_idle,
            win.daily_run_sim,
            win.daily_run_exercises,
            win.daily_run_main_quest,
            win.daily_run_maze,
            win.refresh_main_status_btn,
            win.rdp_launch_btn,
            win.ex_auto_skip_check,
            win.ex_stop_zero_attempts_check,
            win.ex_equip_memory_check,
            win.sim_auto_run_check,
            win.sim_auto_skip_check,
            win.sim_stop_zero_attempts_check,
            win.sim_equip_memory_check,
            win.setting_save_btn,
            win.setting_load_btn,
            win.setting_reset_btn,
            win.bridge_bypass_skip_check,
            win.bridge_manual_speed_btn,
            win.bridge_toggle_noa_btn,
            win.bridge_attach_native_btn,
            win.bridge_detach_native_btn,
            win.bridge_uninstall_plugin_btn,
            win.solver_bulk_lv_btn,
            win.solver_save_roster_btn,
            win.solver_sync_roster_btn,
            win.solver_inspect_btn,
            win.solver_owned_only_check,
            win.solver_solve_btn,
        ):
            assert ctrl.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert len(win._solver_rows) == 1
        assert win._solver_rows[0][4].focusPolicy() == Qt.FocusPolicy.NoFocus
    finally:
        win.close()


def test_dropdown_and_completer_light_palette_and_qss(tmp_path: Path):
    from PySide6.QtGui import QColor, QPalette
    from muvluv_assist.ui import app as ui_app
    from muvluv_assist.ui import theme

    def _luma(color: QColor) -> float:
        return 0.299 * color.red() + 0.587 * color.green() + 0.114 * color.blue()

    app = _qt_app()

    qss = theme.build_app_qss("", "", "")
    for selector in (
        "QComboBox QAbstractItemView",
        "QListView",
        "QComboBox QAbstractItemView::item",
        "QComboBox QAbstractItemView::item:hover",
        "QComboBox QAbstractItemView::item:selected",
        "QComboBoxPrivateContainer",
    ):
        assert selector in qss

    # Extract the QComboBox QAbstractItemView / QListView rule block
    combo_view_block_start = qss.index("QComboBox QAbstractItemView")
    combo_view_block_end = qss.index("}", combo_view_block_start)
    combo_view_block = qss[combo_view_block_start:combo_view_block_end]
    assert "background-color: #eef8fd;" in combo_view_block
    assert "color: #122638;" in combo_view_block
    assert "QListView" in combo_view_block

    container_start = qss.index("QComboBoxPrivateContainer")
    container_end = qss.index("}", container_start)
    container_block = qss[container_start:container_end]
    assert "background-color: #eef8fd;" in container_block
    assert "color: #122638;" in container_block

    palette = theme.build_light_palette()
    assert isinstance(palette, QPalette)
    assert _luma(palette.color(QPalette.ColorRole.Base)) > 200
    assert _luma(palette.color(QPalette.ColorRole.Window)) > 200
    assert _luma(palette.color(QPalette.ColorRole.Text)) < 80
    assert _luma(palette.color(QPalette.ColorRole.WindowText)) < 80

    class _FakeApp:
        def __init__(self) -> None:
            self.style_name = ""
            self.applied_palette: QPalette | None = None
            self.applied_font = None
            self.applied_qss = ""
            self.props: dict[str, object] = {}

        def style(self):
            return None

        def setStyle(self, name: str) -> None:
            self.style_name = name

        def setProperty(self, name: str, value: object) -> None:
            self.props[name] = value

        def property(self, name: str):
            return self.props.get(name)

        def palette(self) -> QPalette:
            if self.applied_palette is not None:
                return self.applied_palette
            dark = QPalette()
            dark.setColor(QPalette.ColorRole.Base, QColor("#111111"))
            dark.setColor(QPalette.ColorRole.Window, QColor("#111111"))
            dark.setColor(QPalette.ColorRole.Text, QColor("#ffffff"))
            return dark

        def setPalette(self, pal: QPalette) -> None:
            self.applied_palette = pal

        def font(self):
            return self.applied_font

        def setFont(self, f) -> None:
            self.applied_font = f

        def styleSheet(self) -> str:
            return self.applied_qss

        def setStyleSheet(self, s: str) -> None:
            self.applied_qss = s

    theme.apply_app_theme(None)
    fake_app = _FakeApp()
    theme.apply_app_theme(fake_app, qss)  # type: ignore[arg-type]
    assert fake_app.style_name.lower() == "fusion"
    assert fake_app.applied_palette is not None
    assert fake_app.applied_qss == qss

    full_qss = theme.build_app_qss(
        ui_app._CHECK_SVG,
        ui_app._CHEVRON_SVG,
        ui_app._CHEVRON_UP_SVG,
        glass_alpha=theme.GLASS_ALPHA,
    )
    theme.apply_app_theme(app, full_qss)
    assert (
        app.style().name().lower() == "fusion"
        or app.property("_ml_fusion_applied") is True
    )
    assert _luma(app.palette().color(QPalette.ColorRole.Base)) > 200
    assert _luma(app.palette().color(QPalette.ColorRole.Text)) < 80
    assert "QComboBox QAbstractItemView" in app.styleSheet()

    cfg_path = tmp_path / "config.yaml"
    save_config(AppConfig(), cfg_path)
    win = MainWindow(config_path=cfg_path, log_dir=tmp_path / "logs")
    try:
        win.show()
        app.processEvents()

        sim_view_pal = win.sim_tower_combo.view().palette()
        assert _luma(sim_view_pal.color(QPalette.ColorRole.Base)) > 200
        assert _luma(sim_view_pal.color(QPalette.ColorRole.Window)) > 200
        assert _luma(sim_view_pal.color(QPalette.ColorRole.Text)) < 80
        assert _luma(sim_view_pal.color(QPalette.ColorRole.WindowText)) < 80

        completer = win.relic_search_combo.completer()
        assert completer is not None
        popup_pal = completer.popup().palette()
        assert _luma(popup_pal.color(QPalette.ColorRole.Base)) > 200
        assert _luma(popup_pal.color(QPalette.ColorRole.Window)) > 200
        assert _luma(popup_pal.color(QPalette.ColorRole.Text)) < 80
        assert _luma(popup_pal.color(QPalette.ColorRole.WindowText)) < 80
    finally:
        win.close()


def test_ui_main_quest_tab_help_badges_installer_and_status(tmp_path: Path, monkeypatch):
    from PySide6.QtCore import QEvent, QPointF
    from PySide6.QtGui import QEnterEvent
    from PySide6.QtWidgets import QToolTip
    from muvluv_assist.config import DailyRoutineConfig, MainQuestConfig
    from muvluv_assist.ui import theme

    app = _qt_app()
    cfg_path = tmp_path / "config.yaml"
    save_config(AppConfig(), cfg_path)

    win = MainWindow(config_path=cfg_path, log_dir=tmp_path / "logs")
    try:
        assert win.nav_buttons["Main Quest"].objectName() == "NavButton"
        win.nav_buttons["Main Quest"].click()
        app.processEvents()
        assert win.start_btn.text() == "Start Main Quest"
        assert "Main Quest" in win.start_help_badge.toolTip()

        win.nav_buttons["Main"].click()
        app.processEvents()
        assert win.start_btn.text() == "Start Daily Routine"
        assert "Daily" in win.start_help_badge.toolTip()

        # Round-trip Main Quest & daily.run_main_quest fields
        win.nav_buttons["Main Quest"].click()
        app.processEvents()
        mode_idx = win.mq_mode_combo.findData("normal_then_hard")
        assert mode_idx >= 0
        win.mq_mode_combo.setCurrentIndex(mode_idx)
        win.mq_auto_skip_combat_check.setChecked(False)
        win.mq_auto_skip_scenario_check.setChecked(False)
        win.mq_max_defeat_spin.setValue(4)
        form_idx = win.mq_auto_form_combo.findData("attack")
        win.mq_auto_form_combo.setCurrentIndex(form_idx)
        win.mq_equip_memory_check.setChecked(False)
        win.daily_run_main_quest.setChecked(True)

        out_cfg = win.to_config()
        assert out_cfg.main_quest.mode == "normal_then_hard"
        assert out_cfg.main_quest.auto_skip_combat is False
        assert out_cfg.main_quest.auto_skip_scenario is False
        assert out_cfg.main_quest.max_defeat_retries == 4
        assert out_cfg.main_quest.auto_formation == "attack"
        assert out_cfg.main_quest.equip_memory is False
        assert out_cfg.daily.run_main_quest is True

        win.load_from_config(
            AppConfig(
                main_quest=MainQuestConfig(mode="hard_then_normal", max_defeat_retries=2),
                daily=DailyRoutineConfig(run_main_quest=False),
            )
        )
        assert win.mq_mode_combo.currentData() == "hard_then_normal"
        assert win.mq_max_defeat_spin.value() == 2
        assert win.daily_run_main_quest.isChecked() is False

        # HelpBadge instances & instant QToolTip hover behavior
        for badge in (
            win.mq_mode_help,
            win.mq_skip_combat_help,
            win.mq_skip_scenario_help,
            win.mq_defeat_help,
            win.mq_auto_form_help,
            win.start_help_badge,
            win.bridge_native_help_badge,
        ):
            assert isinstance(badge, theme.HelpBadge)
            assert badge.objectName() == "HelpBadge"
            assert badge.toolTip()

        shown: list[str] = []
        hidden: list[bool] = []
        monkeypatch.setattr(QToolTip, "showText", lambda _pos, text, *_args: shown.append(text))
        monkeypatch.setattr(QToolTip, "hideText", lambda: hidden.append(True))

        enter_ev = QEnterEvent(QPointF(4, 4), QPointF(4, 4), QPointF(4, 4))
        win.mq_mode_help.enterEvent(enter_ev)
        win.mq_mode_help.leaveEvent(QEvent(QEvent.Type.Leave))
        assert shown == [win.mq_mode_help.toolTip()]
        assert hidden == [True]

        qss = theme.build_app_qss("", "", "")
        assert "QLabel#HelpBadge" in qss
        assert "QToolTip" in qss

        # _format_main_status renders Main Quest Normal & Hard progress
        status_txt = MainWindow._format_main_status(
            {
                "main_quest": {
                    "normal": {
                        "cleared_sequence": 120,
                        "max_sequence": 150,
                        "next_node_name": "Ch4-110-7",
                        "next_node_kind": "battle",
                        "is_open": True,
                        "is_locked_by_previous": False,
                        "is_cleared_all": False,
                        "playable": True,
                    },
                    "hard": {
                        "cleared_sequence": 50,
                        "max_sequence": 150,
                        "next_node_name": "Ch2-50-3",
                        "next_node_kind": "maze_gate",
                        "is_open": True,
                        "is_locked_by_previous": False,
                        "is_cleared_all": False,
                        "playable": False,
                    },
                }
            }
        )
        assert "Main Quest" in status_txt
        assert "Normal: Ch4-110-7 (120/150)" in status_txt
        assert "Hard: Ch2-50-3 (50/150)" in status_txt
    finally:
        win.close()
        app.processEvents()


def test_ui_auto_give_up_spin_round_trip(tmp_path: Path):
    from muvluv_assist.config import RouteConfig

    app = _qt_app()
    cfg_path = tmp_path / "config.yaml"
    save_config(AppConfig(), cfg_path)

    win = MainWindow(config_path=cfg_path, log_dir=tmp_path / "logs")
    try:
        assert win.auto_give_up_spin.minimum() == 0
        assert win.auto_give_up_spin.maximum() == 20
        assert win.auto_give_up_spin.specialValueText() == "Off"
        assert win.auto_give_up_spin.suffix() == " battle(s)"
        assert win.auto_give_up_spin.value() == 0

        win.auto_give_up_spin.setValue(2)
        out_cfg = win.to_config()
        assert out_cfg.route.auto_give_up_after_battles == 2

        win.load_from_config(AppConfig(route=RouteConfig(auto_give_up_after_battles=5)))
        assert win.auto_give_up_spin.value() == 5

        from muvluv_assist.ui.app import _NAV_TABS

        maze_page = win.stack.widget(_NAV_TABS.index("Maze Dive"))
        assert maze_page is not None and maze_page.isAncestorOf(win.auto_give_up_spin)
    finally:
        win.close()
        app.processEvents()


def test_ui_gacha_history_dialog_filter_and_sync(tmp_path: Path):
    from muvluv_assist.ui.app import GachaHistoryDialog

    app = _qt_app()
    hist_path = tmp_path / "gacha_history.json"

    class _FakeBridge:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def get_gacha_history(self):
            self.calls.append("history")
            return {
                "ok": True,
                "memory_db_ready": True,
                "gacha_rolls": [
                    {
                        "id": 10,
                        "rolled_at": "2026-12-17T02:00:00+00:00",
                        "gacha_detail_master_id": 1001,
                        "gacha_master_id": 100,
                        "banner_name": "Pickup Gacha",
                        "banner_type": "Pickup",
                        "is_free": False,
                        "is_paid_only": False,
                        "results": [
                            {"slot": 1, "character_master_id": 1, "character_name": "Meiya", "rarity": 5, "is_style_card": False},
                            {"slot": 2, "character_master_id": 2, "character_name": "Sumika", "rarity": 1, "is_style_card": False},
                        ],
                    },
                    {
                        "id": 11,
                        "rolled_at": "2026-12-17T03:00:00+00:00",
                        "gacha_detail_master_id": 2001,
                        "gacha_master_id": 200,
                        "banner_name": "Standard Gacha",
                        "banner_type": "Standard",
                        "is_free": True,
                        "is_paid_only": False,
                        "results": [
                            {"slot": 1, "character_master_id": 3, "character_name": "Yui", "rarity": 3, "is_style_card": True},
                        ],
                    },
                ],
            }

    fake = _FakeBridge()
    dlg = GachaHistoryDialog(
        hist_path,
        native_attach=False,
        controller_factory=lambda: fake,  # type: ignore[return-value]
    )
    try:
        assert dlg.table.rowCount() == 0
        res = dlg.sync_from_game()
        assert res == (2, 2)
        assert hist_path.is_file()
        assert dlg.table.rowCount() == 3
        assert "3 pulls" in dlg.summary_lbl.text()
        assert "SSR: 1" in dlg.summary_lbl.text()
        assert "Pulls since last SSR: 2" in dlg.summary_lbl.text()

        # Filter to Pickup Gacha
        idx = dlg.banner_filter_combo.findData("Pickup Gacha")
        assert idx >= 0
        dlg.banner_filter_combo.setCurrentIndex(idx)
        app.processEvents()
        assert dlg.table.rowCount() == 2
        assert "Pickup Gacha: 2 pulls" in dlg.summary_lbl.text()
        assert "Pulls since last SSR: 1" in dlg.summary_lbl.text()

        assert GachaHistoryDialog._rarity_label(0) == "?"
        assert GachaHistoryDialog._rarity_label(1) == "R"
        assert GachaHistoryDialog._rarity_label(2) == "R"
        assert GachaHistoryDialog._rarity_label(3) == "SR"
        assert GachaHistoryDialog._rarity_label(4) == "SR"
        assert GachaHistoryDialog._rarity_label(5) == "SSR"
        assert GachaHistoryDialog._rarity_label(6) == "SSR"
        assert GachaHistoryDialog._rarity_label(7) == "UR"

        # Check Pull History button lives on MainWindow Setting tab (not Team Solver)
        from PySide6.QtCore import Qt
        from muvluv_assist.ui.app import _NAV_TABS

        cfg_path = tmp_path / "config.yaml"
        save_config(AppConfig(), cfg_path)
        win = MainWindow(config_path=cfg_path, log_dir=tmp_path / "logs")
        try:
            assert hasattr(win, "gacha_history_btn")
            assert win.gacha_history_btn.text() == "Pull History..."
            assert win.gacha_history_btn.isEnabled() is True
            assert win.gacha_history_btn.focusPolicy() == Qt.FocusPolicy.NoFocus
            setting_page = win.stack.widget(_NAV_TABS.index("Setting"))
            team_solver_page = win.stack.widget(_NAV_TABS.index("Team Solver"))
            assert setting_page is not None and setting_page.isAncestorOf(win.gacha_history_btn)
            assert team_solver_page is not None and not team_solver_page.isAncestorOf(win.gacha_history_btn)
            assert win.bridge_options_box.isAncestorOf(win.gacha_history_btn)
        finally:
            win.close()
    finally:
        dlg.close()
        app.processEvents()


def test_manual_speed_toggle_lifecycle_and_settings_sync(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QMessageBox
    from muvluv_assist.ui import theme

    app = _qt_app()

    # Verify QSS checked styling exists
    qss = theme.build_app_qss("", "", "")
    assert "QPushButton#ActionSecondary:checked" in qss
    assert "background-color: #06b6d4;" in qss
    assert "QPushButton#ActionSecondary:checked:hover" in qss

    cfg = AppConfig()
    cfg.window.execution_mode = "semi_background"
    cfg.window.battle_time_scale = 3.0
    cfg.window.bypass_skip_lock = False
    cfg.window.native_attach = True
    cfg_path = tmp_path / "config.yaml"
    save_config(cfg, cfg_path)

    attach_calls: list[dict[str, object]] = []
    config_calls: list[tuple[bool, float]] = []
    warnings: list[tuple[str, str]] = []
    infos: list[tuple[str, str]] = []

    class _FakeBridge:
        should_fail = False

        def __init__(self, *args, **kwargs):
            pass

        def apply_battle_config(self, bypass_skip_lock: bool, menu_time_scale: float):
            if _FakeBridge.should_fail:
                raise RuntimeError("Direct Bridge unreachable")
            config_calls.append((bypass_skip_lock, menu_time_scale))
            return {"ok": True}

    def _fake_attach(**kwargs):
        attach_calls.append(kwargs)
        return SimpleNamespace(ok=True, message="Attached")

    def _fake_detach(**kwargs):
        return SimpleNamespace(ok=True, message="Detached")

    monkeypatch.setattr("muvluv_assist.ui.app.DirectBridgeInputController", _FakeBridge)
    monkeypatch.setattr("muvluv_assist.ui.app.ensure_native_bridge_attached", _fake_attach)
    monkeypatch.setattr("muvluv_assist.ui.app.detach_native_bridge", _fake_detach)
    monkeypatch.setattr(
        QMessageBox,
        "warning",
        staticmethod(lambda _parent, title, text: warnings.append((title, text))),
    )
    monkeypatch.setattr(
        QMessageBox,
        "information",
        staticmethod(lambda _parent, title, text: infos.append((title, text))),
    )

    log_dir = tmp_path / "logs"
    win = MainWindow(config_path=cfg_path, log_dir=log_dir)
    try:
        # 1. Button existence, initial OFF state, enabled only in direct_bridge mode
        assert hasattr(win, "bridge_manual_speed_btn")
        assert hasattr(win, "bridge_manual_speed_help")
        assert win.bridge_manual_speed_btn.isCheckable() is True
        assert win.bridge_manual_speed_btn.isChecked() is False
        assert win.bridge_manual_speed_btn.text() == "Manual Play Speed-Up: OFF"
        assert win.bridge_manual_speed_btn.focusPolicy() == Qt.FocusPolicy.NoFocus
        assert win.bridge_manual_speed_btn.isEnabled() is False

        idx_bridge = win.execution_mode_combo.findData("direct_bridge")
        win.execution_mode_combo.setCurrentIndex(idx_bridge)
        app.processEvents()
        assert win.bridge_manual_speed_btn.isEnabled() is True

        # 3. Toggling ON when bridge fails reverts to OFF and shows warning
        _FakeBridge.should_fail = True
        win.bridge_manual_speed_btn.click()
        app.processEvents()
        assert win._manual_speed_active is False
        assert win.bridge_manual_speed_btn.isChecked() is False
        assert win.bridge_manual_speed_btn.text() == "Manual Play Speed-Up: OFF"
        assert len(warnings) == 1
        assert warnings[0][0] == "Manual Play Speed-Up"

        # 2. Toggling ON succeeds, attaches native bridge, calls apply_battle_config, updates label & logs
        _FakeBridge.should_fail = False
        attach_calls.clear()
        config_calls.clear()
        win.bridge_manual_speed_btn.click()
        app.processEvents()
        assert len(attach_calls) == 1
        assert config_calls == [(False, 3.0)]
        assert win._manual_speed_active is True
        assert win.bridge_manual_speed_btn.isChecked() is True
        assert win.bridge_manual_speed_btn.text() == "Manual Play Speed-Up: ON (3.0x)"
        assert "[ManualSpeed] Enabled (speed=3.0x, bypass_animation=False)" in win.log_output.toPlainText()
        log_files = list(log_dir.glob("*.log"))
        assert log_files and any("[ManualSpeed] Enabled" in p.read_text(encoding="utf-8") for p in log_files)

        # 4. Changing speed spinbox or bypass checkbox while ON immediately re-applies
        config_calls.clear()
        win.bridge_time_scale_spin.setValue(4.5)
        app.processEvents()
        assert config_calls == [(False, 4.5)]
        assert win.bridge_manual_speed_btn.text() == "Manual Play Speed-Up: ON (4.5x)"

        config_calls.clear()
        win.bridge_bypass_skip_check.setChecked(True)
        app.processEvents()
        assert config_calls == [(True, 4.5)]

        # 5. Toggling OFF resets to (False, 1.0) and updates label
        config_calls.clear()
        win.bridge_manual_speed_btn.click()
        app.processEvents()
        assert config_calls == [(False, 1.0)]
        assert win._manual_speed_active is False
        assert win.bridge_manual_speed_btn.isChecked() is False
        assert win.bridge_manual_speed_btn.text() == "Manual Play Speed-Up: OFF"

        # Hint when enabling at 1.0x with bypass unchecked
        win.bridge_time_scale_spin.setValue(1.0)
        win.bridge_bypass_skip_check.setChecked(False)
        win.bridge_manual_speed_btn.click()
        app.processEvents()
        assert "Global Speed Modifier is 1.0x" in win.log_output.toPlainText()

        # 6. Switching execution mode away from direct_bridge resets speed and turns toggle OFF
        config_calls.clear()
        idx_semi = win.execution_mode_combo.findData("semi_background")
        win.execution_mode_combo.setCurrentIndex(idx_semi)
        app.processEvents()
        assert config_calls == [(False, 1.0)]
        assert win._manual_speed_active is False
        assert win.bridge_manual_speed_btn.isChecked() is False
        assert win.bridge_manual_speed_btn.isEnabled() is False

        # 7. Clicking Detach Native Bridge while ON resets toggle to OFF
        win.execution_mode_combo.setCurrentIndex(idx_bridge)
        win.bridge_time_scale_spin.setValue(2.5)
        win.bridge_manual_speed_btn.click()
        app.processEvents()
        assert win._manual_speed_active is True
        win._detach_native_bridge_clicked()
        assert win._manual_speed_active is False
        assert win.bridge_manual_speed_btn.isChecked() is False
        assert win.bridge_manual_speed_btn.text() == "Manual Play Speed-Up: OFF"

        # 9. closeEvent resets speed to (False, 1.0) when manual speed is active
        win.bridge_manual_speed_btn.click()
        app.processEvents()
        assert win._manual_speed_active is True
        config_calls.clear()
        win.close()
        app.processEvents()
        assert config_calls == [(False, 1.0)]
        assert win._manual_speed_active is False
    finally:
        if win.isVisible():
            win.close()


def test_maze_worker_restores_manual_speed_in_finally(tmp_path: Path, monkeypatch):
    from types import SimpleNamespace

    app = _qt_app()
    applied_configs: list[tuple[bool, float]] = []

    class _DummyWindowCtrl:
        def __init__(self, *args, **kwargs):
            pass

        def wake_and_send_back(self):
            pass

    class _DummyBridge:
        def __init__(self, *args, **kwargs):
            pass

        def apply_battle_config(self, bypass_skip_lock: bool, menu_time_scale: float):
            applied_configs.append((bypass_skip_lock, menu_time_scale))
            return {"ok": True}

    class _DummyRunner:
        def __init__(self, *args, **kwargs):
            pass

        def run_loop(self, max_steps=None):
            pass

    monkeypatch.setattr("muvluv_assist.ui.app.GameWindowController", _DummyWindowCtrl)
    monkeypatch.setattr("muvluv_assist.ui.app.OcrEngine", lambda: object())
    monkeypatch.setattr("muvluv_assist.ui.app.DirectBridgeInputController", _DummyBridge)
    monkeypatch.setattr(
        "muvluv_assist.ui.app.ensure_native_bridge_attached",
        lambda **kwargs: SimpleNamespace(ok=True, message="ok"),
    )
    monkeypatch.setattr("muvluv_assist.ui.app.MazeRunner", _DummyRunner)

    cfg = AppConfig()
    cfg.window.execution_mode = "direct_bridge"
    cfg.window.dry_run = False
    cfg.window.bypass_skip_lock = False
    cfg.window.battle_time_scale = 3.5

    # Default restore_time_scale=1.0 when manual speed is inactive
    applied_configs.clear()
    w_default = MazeWorker(cfg, tmp_path / "logs_default", mode="maze")
    w_default.run()
    assert applied_configs == [(False, 3.5), (False, 1.0)]

    # Preserves manual speed when restore_time_scale and restore_bypass_skip are provided
    applied_configs.clear()
    w_manual = MazeWorker(
        cfg,
        tmp_path / "logs_manual",
        mode="maze",
        restore_time_scale=4.0,
        restore_bypass_skip=True,
    )
    w_manual.run()
    assert applied_configs == [(False, 3.5), (True, 4.0)]

    # MainWindow.start_runner passes manual speed restore kwargs and re-syncs label on finish
    created_workers: list[object] = []

    class _FakeWorker:
        class _Sig:
            def __init__(self):
                self._fns = []

            def connect(self, fn):
                self._fns.append(fn)

            def emit(self, *args):
                for fn in self._fns:
                    fn(*args)

        def __init__(self, w_cfg, log_dir, **kwargs):
            created_workers.append((w_cfg, kwargs))
            self.log_line = self._Sig()
            self.panel_updated = self._Sig()
            self.run_finished = self._Sig()
            self.run_failed = self._Sig()

        def isRunning(self):
            return False

        def start(self):
            self.run_finished.emit(0)

        def request_stop(self):
            pass

        def wait(self, _ms=0):
            return True

    monkeypatch.setattr("muvluv_assist.ui.app.MazeWorker", _FakeWorker)
    cfg_path = tmp_path / "config.yaml"
    save_config(cfg, cfg_path)
    win = MainWindow(config_path=cfg_path, log_dir=tmp_path / "logs_win")
    try:
        win.bridge_bypass_skip_check.setChecked(True)
        win.bridge_time_scale_spin.setValue(4.2)
        win.bridge_manual_speed_btn.click()
        app.processEvents()
        assert win._manual_speed_active is True

        win.start_runner()
        app.processEvents()
        assert len(created_workers) == 1
        assert created_workers[0][1]["restore_time_scale"] == 4.2
        assert created_workers[0][1]["restore_bypass_skip"] is True
        assert win.bridge_manual_speed_btn.text() == "Manual Play Speed-Up: ON (4.2x)"
    finally:
        win.close()






