"""PySide6 desktop UI matching the Muv-LuvAssist v1.0 mockup and wired to MazeRunner."""

from __future__ import annotations

import argparse
import base64
from collections.abc import Callable
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
import re
import subprocess
import sys
import threading

from PySide6.QtCore import QPoint, Qt, QThread, Signal
from PySide6.QtGui import QIntValidator
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QCompleter,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLayout,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QScrollArea,
    QSizeGrip,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from muvluv_assist import __version__
from muvluv_assist.activities.runner import ExtracurricularRunner
from muvluv_assist.bridge_installer import (
    detect_game_dir,
    uninstall_bridge_plugin,
)
from muvluv_assist.config import (
    VALID_EXERCISE_DIFFICULTIES,
    VALID_MAIN_QUEST_MODES,
    AppConfig,
    TuneUpRule,
    load_config,
    save_config,
)
from muvluv_assist.daily.runner import DailyRoutineRunner
from muvluv_assist.exercises.runner import ExercisesRunner
from muvluv_assist.logging_setup import AssistLogger
from muvluv_assist.main_quest.runner import MainQuestRunner
from muvluv_assist.maze.runner import MazeRunner, make_win32_hotkey_checker, resolve_hotkey_vk
from muvluv_assist.maze.tuneup_tracker import TuneUpTracker
from muvluv_assist.native_bridge import (
    detach_native_bridge,
    ensure_native_bridge_attached,
)
from muvluv_assist.paths import default_config_path, default_log_dir, find_resource
from muvluv_assist.simulation.runner import SimulationRunner
from muvluv_assist.ui.theme import (
    DEFAULT_WINDOW_SIZE,
    GLASS_ALPHA,
    HEADER_HEIGHT,
    LOG_WIDTH,
    MASCOT_HEIGHT,
    MASCOT_OPACITY,
    MIN_WINDOW_SIZE,
    NAV_WIDTH,
    HelpBadge,
    apply_app_theme,
    apply_no_focus,
    build_app_qss,
    make_hairline,
    make_help_badge,
    make_mascot_pixmap,
    make_section_card,
)
from muvluv_assist.vision.ocr import OcrEngine
from muvluv_assist.win32.input import (
    MAX_TIME_SCALE,
    MIN_TIME_SCALE,
    DirectBridgeInputController,
    DryRunInputController,
    FgFlashInputController,
    StealthFollowInputController,
)
from muvluv_assist.win32.window import GameWindowController

_NAV_TABS: tuple[str, ...] = (
    "Main",
    "Main Quest",
    "Maze Dive",
    "Simulation",
    "Exercises",
    "Event",
    "Team Solver",
    "Setting",
)

_TAB_START_LABELS: dict[str, str] = {
    "Main": "Start Daily Routine",
    "Main Quest": "Start Main Quest",
    "Maze Dive": "Start Maze Dive",
    "Simulation": "Start Simulation",
    "Exercises": "Start Exercises",
}

_TAB_WORKER_MODES: dict[str, str] = {
    "Main": "daily",
    "Main Quest": "main_quest",
    "Maze Dive": "maze",
    "Simulation": "simulation",
    "Exercises": "exercises",
}

_TAB_START_HELP: dict[str, str] = {
    "Main": "Runs enabled Daily Routine phases in order (Extracurricular, Idle Mining, Simulation, Exercises, optional Main Quest, and Maze Dive).",
    "Main Quest": "Navigates to Main Quest and pushes Normal/Hard campaign battles and Scenarios until cleared, gated, or defeat-limited.",
    "Maze Dive": "Starts Maze Dive exploration runs with relic, route, shop, rest, event, and post-run Tune-Up automation.",
    "Simulation": "Runs Battle Simulation towers according to your selected tower order, Auto Formation, and defeat retry policy.",
    "Exercises": "Navigates to Tactical Exercises and runs the selected difficulty until daily attempts are exhausted.",
}

_MAIN_QUEST_MODE_LABELS: dict[str, str] = {
    "normal": "Normal",
    "hard": "Hard",
    "normal_then_hard": "Normal -> Hard",
    "hard_then_normal": "Hard -> Normal",
}

_RELIC_ROUTE_CARD_HEIGHT = 234

_SIM_TOWER_LABELS: dict[str, str] = {
    "all_attributes": "All",
    "aggressive": "Aggressive",
    "smart": "Smart",
    "shy": "Shy",
    "cute": "Cute",
    "comical": "Comical",
    "clever": "Clever",
}

_EXERCISE_DIFFICULTY_LABELS: dict[str, str] = {
    "highest": "Highest Available",
    "normal": "Normal",
    "hard": "Hard",
    "expert": "Expert",
    "legend": "Legend",
    "endless": "Endless",
}

_ROUTE_LABELS: dict[str, str] = {
    "BATTLE": "Battle",
    "RISKY_BATTLE": "Risky Battle",
    "DISASTER_BATTLE": "Disaster Battle",
    "SHOP": "Shop",
    "REST": "Rest",
    "EVENT": "Event",
    "SUPPORT": "Support",
    "ITEM_SELECTION": "Item Selection",
    "WORKSHOP": "Workshop",
    "RANDOM": "Random",
    "ESCAPE": "Escape",
    "BOSS_BATTLE": "Boss Battle",
}
_ROUTE_KEYS: dict[str, str] = {label: key for key, label in _ROUTE_LABELS.items()}
_ALL_RELICS: tuple[str, ...] = (
    "Double Strike",
    "Explosion",
    "Boost Gear",
    "Reflect",
    "Vital Core",
    "Life Core",
)

_TUNEUP_TABS: tuple[str, ...] = ("Daily", "Type Gear", "Mining", "Artifacts")
_SUBTABS_BY_TAB: dict[str, tuple[str, ...]] = {
    "Daily": ("Skill Report I", "Skill Report II", "Disk", "Unit"),
    "Type Gear": ("Physical", "EN", "Agile"),
    "Mining": (),
    "Artifacts": ("Physical", "EN", "Agile"),
}
_TUNEUP_ITEMS_BY_TAB_SUBTAB: dict[tuple[str, str], tuple[str, ...]] = {
    ("Daily", "Skill Report I"): (
        "Aggressive Skill Report I",
        "Smart Skill Report I",
        "Shy Skill Report I",
        "Cute Skill Report I",
        "Comical Skill Report I",
        "Clever Skill Report I",
    ),
    ("Daily", "Skill Report II"): (
        "Aggressive Skill Report II",
        "Smart Skill Report II",
        "Shy Skill Report II",
        "Cute Skill Report II",
        "Comical Skill Report II",
        "Clever Skill Report II",
    ),
    ("Daily", "Disk"): ("Disk",),
    ("Daily", "Unit"): ("Unit",),
    ("Type Gear", "Physical"): (
        "Phys. Type Sensor",
        "Phys. Type Actuator",
        "Phys. Type Battery",
        "Phys. Type Jet Engine",
    ),
    ("Type Gear", "EN"): (
        "EN Type Sensor",
        "EN Type Actuator",
        "EN Type Battery",
        "EN Type Jet Engine",
    ),
    ("Type Gear", "Agile"): (
        "Agile Type Sensor",
        "Agile Type Actuator",
        "Agile Type Battery",
        "Agile Type Jet Engine",
    ),
    ("Mining", ""): (
        "Mining Rate (Funds)",
        "Mining Rate (Training Report)",
        "Mining Rate (Technical Report)",
    ),
    ("Artifacts", "Physical"): (
        "Artifact - HP",
        "Artifact - ATK",
        "Artifact - DEF",
        "Artifact - AS",
        "Artifact - CRT",
        "Artifact Crystal - HP",
        "Artifact Crystal - ATK",
        "Artifact Crystal - DEF",
    ),
    ("Artifacts", "EN"): (
        "Artifact - HP",
        "Artifact - ATK",
        "Artifact - DEF",
        "Artifact - AS",
        "Artifact - CRT",
        "Artifact Crystal - HP",
        "Artifact Crystal - ATK",
        "Artifact Crystal - DEF",
    ),
    ("Artifacts", "Agile"): (
        "Artifact - HP",
        "Artifact - ATK",
        "Artifact - DEF",
        "Artifact - AS",
        "Artifact - CRT",
        "Artifact Crystal - HP",
        "Artifact Crystal - ATK",
        "Artifact Crystal - DEF",
    ),
}
_DEFAULT_SUBTAB_BY_ITEM: dict[str, str] = {
    "Aggressive Skill Report I": "Skill Report I",
    "Smart Skill Report I": "Skill Report I",
    "Shy Skill Report I": "Skill Report I",
    "Cute Skill Report I": "Skill Report I",
    "Comical Skill Report I": "Skill Report I",
    "Clever Skill Report I": "Skill Report I",
    "Aggressive Skill Report II": "Skill Report II",
    "Disk": "Disk",
    "Unit": "Unit",
    "Phys. Type Sensor": "Physical",
    "Phys. Type Actuator": "Physical",
    "Phys. Type Battery": "Physical",
    "Phys. Type Jet Engine": "Physical",
    "EN Type Sensor": "EN",
    "EN Type Actuator": "EN",
    "EN Type Battery": "EN",
    "EN Type Jet Engine": "EN",
    "Agile Type Sensor": "Agile",
    "Agile Type Actuator": "Agile",
    "Agile Type Battery": "Agile",
    "Agile Type Jet Engine": "Agile",
    "Artifact - HP": "Physical",
    "Artifact - ATK": "Physical",
    "Artifact - DEF": "Physical",
    "Artifact - AS": "Physical",
    "Artifact - CRT": "Physical",
    "Artifact Crystal - HP": "Physical",
    "Artifact Crystal - ATK": "Physical",
    "Artifact Crystal - DEF": "Physical",
}

def _resolve_ui_dir() -> Path:
    """Resolve the UI asset directory (works in both source and PyInstaller frozen builds)."""
    if getattr(sys, "frozen", False):
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            bundled = Path(meipass) / "muvluv_assist" / "ui"
            if bundled.is_dir():
                return bundled
    return Path(__file__).resolve().parent


_UI_DIR = _resolve_ui_dir()
_CHEVRON_SVG = (_UI_DIR / "chevron_down.svg").as_posix()
_CHEVRON_UP_SVG = (_UI_DIR / "chevron_up.svg").as_posix()
_CHECK_SVG = (_UI_DIR / "check.svg").as_posix()


def _find_mascot_path() -> Path | None:
    return find_resource("mascot.png", anchor_file=__file__)


def _find_rdp_script_path() -> Path | None:
    return find_resource(Path("scripts") / "setup_local_rdp.ps1", anchor_file=__file__)


class _DraggableHeaderBar(QFrame):
    """Custom frameless title bar supporting click-and-drag window movement."""

    def __init__(self, window: QMainWindow) -> None:
        super().__init__(window)
        self._window = window
        self._drag_offset: QPoint | None = None

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt override
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_offset = (
                event.globalPosition().toPoint() - self._window.frameGeometry().topLeft()
            )
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt override
        if self._drag_offset is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            self._window.move(event.globalPosition().toPoint() - self._drag_offset)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt override
        self._drag_offset = None
        super().mouseReleaseEvent(event)


def _infer_sub_tab(tab: str, item: str, explicit_sub_tab: str | None = None) -> str | None:
    if explicit_sub_tab:
        return explicit_sub_tab
    if tab == "Mining":
        return None
    return _DEFAULT_SUBTAB_BY_ITEM.get(item)


def _clear_layout(
    layout: QLayout,
    *,
    before_detach: Callable[[QWidget], None] | None = None,
) -> None:
    """Immediately detach and schedule deletion for all widgets and nested layouts."""
    while layout.count():
        item = layout.takeAt(0)
        if item is None:
            continue
        widget = item.widget()
        if widget is not None:
            if before_detach is not None:
                before_detach(widget)
            widget.hide()
            widget.setParent(None)
            widget.deleteLater()
        else:
            child_layout = item.layout()
            if child_layout is not None:
                _clear_layout(child_layout, before_detach=before_detach)


class PriorityListEditor(QWidget):
    """Checkable, reorderable priority list with Up/Down buttons."""

    def __init__(self, items: list[tuple[str, bool]], parent: QWidget | None = None, *, removable: bool = False) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        self.list_widget = QListWidget(self)
        self.list_widget.setMinimumHeight(96)
        self.set_items(items)
        layout.addWidget(self.list_widget, 1)

        btn_col = QVBoxLayout()
        btn_col.setContentsMargins(0, 0, 0, 0)
        btn_col.setSpacing(4)
        self.up_btn = QPushButton("▲", self)
        self.up_btn.setObjectName("CompactToolBtn")
        self.up_btn.setFixedSize(24, 24)
        apply_no_focus(self.up_btn)
        self.up_btn.clicked.connect(lambda: self._move_selected(-1))

        self.down_btn = QPushButton("▼", self)
        self.down_btn.setObjectName("CompactToolBtn")
        self.down_btn.setFixedSize(24, 24)
        apply_no_focus(self.down_btn)
        self.down_btn.clicked.connect(lambda: self._move_selected(1))

        btn_col.addWidget(self.up_btn)
        btn_col.addWidget(self.down_btn)
        if removable:
            self.remove_btn = QPushButton("×", self)
            self.remove_btn.setObjectName("CompactToolBtn")
            self.remove_btn.setFixedSize(24, 24)
            apply_no_focus(self.remove_btn)
            self.remove_btn.clicked.connect(self._remove_selected)
            btn_col.addWidget(self.remove_btn)
        btn_col.addStretch(1)
        layout.addLayout(btn_col)

    def set_items(
        self,
        items: list[tuple[str, bool]],
        tooltips: dict[str, str] | None = None,
    ) -> None:
        self.list_widget.clear()
        for label, checked in items:
            item = QListWidgetItem(label)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
            if tooltips and label in tooltips:
                item.setToolTip(tooltips[label])
            self.list_widget.addItem(item)
        if self.list_widget.count() > 0:
            self.list_widget.setCurrentRow(0)

    def checked_labels(self) -> list[str]:
        out: list[str] = []
        for idx in range(self.list_widget.count()):
            item = self.list_widget.item(idx)
            if item is not None and item.checkState() == Qt.CheckState.Checked:
                out.append(item.text())
        return out

    def _move_selected(self, delta: int) -> None:
        row = self.list_widget.currentRow()
        if row < 0:
            return
        target = row + delta
        if target < 0 or target >= self.list_widget.count():
            return
        item = self.list_widget.takeItem(row)
        self.list_widget.insertItem(target, item)
        self.list_widget.setCurrentRow(target)

    def _remove_selected(self) -> None:
        row = self.list_widget.currentRow()
        if row < 0:
            return
        self.list_widget.takeItem(row)
        remaining = self.list_widget.count()
        if remaining > 0:
            self.list_widget.setCurrentRow(min(row, remaining - 1))
        else:
            self.list_widget.setCurrentRow(-1)

    def add_item(self, label: str, checked: bool = True, tooltip: str = "") -> bool:
        for idx in range(self.list_widget.count()):
            existing = self.list_widget.item(idx)
            if existing is not None and existing.text() == label:
                return False
        item = QListWidgetItem(label)
        item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
        item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
        if tooltip:
            item.setToolTip(tooltip)
        self.list_widget.addItem(item)
        return True


class _NoWheelComboBox(QComboBox):
    """QComboBox that passes wheel scrolling to the parent scroll area when closed."""

    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt override
        if self.view().isVisible():
            super().wheelEvent(event)
            return
        event.ignore()


class MazeWorker(QThread):
    """Background worker executing `MazeRunner` while streaming logs and status to Qt."""

    log_line = Signal(str)
    panel_updated = Signal(str)
    run_finished = Signal(int)
    run_failed = Signal(str)

    def __init__(
        self,
        cfg: AppConfig,
        log_dir: Path,
        verbose: bool = False,
        runner_fn: Callable[[AppConfig, AssistLogger, Callable[[int], bool]], int] | None = None,
        parent: QWidget | None = None,
        mode: str = "maze",
        restore_time_scale: float = 1.0,
        restore_bypass_skip: bool | None = None,
    ) -> None:
        super().__init__(parent)
        self.cfg = deepcopy(cfg)
        self.log_dir = Path(log_dir)
        self.verbose = verbose
        self._runner_fn = runner_fn
        self.mode = mode
        self._restore_time_scale = float(restore_time_scale)
        self._restore_bypass_skip = restore_bypass_skip
        self._lock = threading.Lock()
        self._pause_pulses = 0
        self._stop_pulses = 0
        self._active_daily_runner: DailyRoutineRunner | None = None
        self._pause_vk = resolve_hotkey_vk(self.cfg.runner.pause_hotkey)
        self._stop_vk = resolve_hotkey_vk(self.cfg.runner.stop_hotkey)

    def request_pause_toggle(self) -> None:
        with self._lock:
            self._pause_pulses += 1

    def request_stop(self) -> None:
        with self._lock:
            self._stop_pulses += 1
            daily_runner = self._active_daily_runner
        if daily_runner is not None:
            daily_runner.request_stop()

    def _make_combined_hotkey_checker(self) -> Callable[[int], bool]:
        win32_checker = make_win32_hotkey_checker()

        def _checker(vk: int) -> bool:
            with self._lock:
                if vk == self._stop_vk and self._stop_pulses > 0:
                    self._stop_pulses -= 1
                    return True
                if vk == self._pause_vk and self._pause_pulses > 0:
                    self._pause_pulses -= 1
                    return True
            return win32_checker(vk)

        return _checker

    def run(self) -> None:
        logger = AssistLogger(
            self.log_dir,
            verbose=self.verbose,
            on_status=lambda msg: self.log_line.emit(f"[INFO] {msg}"),
            on_warning=lambda msg: self.log_line.emit(f"[WARN] {msg}"),
            on_error=lambda msg: self.log_line.emit(f"[ERROR] {msg}"),
            on_debug=(lambda msg: self.log_line.emit(f"[DEBUG] {msg}")) if self.verbose else None,
            on_panel=self.panel_updated.emit,
        )
        bridge_ctrl: DirectBridgeInputController | None = None
        try:
            hotkey_checker = self._make_combined_hotkey_checker()
            if self._runner_fn is not None:
                code = self._runner_fn(self.cfg, logger, hotkey_checker)
                self.run_finished.emit(code)
                return

            window_ctrl = GameWindowController(self.cfg.window)
            ocr = OcrEngine()
            window_ctrl.wake_and_send_back()

            if self.cfg.window.dry_run:
                input_ctrl = DryRunInputController(
                    logger,
                    cooldown_sec=self.cfg.window.click_cooldown_sec,
                    canonical_size=self.cfg.window.canonical_size,
                )
                mode_label = "DRY-RUN"
            else:
                exec_mode = getattr(self.cfg.window, "execution_mode", "semi_background")
                if exec_mode == "direct_bridge":
                    if getattr(self.cfg.window, "native_attach", True):
                        attach_res = ensure_native_bridge_attached(
                            bridge_url=self.cfg.window.bridge_url,
                            process_name=self.cfg.window.process_name,
                            delivery_mode=self.cfg.window.native_delivery_mode,
                            loader_dir=self.cfg.window.native_loader_dir,
                        )
                        if attach_res.ok:
                            logger.status(f"[NativeBridge] {attach_res.message}")
                        else:
                            logger.warning(f"[NativeBridge] Attach warning: {attach_res.message}")
                    bridge_ctrl = DirectBridgeInputController(
                        cooldown_sec=self.cfg.window.click_cooldown_sec,
                        mouse_down_ms=self.cfg.window.mouse_down_ms,
                        canonical_size=self.cfg.window.canonical_size,
                        bridge_url=self.cfg.window.bridge_url,
                        timeout_sec=self.cfg.window.bridge_timeout_sec,
                    )
                    input_ctrl = bridge_ctrl
                    try:
                        bridge_ctrl.apply_battle_config(
                            self.cfg.window.bypass_skip_lock,
                            self.cfg.window.battle_time_scale,
                        )
                    except Exception as exc:
                        logger.debug(f"[NativeBridge] apply_battle_config failed: {exc}")
                elif exec_mode == "semi_background_2":
                    input_ctrl = StealthFollowInputController(
                        cooldown_sec=self.cfg.window.click_cooldown_sec,
                        mouse_down_ms=self.cfg.window.mouse_down_ms,
                        canonical_size=self.cfg.window.canonical_size,
                        pre_click_settle_ms=self.cfg.window.pre_click_settle_ms,
                        post_click_settle_ms=self.cfg.window.post_click_settle_ms,
                        force_client_size=self.cfg.window.force_client_size,
                        idle_defer_ms=self.cfg.window.idle_defer_ms,
                        idle_max_wait_ms=self.cfg.window.idle_max_wait_ms,
                    )
                else:
                    input_ctrl = FgFlashInputController(
                        cooldown_sec=self.cfg.window.click_cooldown_sec,
                        mouse_down_ms=self.cfg.window.mouse_down_ms,
                        canonical_size=self.cfg.window.canonical_size,
                        pre_click_settle_ms=self.cfg.window.pre_click_settle_ms,
                        post_click_settle_ms=self.cfg.window.post_click_settle_ms,
                        cloak=(exec_mode != "foreground"),
                        idle_defer_ms=self.cfg.window.idle_defer_ms,
                        idle_max_wait_ms=self.cfg.window.idle_max_wait_ms,
                    )
                mode_label = "LIVE"

            max_steps = 1 if self.cfg.window.dry_run else None
            if self.mode == "daily":
                logger.status(
                    f"Starting Daily Routine ({mode_label}) | "
                    f"extra={self.cfg.daily.run_extracurricular} | "
                    f"idle={self.cfg.daily.run_idle_mining} | "
                    f"sim={self.cfg.daily.run_simulation} | "
                    f"exercises={self.cfg.daily.run_exercises} | "
                    f"main_quest={self.cfg.daily.run_main_quest} | "
                    f"maze={self.cfg.daily.run_maze_dive}"
                )
                daily_runner = DailyRoutineRunner(
                    self.cfg,
                    window_ctrl,
                    input_ctrl,
                    ocr,
                    logger,
                    hotkey_checker=hotkey_checker,
                )
                with self._lock:
                    self._active_daily_runner = daily_runner
                try:
                    daily_runner.run(max_steps_per_phase=max_steps)
                finally:
                    with self._lock:
                        self._active_daily_runner = None
            elif self.mode == "main_quest":
                logger.status(
                    f"Starting Main Quest ({mode_label}) | "
                    f"mode={self.cfg.main_quest.mode} | "
                    f"skip_combat={self.cfg.main_quest.auto_skip_combat} | "
                    f"skip_scenario={self.cfg.main_quest.auto_skip_scenario} | "
                    f"max_defeat_retries={self.cfg.main_quest.max_defeat_retries} | "
                    f"auto_formation={self.cfg.main_quest.auto_formation}"
                )
                mq_runner = MainQuestRunner(
                    self.cfg,
                    window_ctrl,
                    input_ctrl,
                    ocr,
                    logger,
                    hotkey_checker=hotkey_checker,
                )
                mq_runner.run(max_steps=max_steps)
            elif self.mode == "extracurricular":
                logger.status(
                    f"Starting Extracurricular & Idle Mining ({mode_label}) | "
                    f"collect_all={self.cfg.extracurricular.collect_all} | "
                    f"do_all={self.cfg.extracurricular.do_all} | "
                    f"idle_collect={self.cfg.extracurricular.idle_mining_collect}"
                )
                extra_runner = ExtracurricularRunner(
                    self.cfg,
                    window_ctrl,
                    input_ctrl,
                    ocr,
                    logger,
                    hotkey_checker=hotkey_checker,
                )
                extra_runner.run(max_steps=max_steps)
            elif self.mode == "exercises":
                logger.status(
                    f"Starting Exercises ({mode_label}) | "
                    f"difficulty={self.cfg.exercises.difficulty} | "
                    f"max_defeat_retries={self.cfg.exercises.max_defeat_retries} | "
                    f"auto_formation={self.cfg.exercises.auto_formation}"
                )
                ex_runner = ExercisesRunner(
                    self.cfg,
                    window_ctrl,
                    input_ctrl,
                    ocr,
                    logger,
                    hotkey_checker=hotkey_checker,
                )
                ex_runner.run(max_steps=max_steps)
            elif self.mode == "simulation":
                logger.status(
                    f"Starting Battle Simulation ({mode_label}) | "
                    f"tower={self.cfg.simulation.tower} | "
                    f"auto_run={self.cfg.simulation.auto_run} | "
                    f"max_defeat_retries={self.cfg.simulation.max_defeat_retries} | "
                    f"auto_formation={self.cfg.simulation.auto_formation}"
                )
                sim_runner = SimulationRunner(
                    self.cfg,
                    window_ctrl,
                    input_ctrl,
                    ocr,
                    logger,
                    hotkey_checker=hotkey_checker,
                )
                sim_runner.run(max_steps=max_steps)
            else:
                logger.status(
                    f"Starting Maze Dive Assistant ({mode_label}) | "
                    f"start_area={self.cfg.start_area.mode}:{self.cfg.start_area.target_area} | "
                    f"max_runs={self.cfg.runner.max_runs} | "
                    f"hotkeys={self.cfg.runner.pause_hotkey}/{self.cfg.runner.stop_hotkey}"
                )
                runner = MazeRunner(
                    self.cfg,
                    window_ctrl,
                    input_ctrl,
                    ocr,
                    logger,
                    hotkey_checker=hotkey_checker,
                )
                runner.run_loop(max_steps=max_steps)
            self.run_finished.emit(0)
        except Exception as exc:  # noqa: BLE001 - surface runtime failure to UI log
            logger.error(f"Worker stopped with error: {exc}")
            self.run_failed.emit(str(exc))
        finally:
            if bridge_ctrl is not None:
                try:
                    restore_bypass = (
                        self.cfg.window.bypass_skip_lock
                        if self._restore_bypass_skip is None
                        else bool(self._restore_bypass_skip)
                    )
                    bridge_ctrl.apply_battle_config(restore_bypass, self._restore_time_scale)
                except Exception as exc:
                    logger.debug(f"[NativeBridge] apply_battle_config failed: {exc}")
            logger.close()


class GachaHistoryDialog(QDialog):
    """Modal viewer, bridge syncer, and CSV exporter for archived Gacha pull history."""

    def __init__(
        self,
        history_path: Path,
        *,
        bridge_url: str = "http://127.0.0.1:8766",
        bridge_timeout_sec: float = 1.5,
        native_attach: bool = True,
        process_name: str = "muv_luv_girlsgardenx_cl.exe",
        delivery_mode: str = "manual_map",
        loader_dir: str = "",
        parent: QWidget | None = None,
        controller_factory: Callable[[], DirectBridgeInputController] | None = None,
        attach_fn: Callable[..., object] | None = None,
        on_log: Callable[[str], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self.history_path = Path(history_path)
        self.bridge_url = bridge_url
        self.bridge_timeout_sec = float(bridge_timeout_sec)
        self.native_attach = bool(native_attach)
        self.process_name = process_name
        self.delivery_mode = delivery_mode
        self.loader_dir = loader_dir
        self._controller_factory = controller_factory
        self._attach_fn = attach_fn or ensure_native_bridge_attached
        self._on_log = on_log

        self.setWindowTitle("Gacha Pull History")
        self.resize(780, 500)

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 10)
        root.setSpacing(8)

        top_row = QHBoxLayout()
        top_row.setSpacing(6)
        top_row.addWidget(QLabel("Banner:", self))
        self.banner_filter_combo = _NoWheelComboBox(self)
        self.banner_filter_combo.currentIndexChanged.connect(self._render_current_filter)
        top_row.addWidget(self.banner_filter_combo, 1)

        self.sync_btn = QPushButton("Sync Pulls from Game", self)
        self.sync_btn.setObjectName("ActionSecondary")
        apply_no_focus(self.sync_btn)
        self.sync_btn.clicked.connect(self.sync_from_game)
        top_row.addWidget(self.sync_btn)

        self.export_btn = QPushButton("Export CSV...", self)
        self.export_btn.setObjectName("ActionSecondary")
        apply_no_focus(self.export_btn)
        self.export_btn.clicked.connect(self._export_csv_clicked)
        top_row.addWidget(self.export_btn)
        root.addLayout(top_row)

        self.summary_lbl = QLabel("", self)
        self.summary_lbl.setWordWrap(True)
        root.addWidget(self.summary_lbl)

        self.table = QTableWidget(0, 5, self)
        self.table.setHorizontalHeaderLabels(["Rolled At", "Banner", "Character", "Rarity", "Type"])
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.verticalHeader().setVisible(False)
        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        root.addWidget(self.table, 1)

        close_row = QHBoxLayout()
        close_row.addStretch(1)
        close_btn = QPushButton("Close", self)
        close_btn.setObjectName("ActionSecondary")
        apply_no_focus(close_btn)
        close_btn.clicked.connect(self.accept)
        close_row.addWidget(close_btn)
        root.addLayout(close_row)

        from muvluv_assist.solver.gacha_history import load_gacha_history

        self.store = load_gacha_history(self.history_path)
        self.refresh()

    @staticmethod
    def _rarity_label(rarity: int) -> str:
        if rarity >= 7:
            return "UR"
        if rarity >= 5:
            return "SSR"
        if rarity >= 3:
            return "SR"
        if rarity >= 1:
            return "R"
        return "?"

    def refresh(self) -> None:
        prev_filter = self.banner_filter_combo.currentData()
        self.banner_filter_combo.blockSignals(True)
        self.banner_filter_combo.clear()
        self.banner_filter_combo.addItem("All Banners", None)
        for name in self.store.banner_names():
            self.banner_filter_combo.addItem(name, name)
        if prev_filter is not None:
            idx = self.banner_filter_combo.findData(prev_filter)
            self.banner_filter_combo.setCurrentIndex(max(0, idx))
        self.banner_filter_combo.blockSignals(False)
        self._render_current_filter()

    def _render_current_filter(self) -> None:
        from muvluv_assist.solver.gacha_history import compute_summary

        selected_banner = self.banner_filter_combo.currentData()
        rolls = self.store.filtered_rolls(selected_banner)
        label = str(selected_banner) if selected_banner else "All Banners"
        summary = compute_summary(rolls, banner_name=label)
        self.summary_lbl.setText(
            f"{label}: {summary.total_pulls} pulls ({summary.total_rolls} rolls) | "
            f"SSR: {summary.ssr_count} ({summary.ssr_rate_pct:.2f}%) | "
            f"SR: {summary.sr_count} | R: {summary.r_count} | "
            f"Pulls since last SSR: {summary.pulls_since_last_ssr}"
        )

        rows: list[tuple[str, str, str, str, str]] = []
        for roll in rolls:
            for entry in sorted(roll.results, key=lambda e: e.slot, reverse=True):
                char_label = entry.character_name or f"#{entry.character_master_id}"
                entry_type = "Style Card" if entry.is_style_card else (roll.banner_type or "Character")
                rows.append(
                    (
                        roll.rolled_at,
                        roll.banner_name,
                        char_label,
                        self._rarity_label(entry.rarity),
                        entry_type,
                    )
                )

        self.table.setRowCount(len(rows))
        for row_idx, row_vals in enumerate(rows):
            for col_idx, text in enumerate(row_vals):
                self.table.setItem(row_idx, col_idx, QTableWidgetItem(text))

    def sync_from_game(self) -> tuple[int, int] | None:
        from muvluv_assist.solver.gacha_history import save_gacha_history

        if self.native_attach:
            attach_res = self._attach_fn(
                bridge_url=self.bridge_url,
                process_name=self.process_name,
                delivery_mode=self.delivery_mode,
                loader_dir=self.loader_dir,
            )
            if self._on_log is not None and hasattr(attach_res, "message"):
                level = "INFO" if getattr(attach_res, "ok", False) else "WARN"
                self._on_log(f"[{level}] [NativeBridge] {attach_res.message}")

        ctrl = (
            self._controller_factory()
            if self._controller_factory is not None
            else DirectBridgeInputController(
                cooldown_sec=0.0,
                bridge_url=self.bridge_url,
                timeout_sec=self.bridge_timeout_sec,
            )
        )
        raw_rolls: list[dict] | None = None
        if hasattr(ctrl, "get_gacha_history"):
            hist = ctrl.get_gacha_history()
            if isinstance(hist, dict) and hist.get("ok") and isinstance(hist.get("gacha_rolls"), list):
                raw_rolls = hist["gacha_rolls"]

        if raw_rolls is None and hasattr(ctrl, "get_account_snapshot"):
            acct = ctrl.get_account_snapshot()
            if isinstance(acct, dict) and acct.get("ok") and isinstance(acct.get("gacha_rolls"), list):
                raw_rolls = acct["gacha_rolls"]

        if raw_rolls is None:
            QMessageBox.warning(
                self,
                "Sync Pull History Failed",
                f"Direct Bridge is not reachable at {self.bridge_url}/gacha/history.",
            )
            return None

        added, total = self.store.merge_rolls(raw_rolls)
        save_gacha_history(self.store, self.history_path)
        self.refresh()
        if self._on_log is not None:
            self._on_log(
                f"[INFO] Gacha pull history synced: +{added} new roll(s), {total} total archived."
            )
        return added, total

    def _export_csv_clicked(self) -> None:
        from muvluv_assist.solver.gacha_history import export_gacha_history_csv

        default_name = str(self.history_path.with_suffix(".csv"))
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            "Export Gacha Pull History CSV",
            default_name,
            "CSV Files (*.csv);;All Files (*)",
        )
        if not chosen:
            return
        selected_banner = self.banner_filter_combo.currentData()
        count = export_gacha_history_csv(self.store, Path(chosen), banner_name=selected_banner)
        if self._on_log is not None:
            self._on_log(f"[INFO] Exported {count} gacha pull row(s) to {chosen}")
        QMessageBox.information(
            self,
            "Export Complete",
            f"Exported {count} pull row(s) to:\n{chosen}",
        )


class MainWindow(QMainWindow):
    """Main desktop window implementing the Muv-LuvAssist v1.0 mockup."""

    rdp_log_signal = Signal(str)
    main_status_signal = Signal(str)

    def __init__(
        self,
        config_path: Path | None = None,
        *,
        log_dir: Path | None = None,
        verbose: bool = False,
        worker_factory: Callable[[AppConfig, Path, bool], MazeWorker] | None = None,
    ) -> None:
        super().__init__()
        self.config_path = config_path or default_config_path()
        self.log_dir = Path(log_dir) if log_dir is not None else default_log_dir()
        self.verbose = verbose
        self._worker_factory = worker_factory
        self._worker: MazeWorker | None = None
        self._status_refresh_thread: threading.Thread | None = None
        self._manual_speed_active: bool = False
        self._loading_config: bool = False

        if self.config_path.is_file():
            self.cfg = load_config(self.config_path)
        else:
            self.cfg = AppConfig()

        self.setWindowTitle(f"Muv-LuvAssist v{__version__}")
        self.setWindowFlags(Qt.WindowType.FramelessWindowHint | Qt.WindowType.Window)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMinimumSize(*MIN_WINDOW_SIZE)
        self.resize(*DEFAULT_WINDOW_SIZE)
        qss = build_app_qss(
            _CHECK_SVG,
            _CHEVRON_SVG,
            _CHEVRON_UP_SVG,
            glass_alpha=GLASS_ALPHA,
        )
        apply_app_theme(QApplication.instance(), qss)
        self.setStyleSheet(qss)

        self._build_ui()
        self.rdp_log_signal.connect(self.append_log)
        self.main_status_signal.connect(self._on_main_status_updated)
        self.load_from_config(self.cfg)

    def _build_ui(self) -> None:
        root = QWidget(self)
        root.setObjectName("RootWidget")
        self.setCentralWidget(root)

        root_layout = QVBoxLayout(root)
        root_layout.setContentsMargins(6, 6, 6, 6)
        root_layout.setSpacing(0)

        self.glass_container = QFrame(root)
        self.glass_container.setObjectName("GlassContainer")
        root_layout.addWidget(self.glass_container)

        outer = QVBoxLayout(self.glass_container)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(0)

        outer.addWidget(self._build_header_bar())

        self._solver_db = None
        self._solver_db_error = ""
        try:
            from muvluv_assist.data.master_db import load_master_db

            self._solver_db = load_master_db(out_cache_path=self.log_dir / "master_cache" / "master_db.json")
        except Exception as exc:
            self._solver_db_error = str(exc)

        body = QHBoxLayout()
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(0)
        body.addWidget(self._build_nav_panel())
        self.center_panel = self._build_center_panel()
        body.addWidget(self.center_panel, 1)
        self.log_panel = self._build_log_panel()
        body.addWidget(self.log_panel)
        outer.addLayout(body, 1)

        self.mascot_label: QLabel | None = None
        mascot_path = _find_mascot_path()
        if mascot_path is not None:
            faded = make_mascot_pixmap(
                mascot_path,
                target_height=MASCOT_HEIGHT,
                opacity=MASCOT_OPACITY,
            )
            if faded is not None:
                lbl = QLabel(self.log_panel)
                lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
                lbl.setStyleSheet("background: transparent;")
                lbl.setPixmap(faded)
                lbl.resize(faded.size())
                lbl.lower()
                lbl.show()
                self.mascot_label = lbl
                self._position_mascot()

        self.size_grip = QSizeGrip(self.glass_container)
        self.size_grip.setFixedSize(14, 14)
        self.size_grip.setStyleSheet("background: transparent;")
        self._update_start_button_for_tab(self.stack.currentIndex())

    def _position_mascot(self) -> None:
        if hasattr(self, "size_grip"):
            self.size_grip.move(
                self.glass_container.width() - self.size_grip.width() - 4,
                self.glass_container.height() - self.size_grip.height() - 4,
            )
            self.size_grip.raise_()
        if self.mascot_label is None:
            return
        box = self.log_output.geometry()
        if box.width() > 0 and box.height() > 0:
            x = max(box.left() + 4, box.right() - self.mascot_label.width() - 4)
            y = max(box.top() + 4, box.bottom() - self.mascot_label.height() - 1)
        else:
            x = max(8, self.log_panel.width() - self.mascot_label.width() - 12)
            y = max(8, self.log_panel.height() - self.mascot_label.height() - 110)
        self.mascot_label.move(x, y)
        self.mascot_label.lower()

    def showEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().showEvent(event)
        self._position_mascot()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt override
        super().resizeEvent(event)
        self._position_mascot()

    def _build_header_bar(self) -> QFrame:
        bar = _DraggableHeaderBar(self)
        bar.setObjectName("HeaderBar")
        bar.setFixedHeight(HEADER_HEIGHT)
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(10, 0, 6, 0)
        layout.setSpacing(6)

        title = QLabel(f"Muv-LuvAssist  |  v{__version__}", bar)
        title.setObjectName("HeaderTitle")
        layout.addWidget(title)
        layout.addStretch(1)

        min_btn = QPushButton("–", bar)
        min_btn.setObjectName("WindowCtrlBtn")
        min_btn.setFixedSize(24, 22)
        apply_no_focus(min_btn)
        min_btn.clicked.connect(self.showMinimized)
        layout.addWidget(min_btn)

        close_btn = QPushButton("×", bar)
        close_btn.setObjectName("WindowCtrlBtn")
        close_btn.setProperty("closeBtn", "true")
        close_btn.setFixedSize(24, 22)
        apply_no_focus(close_btn)
        close_btn.clicked.connect(self.close)
        layout.addWidget(close_btn)
        return bar

    def _build_nav_panel(self) -> QFrame:
        panel = QFrame(self)
        panel.setObjectName("NavPanel")
        panel.setFixedWidth(NAV_WIDTH)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(6, 8, 6, 8)
        layout.setSpacing(3)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        self.nav_buttons: dict[str, QPushButton] = {}

        active_tabs = ("Main", "Main Quest", "Maze Dive", "Simulation", "Exercises", "Team Solver")
        placeholder_tabs = ("Event",)

        for name in active_tabs:
            idx = _NAV_TABS.index(name)
            btn = QPushButton(name, panel)
            btn.setObjectName("NavButton")
            btn.setCheckable(True)
            apply_no_focus(btn)
            self.nav_group.addButton(btn, idx)
            self.nav_buttons[name] = btn
            layout.addWidget(btn)

        divider = make_hairline(panel)
        layout.addSpacing(3)
        layout.addWidget(divider)
        layout.addSpacing(3)

        for name in placeholder_tabs:
            idx = _NAV_TABS.index(name)
            btn = QPushButton(name, panel)
            btn.setObjectName("NavPlaceholderBtn")
            btn.setCheckable(True)
            apply_no_focus(btn)
            self.nav_group.addButton(btn, idx)
            self.nav_buttons[name] = btn
            layout.addWidget(btn)

        layout.addStretch(1)

        setting_idx = _NAV_TABS.index("Setting")
        setting_btn = QPushButton("Setting", panel)
        setting_btn.setObjectName("NavButton")
        setting_btn.setCheckable(True)
        apply_no_focus(setting_btn)
        self.nav_group.addButton(setting_btn, setting_idx)
        self.nav_buttons["Setting"] = setting_btn
        layout.addWidget(setting_btn)

        self.nav_group.idClicked.connect(self._on_nav_clicked)
        return panel

    def _build_center_panel(self) -> QFrame:
        panel = QFrame(self)
        panel.setObjectName("CenterPanel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        self.stack = QStackedWidget(panel)
        self.stack.addWidget(self._build_main_page())
        self.stack.addWidget(self._build_main_quest_page())
        self.stack.addWidget(self._build_maze_dive_page())
        self.stack.addWidget(self._build_simulation_page())
        self.stack.addWidget(self._build_exercises_page())
        self.stack.addWidget(self._build_coming_soon_page())
        self.stack.addWidget(self._build_team_solver_page())
        self.stack.addWidget(self._build_setting_page())
        layout.addWidget(self.stack)

        main_idx = _NAV_TABS.index("Main")
        self.nav_buttons["Main"].setChecked(True)
        self.stack.setCurrentIndex(main_idx)
        return panel

    def _build_main_page(self) -> QScrollArea:
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        page = QWidget(scroll)
        page.setObjectName("ScrollContent")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(8)

        extra_box, extra_layout = make_section_card("Extracurricular & Idle Mining", page)
        self.extra_collect_all_check = QCheckBox(
            "Collect All Finished Extracurricular Assignments", extra_box
        )
        self.extra_do_all_check = QCheckBox(
            "Do All (Dispatch Unset Extracurricular Slots)", extra_box
        )
        self.extra_idle_collect_check = QCheckBox("Idle Mining Collect", extra_box)
        for chk in (
            self.extra_collect_all_check,
            self.extra_do_all_check,
            self.extra_idle_collect_check,
        ):
            apply_no_focus(chk)
            extra_layout.addWidget(chk)

        gem_note = QLabel(
            "Gem Safety: Paid Volunteer refresh (100 gems) and Idle Time Saving (50 gems) "
            "remain disabled by default.",
            extra_box,
        )
        gem_note.setObjectName("MutedHint")
        gem_note.setWordWrap(True)
        extra_layout.addWidget(gem_note)
        layout.addWidget(extra_box)

        daily_box, daily_layout = make_section_card("Daily Routine Sequencer", page)
        daily_grid = QGridLayout()
        daily_grid.setContentsMargins(0, 0, 0, 0)
        daily_grid.setHorizontalSpacing(12)
        daily_grid.setVerticalSpacing(4)
        daily_grid.setColumnStretch(0, 1)
        daily_grid.setColumnStretch(1, 1)

        self.daily_run_extracurricular = QCheckBox("1. Extracurricular Activities", daily_box)
        self.daily_run_idle = QCheckBox("2. Idle Mining Collect", daily_box)
        self.daily_run_sim = QCheckBox("3. Battle Simulation", daily_box)
        self.daily_run_exercises = QCheckBox("4. Exercises (Tactical)", daily_box)
        self.daily_run_main_quest = QCheckBox("5. Main Quest (Opt-in)", daily_box)
        self.daily_run_maze = QCheckBox("6. Maze Dive", daily_box)
        for row_i, col_i, chk in (
            (0, 0, self.daily_run_extracurricular),
            (1, 0, self.daily_run_idle),
            (2, 0, self.daily_run_sim),
            (0, 1, self.daily_run_exercises),
            (1, 1, self.daily_run_main_quest),
            (2, 1, self.daily_run_maze),
        ):
            apply_no_focus(chk)
            daily_grid.addWidget(chk, row_i, col_i)
        daily_layout.addLayout(daily_grid)
        layout.addWidget(daily_box)

        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(8)

        status_box, status_layout = make_section_card("MemoryDB Daily Status", page)
        self.main_status_lbl = QLabel(
            "Click Refresh Status to query live MemoryDB telemetry (/state).",
            status_box,
        )
        self.main_status_lbl.setWordWrap(True)
        self.main_status_lbl.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        self.refresh_main_status_btn = QPushButton("Refresh Status", status_box)
        self.refresh_main_status_btn.setObjectName("ActionSecondary")
        apply_no_focus(self.refresh_main_status_btn)
        self.refresh_main_status_btn.clicked.connect(self._refresh_main_status)
        status_layout.addWidget(self.main_status_lbl)
        status_layout.addStretch(1)
        status_layout.addWidget(self.refresh_main_status_btn)
        bottom_row.addWidget(status_box, 1)

        rdp_box, rdp_layout = make_section_card("Background Session (Local RDP)", page)
        host_row = QHBoxLayout()
        host_row.setSpacing(6)
        host_row.addWidget(QLabel("Target Host:", rdp_box))
        self.rdp_host_input = QLineEdit("127.0.0.1", rdp_box)
        self.rdp_host_input.setPlaceholderText("127.0.0.1 or Hyper-V VM IP")
        self.rdp_host_input.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        host_row.addWidget(self.rdp_host_input, 1)
        rdp_layout.addLayout(host_row)

        self.rdp_launch_btn = QPushButton("Setup && Launch Local RDP", rdp_box)
        self.rdp_launch_btn.setObjectName("ActionSecondary")
        apply_no_focus(self.rdp_launch_btn)
        self.rdp_launch_btn.clicked.connect(self.launch_local_rdp)
        rdp_layout.addWidget(self.rdp_launch_btn)

        rdp_note = QLabel(
            "Triggers standard Windows UAC to enable RDP, create MuvLuvBot, "
            "and open mstsc. Use a Hyper-V VM / 2nd PC IP to keep this desktop unlocked.",
            rdp_box,
        )
        rdp_note.setObjectName("MutedHint")
        rdp_note.setWordWrap(True)
        rdp_note.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        rdp_layout.addWidget(rdp_note)
        rdp_layout.addStretch(1)
        bottom_row.addWidget(rdp_box, 1)

        layout.addLayout(bottom_row)
        layout.addStretch(1)
        scroll.setWidget(page)
        return scroll

    @staticmethod
    def _format_main_status(state: dict | None) -> str:
        if not isinstance(state, dict):
            return "MemoryDB /state unavailable (ensure game + bridge plugin are running)."

        def _fmt(val: object, default: str = "-") -> str:
            return default if val is None else str(val)

        def _tower_label(key: object) -> str:
            ks = str(key)
            return _SIM_TOWER_LABELS.get(ks) or ks.replace("_", " ").title()

        lines: list[str] = []
        if state.get("memory_db_ready") is False:
            lines.append("MemoryDB not ready (waiting for game initialization).")

        extra = state.get("extracurricular")
        if isinstance(extra, dict):
            lines.append(
                "Extracurricular\n"
                f"  Done {_fmt(extra.get('done_count'))} · "
                f"Doing {_fmt(extra.get('doing_count'))} · "
                f"Open {_fmt(extra.get('unset_count'))}"
            )
        else:
            lines.append("Extracurricular\n  Unavailable")

        mining = state.get("mining")
        if isinstance(mining, dict):
            lines.append(
                "Idle Mining\n"
                f"  Lv.{_fmt(mining.get('current_level'))} · "
                f"Points {_fmt(mining.get('point'))}"
            )
        else:
            lines.append("Idle Mining\n  Unavailable")

        def _append_sim_parts(parts: list[str]) -> None:
            if not parts:
                lines.append("Simulation\n  Ready")
                return
            lines.append("Simulation")
            for idx in range(0, len(parts), 3):
                lines.append("  " + " · ".join(parts[idx : idx + 3]))

        sim = state.get("simulation")
        if isinstance(sim, dict):
            towers = sim.get("towers")
            attempts_left = sim.get("attempts_left")
            if isinstance(towers, dict):
                _append_sim_parts(
                    [
                        f"{_tower_label(tname)} {_fmt(tinfo.get('attempts_left'))}"
                        for tname, tinfo in towers.items()
                        if isinstance(tinfo, dict)
                    ]
                )
            elif isinstance(attempts_left, dict):
                _append_sim_parts(
                    [f"{_tower_label(k)} {_fmt(v)}" for k, v in attempts_left.items()]
                )
            else:
                lines.append("Simulation\n  Connected")
        else:
            lines.append("Simulation\n  Unavailable")

        ex = state.get("exercises")
        if isinstance(ex, dict):
            att = _fmt(ex.get("attempts_left"))
            limit = _fmt(ex.get("daily_try_limit"))
            best = ex.get("best_damage")
            if best is None:
                best_str = "-"
            elif isinstance(best, int) and not isinstance(best, bool):
                best_str = f"{best:,}"
            else:
                best_str = str(best)
            lines.append(f"Exercises\n  Attempts {att}/{limit} · Best {best_str}")
        else:
            lines.append("Exercises\n  Unavailable")

        mq = state.get("main_quest")
        if isinstance(mq, dict):
            mq_lines: list[str] = ["Main Quest"]
            for key, label in (("normal", "Normal"), ("hard", "Hard")):
                info = mq.get(key)
                if not isinstance(info, dict):
                    mq_lines.append(f"  {label}: Unavailable")
                    continue
                cleared = _fmt(info.get("cleared_sequence"))
                max_seq = _fmt(info.get("max_sequence"))
                if info.get("is_cleared_all"):
                    mq_lines.append(f"  {label}: Cleared ({cleared}/{max_seq})")
                else:
                    stage = _fmt(info.get("next_node_name"), f"Seq {_fmt(info.get('next_sequence'))}")
                    if info.get("playable"):
                        tag = "Playable"
                    elif info.get("next_node_kind") == "maze_gate":
                        tag = "Maze Gate"
                    elif info.get("is_locked_by_previous"):
                        tag = "Locked"
                    elif info.get("is_open") is False:
                        tag = "Closed"
                    else:
                        tag = "Unavailable"
                    mq_lines.append(f"  {label}: {stage} ({cleared}/{max_seq}) [{tag}]")
            lines.append("\n".join(mq_lines))
        else:
            lines.append("Main Quest\n  Unavailable")

        return "\n".join(lines)

    def _refresh_main_status(self, _checked: bool = False) -> None:
        self.refresh_main_status_btn.setEnabled(False)
        self.main_status_lbl.setText("Refreshing MemoryDB status...")
        bridge_url = self.cfg.window.bridge_url
        timeout_sec = min(1.0, float(self.cfg.window.bridge_timeout_sec))
        native_attach = bool(getattr(self.cfg.window, "native_attach", True))
        process_name = self.cfg.window.process_name
        delivery_mode = self.cfg.window.native_delivery_mode
        loader_dir = self.cfg.window.native_loader_dir

        def _fetch() -> None:
            state: dict | None = None
            if native_attach:
                attach_res = ensure_native_bridge_attached(
                    bridge_url=bridge_url,
                    process_name=process_name,
                    delivery_mode=delivery_mode,
                    loader_dir=loader_dir,
                )
                if not attach_res.already_attached:
                    level = "INFO" if attach_res.ok else "WARN"
                    try:
                        self.rdp_log_signal.emit(f"[{level}] [NativeBridge] {attach_res.message}")
                    except RuntimeError:
                        pass
            try:
                ctrl = DirectBridgeInputController(
                    cooldown_sec=0.0,
                    bridge_url=bridge_url,
                    timeout_sec=timeout_sec,
                )
                raw = ctrl.get_state()
                if isinstance(raw, dict):
                    state = raw
            except Exception:
                state = None
            summary = self._format_main_status(state)
            try:
                self.main_status_signal.emit(summary)
            except RuntimeError:
                pass

        t = threading.Thread(target=_fetch, daemon=True)
        self._status_refresh_thread = t
        t.start()

    def _on_main_status_updated(self, summary: str) -> None:
        self.main_status_lbl.setText(summary)
        self.refresh_main_status_btn.setEnabled(True)

    def _make_auto_formation_card(
        self, parent: QWidget, *, help_text: str | None = None
    ) -> tuple[QFrame, _NoWheelComboBox, QCheckBox, HelpBadge | None]:
        """Build the shared Auto Formation SectionCard for Simulation, Exercises, and Main Quest."""
        form_box, form_layout = make_section_card("Auto Formation", parent)
        form_row = QHBoxLayout()
        form_row.setSpacing(6)
        form_row.addWidget(QLabel("Before Deploy:", form_box))
        combo = _NoWheelComboBox(form_box)
        for label, key in (
            ("None (Keep Current)", "none"),
            ("Attack", "attack"),
            ("Defense", "defense"),
            ("Balance", "balance"),
        ):
            combo.addItem(label, userData=key)
        form_row.addWidget(combo, 1)
        badge: HelpBadge | None = None
        if help_text:
            badge = make_help_badge(help_text, form_box)
            form_row.addWidget(badge)
        form_layout.addLayout(form_row)
        equip_check = QCheckBox("Equip a Memory to each student (on Auto)", form_box)
        apply_no_focus(equip_check)
        form_layout.addWidget(equip_check)
        return form_box, combo, equip_check, badge

    def _build_main_quest_page(self) -> QScrollArea:
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        content = QWidget(scroll)
        content.setObjectName("ScrollContent")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(8)

        diff_box, diff_layout = make_section_card("Difficulty & Progression", content)
        mode_row = QHBoxLayout()
        mode_row.setSpacing(6)
        mode_row.addWidget(QLabel("Mode:", diff_box))
        self.mq_mode_combo = _NoWheelComboBox(diff_box)
        for key in VALID_MAIN_QUEST_MODES:
            self.mq_mode_combo.addItem(
                _MAIN_QUEST_MODE_LABELS.get(key, key), userData=key
            )
        mode_row.addWidget(self.mq_mode_combo, 1)
        self.mq_mode_help = make_help_badge(
            "Choose Normal, Hard, or sequential modes (Normal -> Hard / Hard -> Normal) "
            "that automatically switch when a difficulty is cleared, gated, or locked.",
            diff_box,
        )
        mode_row.addWidget(self.mq_mode_help)
        diff_layout.addLayout(mode_row)
        layout.addWidget(diff_box)

        policy_box, policy_layout = make_section_card(
            "Combat, Scenario & Defeat Policy", content
        )
        skip_combat_row = QHBoxLayout()
        skip_combat_row.setSpacing(6)
        self.mq_auto_skip_combat_check = QCheckBox("Auto-skip Combat", policy_box)
        apply_no_focus(self.mq_auto_skip_combat_check)
        self.mq_skip_combat_help = make_help_badge(
            "Automatically skips Main Quest battle waves during Combat (uses Direct Bridge bypass if enabled in Setting).",
            policy_box,
        )
        skip_combat_row.addWidget(self.mq_auto_skip_combat_check)
        skip_combat_row.addWidget(self.mq_skip_combat_help)
        skip_combat_row.addStretch(1)
        policy_layout.addLayout(skip_combat_row)

        skip_scen_row = QHBoxLayout()
        skip_scen_row.setSpacing(6)
        self.mq_auto_skip_scenario_check = QCheckBox(
            "Auto-skip Scenario & Choices", policy_box
        )
        apply_no_focus(self.mq_auto_skip_scenario_check)
        self.mq_skip_scenario_help = make_help_badge(
            "Opens Scenario Menu, toggles Skip ON once, clicks dialogue choices without toggling Skip off, and dismisses rewards.",
            policy_box,
        )
        skip_scen_row.addWidget(self.mq_auto_skip_scenario_check)
        skip_scen_row.addWidget(self.mq_skip_scenario_help)
        skip_scen_row.addStretch(1)
        policy_layout.addLayout(skip_scen_row)

        defeat_row = QHBoxLayout()
        defeat_row.setSpacing(6)
        defeat_row.addWidget(QLabel("Max Defeat Retries:", policy_box))
        self.mq_max_defeat_spin = QSpinBox(policy_box)
        self.mq_max_defeat_spin.setRange(0, 10)
        self.mq_max_defeat_spin.setFixedWidth(72)
        self.mq_defeat_help = make_help_badge(
            "Retries a defeated stage up to this count; once exceeded, exits to Home and switches to the next difficulty or stops.",
            policy_box,
        )
        defeat_row.addWidget(self.mq_max_defeat_spin)
        defeat_row.addWidget(self.mq_defeat_help)
        defeat_row.addStretch(1)
        policy_layout.addLayout(defeat_row)
        layout.addWidget(policy_box)

        (
            form_box,
            self.mq_auto_form_combo,
            self.mq_equip_memory_check,
            mq_form_badge,
        ) = self._make_auto_formation_card(
            content,
            help_text=(
                "Optionally runs Auto-Formation before clicking Deploy on QuestPreparation; "
                "empty squads always fall back to Balance."
            ),
        )
        assert mq_form_badge is not None
        self.mq_auto_form_help = mq_form_badge
        layout.addWidget(form_box)

        note = QLabel(
            "Note: Select this tab and press Start Main Quest to push campaign stages "
            "(also available as an opt-in phase on the Main tab).",
            content,
        )
        note.setObjectName("MutedHint")
        note.setWordWrap(True)
        note.setStyleSheet("font-style: italic;")
        layout.addWidget(note)
        layout.addStretch(1)

        scroll.setWidget(content)
        return scroll

    def _build_exercises_page(self) -> QScrollArea:
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        content = QWidget(scroll)
        content.setObjectName("ScrollContent")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(8)

        diff_box, diff_layout = make_section_card("Difficulty", content)
        diff_row = QHBoxLayout()
        diff_row.setSpacing(6)
        diff_row.addWidget(QLabel("Target Difficulty:", diff_box))
        self.ex_difficulty_combo = _NoWheelComboBox(diff_box)
        for key in VALID_EXERCISE_DIFFICULTIES:
            self.ex_difficulty_combo.addItem(
                _EXERCISE_DIFFICULTY_LABELS.get(key, key.title()), userData=key
            )
        diff_row.addWidget(self.ex_difficulty_combo, 1)
        diff_layout.addLayout(diff_row)
        layout.addWidget(diff_box)

        run_box, run_layout = make_section_card("Run & Defeat Policy", content)
        self.ex_auto_skip_check = QCheckBox("Auto Skip Combat", run_box)
        apply_no_focus(self.ex_auto_skip_check)
        self.ex_stop_zero_attempts_check = QCheckBox(
            "Stop cleanly when 0 daily attempts remain", run_box
        )
        apply_no_focus(self.ex_stop_zero_attempts_check)
        defeat_row = QHBoxLayout()
        defeat_row.setSpacing(6)
        defeat_row.addWidget(QLabel("Max Defeat Retries (0 = stop on 1st defeat):", run_box))
        self.ex_max_defeat_spin = QSpinBox(run_box)
        self.ex_max_defeat_spin.setRange(0, 20)
        self.ex_max_defeat_spin.setFixedWidth(72)
        defeat_row.addWidget(self.ex_max_defeat_spin)
        defeat_row.addStretch(1)
        run_layout.addWidget(self.ex_auto_skip_check)
        run_layout.addWidget(self.ex_stop_zero_attempts_check)
        run_layout.addLayout(defeat_row)
        layout.addWidget(run_box)

        form_box, self.ex_auto_form_combo, self.ex_equip_memory_check, _ = (
            self._make_auto_formation_card(content)
        )
        layout.addWidget(form_box)

        note = QLabel(
            "Note: Select this tab and press Start to run SchoolTacticalExercise "
            "(uses Direct Bridge / OCR and Dry Run settings).",
            content,
        )
        note.setObjectName("MutedHint")
        note.setWordWrap(True)
        note.setStyleSheet("font-style: italic;")
        layout.addWidget(note)
        layout.addStretch(1)

        scroll.setWidget(content)
        return scroll

    def _build_simulation_page(self) -> QScrollArea:
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        content = QWidget(scroll)
        content.setObjectName("ScrollContent")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(8)

        tower_box, tower_layout = make_section_card("Tower Selector", content)
        tower_row = QHBoxLayout()
        tower_row.setSpacing(6)
        tower_row.addWidget(QLabel("Target Tower:", tower_box))
        self.sim_tower_combo = _NoWheelComboBox(tower_box)
        for label, key in (
            ("All Attributes", "all_attributes"),
            ("Aggressive", "aggressive"),
            ("Smart", "smart"),
            ("Shy", "shy"),
            ("Cute", "cute"),
            ("Daily Towers -> All Attributes", "daily_then_all"),
        ):
            self.sim_tower_combo.addItem(label, userData=key)
        tower_row.addWidget(self.sim_tower_combo, 1)
        tower_layout.addLayout(tower_row)
        layout.addWidget(tower_box)

        run_box, run_layout = make_section_card("Run & Defeat Policy", content)
        self.sim_auto_run_check = QCheckBox(
            "Auto Run (advance stages continuously)", run_box
        )
        self.sim_auto_skip_check = QCheckBox("Auto Skip Combat", run_box)
        self.sim_stop_zero_attempts_check = QCheckBox(
            "Stop cleanly when 0 daily attempts remain", run_box
        )
        for chk in (
            self.sim_auto_run_check,
            self.sim_auto_skip_check,
            self.sim_stop_zero_attempts_check,
        ):
            apply_no_focus(chk)
            run_layout.addWidget(chk)
        defeat_row = QHBoxLayout()
        defeat_row.setSpacing(6)
        defeat_row.addWidget(QLabel("Max Defeat Retries (0 = stop on 1st defeat):", run_box))
        self.sim_max_defeat_spin = QSpinBox(run_box)
        self.sim_max_defeat_spin.setRange(0, 20)
        self.sim_max_defeat_spin.setFixedWidth(72)
        defeat_row.addWidget(self.sim_max_defeat_spin)
        defeat_row.addStretch(1)
        run_layout.addLayout(defeat_row)
        layout.addWidget(run_box)

        form_box, self.sim_auto_form_combo, self.sim_equip_memory_check, _ = (
            self._make_auto_formation_card(content)
        )
        layout.addWidget(form_box)

        note = QLabel(
            "Note: Select this tab and press Start to run Battle Simulation "
            "(uses Combat Auto Skip and Dry Run settings).",
            content,
        )
        note.setObjectName("MutedHint")
        note.setWordWrap(True)
        note.setStyleSheet("font-style: italic;")
        layout.addWidget(note)
        layout.addStretch(1)

        scroll.setWidget(content)
        return scroll

    def launch_local_rdp(self) -> None:
        script_path = _find_rdp_script_path()
        if script_path is None:
            QMessageBox.warning(
                self,
                "RDP Script Not Found",
                "Could not locate scripts/setup_local_rdp.ps1.",
            )
            return
        host = self.rdp_host_input.text().strip() or "127.0.0.1"
        rdp_log = (self.log_dir / "rdp_setup.log").resolve()
        rdp_log.parent.mkdir(parents=True, exist_ok=True)
        if rdp_log.exists():
            rdp_log.unlink()

        def _ps_quote(value: str) -> str:
            return "'" + value.replace("'", "''") + "'"

        inner_ps = (
            f"& {_ps_quote(str(script_path.resolve()))} "
            f"-TargetHost {_ps_quote(host)} "
            f"-LogPath {_ps_quote(str(rdp_log))} "
            f"-EnableLocalRdp -CreateUser -Launch"
        )
        encoded = base64.b64encode(inner_ps.encode("utf-16le")).decode("ascii")
        outer_cmd = (
            "Start-Process powershell -Verb RunAs -Wait "
            f"-ArgumentList '-NoProfile','-ExecutionPolicy','Bypass','-EncodedCommand','{encoded}'"
        )
        self.append_log(f"[INFO] [RDP] Requesting UAC elevation for host={host} (log: {rdp_log})")
        try:
            proc = subprocess.Popen(["powershell", "-NoProfile", "-Command", outer_cmd])
            # Poll rdp_setup.log in a lightweight daemon thread if this is a real Popen object.
            if hasattr(proc, "wait"):
                def _watch() -> None:
                    proc.wait()
                    if rdp_log.is_file():
                        for line in rdp_log.read_text(encoding="utf-8", errors="replace").splitlines():
                            if line.startswith("[RDP"):
                                self.rdp_log_signal.emit(line)
                    else:
                        self.rdp_log_signal.emit(
                            "[INFO] [RDP] Elevated window closed without log (UAC cancelled or closed)."
                        )

                threading.Thread(target=_watch, daemon=True).start()
        except OSError as exc:
            QMessageBox.warning(self, "Local RDP Launch Failed", str(exc))

    def _build_coming_soon_page(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        lbl = QLabel("Coming Soon....", page)
        lbl.setObjectName("MutedHint")
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setStyleSheet("font-style: italic; font-size: 13px;")
        layout.addWidget(lbl)
        return page

    def _build_setting_page(self) -> QScrollArea:
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        page = QWidget(scroll)
        page.setObjectName("ScrollContent")
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(8)

        cfg_box, cfg_layout = make_section_card("Configuration", page)

        cfg_layout.addWidget(QLabel("Config File:", cfg_box))
        self.setting_config_path_lbl = QLabel(str(self.config_path), cfg_box)
        self.setting_config_path_lbl.setObjectName("MonoStat")
        self.setting_config_path_lbl.setWordWrap(True)
        self.setting_config_path_lbl.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        cfg_layout.addWidget(self.setting_config_path_lbl)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self.setting_save_btn = QPushButton("Save", cfg_box)
        self.setting_save_btn.setObjectName("ActionSecondary")
        apply_no_focus(self.setting_save_btn)
        self.setting_save_btn.clicked.connect(self.save_current_config)
        self.setting_load_btn = QPushButton("Load", cfg_box)
        self.setting_load_btn.setObjectName("ActionSecondary")
        apply_no_focus(self.setting_load_btn)
        self.setting_load_btn.clicked.connect(self.load_saved_config)
        self.setting_reset_btn = QPushButton("Reset", cfg_box)
        self.setting_reset_btn.setObjectName("ActionSecondary")
        apply_no_focus(self.setting_reset_btn)
        self.setting_reset_btn.clicked.connect(self.reset_default_config)
        btn_row.addWidget(self.setting_save_btn)
        btn_row.addWidget(self.setting_load_btn)
        btn_row.addWidget(self.setting_reset_btn)
        cfg_layout.addLayout(btn_row)

        note = QLabel(
            "Save writes current GUI settings to disk. "
            "Load reloads the saved file. "
            "Reset restores default settings.",
            cfg_box,
        )
        note.setObjectName("MutedHint")
        note.setWordWrap(True)
        cfg_layout.addWidget(note)

        exec_row = QHBoxLayout()
        exec_row.setSpacing(6)
        exec_row.addWidget(QLabel("Execution Mode:", cfg_box))
        self.execution_mode_combo = _NoWheelComboBox(cfg_box)
        self.execution_mode_combo.addItem("Foreground", "foreground")
        self.execution_mode_combo.addItem("Semi-Background", "semi_background")
        self.execution_mode_combo.addItem("Semi-Background 2", "semi_background_2")
        self.execution_mode_combo.addItem("Direct Bridge", "direct_bridge")
        exec_idx = self.execution_mode_combo.findData(self.cfg.window.execution_mode)
        self.execution_mode_combo.setCurrentIndex(max(0, exec_idx))
        self.execution_mode_combo.currentIndexChanged.connect(self._update_bridge_options_enabled)
        exec_row.addWidget(self.execution_mode_combo, 1)
        cfg_layout.addLayout(exec_row)
        layout.addWidget(cfg_box)

        self.bridge_options_box, battle_layout = make_section_card("Direct Bridge Options", page)
        battle_box = self.bridge_options_box

        self.bridge_bypass_skip_check = QCheckBox("Bypass Animation", battle_box)
        apply_no_focus(self.bridge_bypass_skip_check)
        self.bridge_bypass_skip_check.setChecked(bool(self.cfg.window.bypass_skip_lock))
        self.bridge_bypass_skip_check.toggled.connect(self._on_manual_speed_settings_changed)
        battle_layout.addWidget(self.bridge_bypass_skip_check)

        spd_row = QHBoxLayout()
        spd_row.setSpacing(6)
        spd_row.addWidget(QLabel("Global Speed Modifier (1.0x - 10.0x):", battle_box))
        spd_row.addStretch(1)
        self.bridge_time_scale_spin = QDoubleSpinBox(battle_box)
        self.bridge_time_scale_spin.setRange(MIN_TIME_SCALE, MAX_TIME_SCALE)
        self.bridge_time_scale_spin.setSingleStep(0.1)
        self.bridge_time_scale_spin.setFixedWidth(84)
        self.bridge_time_scale_spin.setToolTip(
            "Global Unity Time.timeScale (1.0x–10.0x). 2x–4x is generally smooth; "
            "5x–10x is experimental and may cause animation or transition stutter."
        )
        self.bridge_time_scale_spin.setValue(
            max(MIN_TIME_SCALE, min(MAX_TIME_SCALE, float(self.cfg.window.battle_time_scale)))
        )
        self.bridge_time_scale_spin.valueChanged.connect(self._on_manual_speed_settings_changed)
        spd_row.addWidget(self.bridge_time_scale_spin)
        battle_layout.addLayout(spd_row)

        manual_speed_row = QHBoxLayout()
        manual_speed_row.setSpacing(6)
        self.bridge_manual_speed_btn = QPushButton("Manual Play Speed-Up: OFF", battle_box)
        self.bridge_manual_speed_btn.setCheckable(True)
        self.bridge_manual_speed_btn.setObjectName("ActionSecondary")
        apply_no_focus(self.bridge_manual_speed_btn)
        self.bridge_manual_speed_btn.toggled.connect(self._manual_speed_toggled)
        manual_speed_row.addWidget(self.bridge_manual_speed_btn, 1)

        self.bridge_manual_speed_help = make_help_badge(
            "Applies Global Speed Modifier (and Bypass Animation if checked) immediately "
            "to the running game via Direct Bridge so you can play manually at higher "
            "speed without running automation. Resets to 1.0x when toggled off or when "
            "closing the app.",
            battle_box,
        )
        manual_speed_row.addWidget(self.bridge_manual_speed_help)
        battle_layout.addLayout(manual_speed_row)

        int_row = QHBoxLayout()
        int_row.setSpacing(6)
        int_row.addWidget(QLabel("Min Battle Interval (s):", battle_box))
        int_row.addStretch(1)
        self.bridge_min_interval_spin = QDoubleSpinBox(battle_box)
        self.bridge_min_interval_spin.setRange(0.0, 30.0)
        self.bridge_min_interval_spin.setSingleStep(0.5)
        self.bridge_min_interval_spin.setFixedWidth(84)
        self.bridge_min_interval_spin.setValue(max(0.0, float(self.cfg.window.min_battle_interval_sec)))
        int_row.addWidget(self.bridge_min_interval_spin)
        battle_layout.addLayout(int_row)

        self.bridge_toggle_noa_btn = QPushButton("Toggle NoaDebugger Overlay", battle_box)
        self.bridge_toggle_noa_btn.setObjectName("ActionSecondary")
        apply_no_focus(self.bridge_toggle_noa_btn)
        self.bridge_toggle_noa_btn.clicked.connect(self._toggle_noa_debugger_clicked)
        battle_layout.addWidget(self.bridge_toggle_noa_btn)

        self.gacha_history_btn = QPushButton("Pull History...", battle_box)
        self.gacha_history_btn.setObjectName("ActionSecondary")
        apply_no_focus(self.gacha_history_btn)
        self.gacha_history_btn.clicked.connect(self._open_gacha_history_dialog)
        battle_layout.addWidget(self.gacha_history_btn)

        native_row = QHBoxLayout()
        native_row.setSpacing(6)
        self.bridge_attach_native_btn = QPushButton("Attach Native Bridge", battle_box)
        self.bridge_attach_native_btn.setObjectName("ActionSecondary")
        apply_no_focus(self.bridge_attach_native_btn)
        self.bridge_attach_native_btn.clicked.connect(self._attach_native_bridge_clicked)
        native_row.addWidget(self.bridge_attach_native_btn, 1)

        self.bridge_native_help_badge = make_help_badge(
            "Attaches MuvLuvNative.dll to the running game on demand via RhinesseLoader "
            "— zero BepInEx and zero files created or modified in the game directory.",
            battle_box,
        )
        native_row.addWidget(self.bridge_native_help_badge)

        self.bridge_detach_native_btn = QPushButton("Detach Native Bridge", battle_box)
        self.bridge_detach_native_btn.setObjectName("ActionSecondary")
        apply_no_focus(self.bridge_detach_native_btn)
        self.bridge_detach_native_btn.clicked.connect(self._detach_native_bridge_clicked)
        native_row.addWidget(self.bridge_detach_native_btn, 1)
        battle_layout.addLayout(native_row)

        plugin_row = QHBoxLayout()
        plugin_row.setSpacing(6)
        self.bridge_uninstall_plugin_btn = QPushButton("Clean Legacy BepInEx...", battle_box)
        self.bridge_uninstall_plugin_btn.setObjectName("ActionSecondary")
        apply_no_focus(self.bridge_uninstall_plugin_btn)
        self.bridge_uninstall_plugin_btn.clicked.connect(self._uninstall_bridge_plugin_clicked)
        plugin_row.addWidget(self.bridge_uninstall_plugin_btn, 1)
        battle_layout.addLayout(plugin_row)

        layout.addWidget(battle_box)
        self._update_bridge_options_enabled()
        layout.addStretch(1)
        scroll.setWidget(page)
        return scroll

    def _update_bridge_options_enabled(self) -> None:
        is_bridge = str(self.execution_mode_combo.currentData() or "") == "direct_bridge"
        if not is_bridge and self._manual_speed_active:
            self._apply_manual_speed_to_bridge(enabled=False, show_error_dialog=False)
            self._set_manual_speed_ui_state(False)
        self.bridge_options_box.setEnabled(True)
        for widget in (
            self.bridge_bypass_skip_check,
            self.bridge_time_scale_spin,
            self.bridge_manual_speed_btn,
            self.bridge_min_interval_spin,
            self.bridge_toggle_noa_btn,
        ):
            widget.setEnabled(is_bridge)
        self.bridge_attach_native_btn.setEnabled(True)
        self.bridge_detach_native_btn.setEnabled(True)
        self.bridge_uninstall_plugin_btn.setEnabled(True)
        self.gacha_history_btn.setEnabled(True)

    def _build_team_solver_page(self) -> QScrollArea:
        from muvluv_assist.data.master_db import load_master_db
        from muvluv_assist.solver.roster import RosterEntry, character_display_name, load_roster

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        content = QWidget(scroll)
        content.setObjectName("ScrollContent")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(8)

        self._solver_roster: dict[int, RosterEntry] = {}
        self._solver_roster_path = self.config_path.parent / "roster.yaml"
        self._solver_rows: list[tuple[int, int, str, QWidget, QCheckBox, QSpinBox, _NoWheelComboBox]] = []

        self.solver_status_lbl = QLabel("", content)
        self.solver_status_lbl.setObjectName("MutedHint")
        self.solver_status_lbl.setWordWrap(True)
        layout.addWidget(self.solver_status_lbl)

        if self._solver_db is not None:
            try:
                self._solver_roster = load_roster(self._solver_roster_path, self._solver_db)
                self.solver_status_lbl.setText(
                    f"MasterDB loaded ({len(self._solver_db.tables.get('CharacterMaster', []))} units)."
                )
            except Exception as exc:
                self.solver_status_lbl.setText(f"Offline MasterDB unavailable: {exc}")
        else:
            self.solver_status_lbl.setText(f"Offline MasterDB unavailable: {self._solver_db_error}")

        # --- My Roster ---
        roster_box, r_layout = make_section_card("My Roster", content)
        filter_row = QHBoxLayout()
        filter_row.setSpacing(6)
        self.solver_search_input = QLineEdit(roster_box)
        self.solver_search_input.setPlaceholderText("Search unit...")
        self.solver_search_input.textChanged.connect(self._filter_solver_roster)
        self.solver_attr_filter = _NoWheelComboBox(roster_box)
        for attr_id, attr_name in ((0, "All"), (1, "Aggressive"), (2, "Smart"), (3, "Shy"), (4, "Cute"), (5, "Comical"), (6, "Clever")):
            self.solver_attr_filter.addItem(attr_name, attr_id)
        self.solver_attr_filter.currentIndexChanged.connect(self._filter_solver_roster)
        filter_row.addWidget(self.solver_search_input, 1)
        filter_row.addWidget(self.solver_attr_filter)
        r_layout.addLayout(filter_row)

        helper_row = QHBoxLayout()
        helper_row.setSpacing(6)
        self.solver_bulk_lv_spin = QSpinBox(roster_box)
        self.solver_bulk_lv_spin.setRange(1, 300)
        self.solver_bulk_lv_spin.setValue(100)
        self.solver_bulk_lv_spin.setFixedWidth(56)
        self.solver_bulk_lv_btn = QPushButton("Set Owned Level", roster_box)
        self.solver_bulk_lv_btn.setObjectName("ActionSecondary")
        apply_no_focus(self.solver_bulk_lv_btn)
        self.solver_bulk_lv_btn.clicked.connect(self._apply_bulk_owned_level)
        self.solver_save_roster_btn = QPushButton("Save Roster", roster_box)
        self.solver_save_roster_btn.setObjectName("ActionSecondary")
        apply_no_focus(self.solver_save_roster_btn)
        self.solver_save_roster_btn.clicked.connect(self._save_solver_roster)
        self.solver_sync_roster_btn = QPushButton("Sync Roster from Game", roster_box)
        self.solver_sync_roster_btn.setObjectName("ActionSecondary")
        apply_no_focus(self.solver_sync_roster_btn)
        self.solver_sync_roster_btn.clicked.connect(self._sync_roster_from_game)
        helper_row.addWidget(self.solver_bulk_lv_spin)
        helper_row.addWidget(self.solver_bulk_lv_btn)
        helper_row.addStretch(1)
        helper_row.addWidget(self.solver_sync_roster_btn)
        helper_row.addWidget(self.solver_save_roster_btn)
        r_layout.addLayout(helper_row)

        roster_scroll = QScrollArea(roster_box)
        roster_scroll.setWidgetResizable(True)
        roster_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        roster_scroll.setFrameShape(QFrame.Shape.NoFrame)
        roster_scroll.setMinimumHeight(170)
        roster_inner = QWidget(roster_scroll)
        roster_inner.setObjectName("ScrollContent")
        roster_list_layout = QVBoxLayout(roster_inner)
        roster_list_layout.setContentsMargins(2, 2, 2, 2)
        roster_list_layout.setSpacing(3)

        if self._solver_db is not None:
            base_by_id = self._solver_db.by_id("CharacterBaseMaster")
            rarities = self._solver_db.enums.get("CharacterRarities", {}).get("values", {"R": 1, "SR": 3, "SSR": 5, "UR": 7, "LR": 9})
            for crow in self._solver_db.tables.get("CharacterMaster", []):
                cid = int(crow["Id"])
                attr = int(crow.get("Attribute") or 0)
                disp = character_display_name(crow, base_by_id)
                entry = self._solver_roster.get(cid, RosterEntry(character_id=cid))

                row_w = QWidget(roster_inner)
                row_l = QHBoxLayout(row_w)
                row_l.setContentsMargins(2, 1, 2, 1)
                row_l.setSpacing(4)
                chk = QCheckBox(disp, row_w)
                chk.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
                apply_no_focus(chk)
                chk.setChecked(entry.owned)
                lv_lbl = QLabel("Lv", row_w)
                lv_lbl.setObjectName("MutedHint")
                lv_spin = QSpinBox(row_w)
                lv_spin.setRange(1, 300)
                lv_spin.setValue(entry.level)
                lv_spin.setFixedWidth(56)
                rar_cb = _NoWheelComboBox(row_w)
                rar_cb.setFixedWidth(64)
                for rname, rval in rarities.items():
                    if int(rval) > 0:
                        rar_cb.addItem(str(rname).upper(), int(rval))
                ridx = rar_cb.findData(entry.rarity)
                rar_cb.setCurrentIndex(max(0, ridx))
                row_l.addWidget(chk, 1)
                row_l.addWidget(lv_lbl)
                row_l.addWidget(lv_spin)
                row_l.addWidget(rar_cb)
                roster_list_layout.addWidget(row_w)
                self._solver_rows.append((cid, attr, disp.lower(), row_w, chk, lv_spin, rar_cb))
        roster_list_layout.addStretch(1)
        roster_scroll.setWidget(roster_inner)
        r_layout.addWidget(roster_scroll)
        layout.addWidget(roster_box)

        # --- Target Stage ---
        stage_box, s_layout = make_section_card("Target Stage", content)
        s_row = QHBoxLayout()
        s_row.setSpacing(6)
        self.solver_tower_combo = _NoWheelComboBox(stage_box)
        for attr_id, attr_name in ((0, "All Simulation"), (1, "Aggressive"), (2, "Smart"), (3, "Shy"), (4, "Cute"), (5, "Comical"), (6, "Clever")):
            self.solver_tower_combo.addItem(attr_name, attr_id)
        self.solver_stage_spin = QSpinBox(stage_box)
        self.solver_stage_spin.setRange(1, 500)
        self.solver_stage_spin.setValue(1)
        self.solver_stage_spin.setFixedWidth(64)
        self.solver_inspect_btn = QPushButton("Inspect Stage", stage_box)
        self.solver_inspect_btn.setObjectName("ActionSecondary")
        apply_no_focus(self.solver_inspect_btn)
        self.solver_inspect_btn.clicked.connect(self._inspect_solver_stage)
        s_row.addWidget(self.solver_tower_combo, 1)
        s_row.addWidget(QLabel("Stage #:", stage_box))
        s_row.addWidget(self.solver_stage_spin)
        s_row.addWidget(self.solver_inspect_btn)
        s_layout.addLayout(s_row)
        self.solver_stage_summary = QLabel("Select a stage and click Inspect Stage.", stage_box)
        self.solver_stage_summary.setWordWrap(True)
        self.solver_stage_summary.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred
        )
        s_layout.addWidget(self.solver_stage_summary)
        layout.addWidget(stage_box)

        # --- Solver ---
        solve_box, sv_layout = make_section_card("Counter-Team Solver", content)
        ctrl_row = QHBoxLayout()
        ctrl_row.setSpacing(6)
        self.solver_owned_only_check = QCheckBox("Owned Only", solve_box)
        apply_no_focus(self.solver_owned_only_check)
        self.solver_owned_only_check.setChecked(True)
        self.solver_solve_btn = QPushButton("Solve Best Team", solve_box)
        self.solver_solve_btn.setObjectName("ActionPrimary")
        apply_no_focus(self.solver_solve_btn)
        self.solver_solve_btn.clicked.connect(self._run_team_solver)
        ctrl_row.addWidget(self.solver_owned_only_check)
        ctrl_row.addStretch(1)
        ctrl_row.addWidget(self.solver_solve_btn)
        sv_layout.addLayout(ctrl_row)

        self.solver_results_container = QWidget(solve_box)
        self.solver_results_layout = QVBoxLayout(self.solver_results_container)
        self.solver_results_layout.setContentsMargins(0, 0, 0, 0)
        self.solver_results_layout.setSpacing(6)
        self.solver_results_lbl = QLabel("Click Solve Best Team to view recommendations.", self.solver_results_container)
        self.solver_results_lbl.setWordWrap(True)
        self.solver_results_layout.addWidget(self.solver_results_lbl)
        sv_layout.addWidget(self.solver_results_container)
        layout.addWidget(solve_box)

        layout.addStretch(1)
        scroll.setWidget(content)
        return scroll

    def _filter_solver_roster(self) -> None:
        q = self.solver_search_input.text().strip().lower()
        attr_filter = int(self.solver_attr_filter.currentData() or 0)
        for _cid, attr, disp_lower, row_w, _chk, _lv, _rar in self._solver_rows:
            match_q = not q or q in disp_lower
            match_a = attr_filter == 0 or attr == attr_filter
            row_w.setVisible(match_q and match_a)

    def _apply_bulk_owned_level(self) -> None:
        lv = int(self.solver_bulk_lv_spin.value())
        for _cid, _attr, _disp, _w, chk, lv_spin, _rar in self._solver_rows:
            if chk.isChecked():
                lv_spin.setValue(lv)

    def _sync_solver_roster_from_ui(self) -> None:
        from muvluv_assist.solver.roster import RosterEntry

        for cid, _attr, _disp, _w, chk, lv_spin, rar_cb in self._solver_rows:
            self._solver_roster[cid] = RosterEntry(
                character_id=cid,
                owned=chk.isChecked(),
                level=int(lv_spin.value()),
                rarity=int(rar_cb.currentData() or 1),
            )

    def _save_solver_roster(self) -> None:
        from muvluv_assist.solver.roster import save_roster

        self._sync_solver_roster_from_ui()
        save_roster(self._solver_roster, self._solver_roster_path)
        self.append_log(f"[INFO] Saved roster to {self._solver_roster_path}")

    def _open_gacha_history_dialog(self) -> None:
        history_path = self._solver_roster_path.parent / "gacha_history.json"
        dlg = GachaHistoryDialog(
            history_path,
            bridge_url=self.cfg.window.bridge_url,
            bridge_timeout_sec=self.cfg.window.bridge_timeout_sec,
            native_attach=bool(getattr(self.cfg.window, "native_attach", True)),
            process_name=self.cfg.window.process_name,
            delivery_mode=self.cfg.window.native_delivery_mode,
            loader_dir=self.cfg.window.native_loader_dir,
            parent=self,
            on_log=self.append_log,
        )
        dlg.exec()

    def _sync_roster_from_game(self) -> None:
        from muvluv_assist.solver.account_sync import (
            format_account_summary,
            parse_account_snapshot,
            save_account_snapshot,
        )
        from muvluv_assist.solver.roster import sync_roster_from_bridge

        if getattr(self.cfg.window, "native_attach", True):
            attach_res = ensure_native_bridge_attached(
                bridge_url=self.cfg.window.bridge_url,
                process_name=self.cfg.window.process_name,
                delivery_mode=self.cfg.window.native_delivery_mode,
                loader_dir=self.cfg.window.native_loader_dir,
            )
            level = "INFO" if attach_res.ok else "WARN"
            self.append_log(f"[{level}] [NativeBridge] {attach_res.message}")

        ctrl = DirectBridgeInputController(
            cooldown_sec=0.0,
            bridge_url=self.cfg.window.bridge_url,
            timeout_sec=self.cfg.window.bridge_timeout_sec,
        )
        account_payload = ctrl.get_account_snapshot() if hasattr(ctrl, "get_account_snapshot") else None
        snapshot = None
        if isinstance(account_payload, dict) and account_payload.get("ok"):
            snapshot = parse_account_snapshot(account_payload)
            chars = snapshot.characters
        else:
            info = ctrl.get_roster_info() if hasattr(ctrl, "get_roster_info") else None
            if info is None:
                chars = ctrl.get_roster()
                if chars is None:
                    QMessageBox.warning(
                        self,
                        "Sync Roster Failed",
                        f"Direct Bridge is not reachable at {self.cfg.window.bridge_url}/account.",
                    )
                    return
            else:
                chars = info.get("characters")
                if not isinstance(chars, list) or len(chars) == 0:
                    msg = (
                        f"Connected to Direct Bridge, but 0 units were returned "
                        f"(memory_db_ready={info.get('memory_db_ready')}, "
                        f"table_count={info.get('table_count')}, "
                        f"debug={info.get('debug') or info.get('error')})."
                    )
                    self.append_log(f"[WARN] {msg}")
                    QMessageBox.information(self, "Sync Roster", msg)
                    return

        count = sync_roster_from_bridge(self._solver_roster, chars, self._solver_roster_path)
        for cid, _attr, _disp, _w, chk, lv_spin, rar_cb in self._solver_rows:
            e = self._solver_roster.get(cid)
            if e is not None:
                chk.setChecked(e.owned)
                lv_spin.setValue(e.level)
                ridx = rar_cb.findData(e.rarity)
                rar_cb.setCurrentIndex(max(0, ridx))

        if snapshot is not None:
            snap_path = self._solver_roster_path.parent / "account_snapshot.json"
            save_account_snapshot(snapshot, snap_path)
            summary = format_account_summary(snapshot)
            if snapshot.gacha_rolls:
                from muvluv_assist.solver.gacha_history import (
                    load_gacha_history,
                    save_gacha_history,
                )

                hist_path = self._solver_roster_path.parent / "gacha_history.json"
                hist_store = load_gacha_history(hist_path)
                added, total = hist_store.merge_rolls(snapshot.gacha_rolls)
                save_gacha_history(hist_store, hist_path)
                if added > 0:
                    summary = f"{summary} | +{added} gacha roll(s) archived ({total} total)"
            self.append_log(f"[INFO] Full account synced ({summary})")
        else:
            self.append_log(f"[INFO] Synced {count} owned units from MemoryDB")

    def _inspect_solver_stage(self) -> None:
        from muvluv_assist.solver.analyzer import analyze_simulation_stage

        if self._solver_db is None:
            self.solver_stage_summary.setText("MasterDB not loaded.")
            return
        try:
            tower_attr = int(self.solver_tower_combo.currentData() or 0)
            stage_num = int(self.solver_stage_spin.value())
            report = analyze_simulation_stage(self._solver_db, tower_attr or None, stage_num)
            lines = [f"{report.stage_label} (Avg SPD: {report.avg_enemy_spd:.0f})"]
            for idx, s in enumerate(report.slots):
                pos = "Front" if idx < 3 else "Back"
                if s is None:
                    lines.append(f"  {pos} {(idx % 3) + 1}: [Empty]")
                else:
                    boss_tag = " [BOSS]" if s.is_boss else ""
                    threats = f" | {', '.join(s.threat_tags)}" if s.threat_tags else ""
                    lines.append(f"  {pos} {(idx % 3) + 1}: {s.name} ({s.attribute_name}/{s.role_name}){boss_tag}{threats}")
            self.solver_stage_summary.setText("\n".join(lines))
        except Exception as exc:
            self.solver_stage_summary.setText(f"Stage lookup failed: {exc}")

    def _run_team_solver(self) -> None:
        from muvluv_assist.solver.analyzer import analyze_simulation_stage
        from muvluv_assist.solver.matcher import recommend_teams

        if self._solver_db is None:
            self.solver_results_lbl.setText("MasterDB not loaded.")
            return
        self._sync_solver_roster_from_ui()
        try:
            tower_attr = int(self.solver_tower_combo.currentData() or 0)
            stage_num = int(self.solver_stage_spin.value())
            report = analyze_simulation_stage(self._solver_db, tower_attr or None, stage_num)
            recs = recommend_teams(
                self._solver_db,
                self._solver_roster,
                report,
                include_unowned=not self.solver_owned_only_check.isChecked(),
                top_k=3,
            )
            _clear_layout(self.solver_results_layout)

            for rank, rec in enumerate(recs, start=1):
                card = QFrame(self.solver_results_container)
                card.setStyleSheet(
                    "QFrame { background: rgba(234, 247, 251, 210); border: 1px solid #9fd0e6; border-radius: 4px; }"
                )
                c_layout = QVBoxLayout(card)
                c_layout.setContentsMargins(8, 6, 8, 6)
                c_layout.setSpacing(4)

                bonuses = ", ".join(rec.party_bonuses) if rec.party_bonuses else "None"
                hdr = QLabel(f"#{rank} (Score {rec.score}) | {rec.counters_summary} | Bonuses: {bonuses}", card)
                hdr.setWordWrap(True)
                hdr.setStyleSheet("font-weight: 600; color: #0e2438; border: none; background: transparent;")
                c_layout.addWidget(hdr)

                grid = QGridLayout()
                grid.setSpacing(4)
                for idx in range(6):
                    row_i = 0 if idx < 3 else 1
                    col_i = idx % 3
                    pos_lbl = f"F{col_i + 1}" if idx < 3 else f"B{col_i + 1}"
                    uname = rec.slots[idx].name if rec.slots[idx] else "—"
                    pill = QLabel(f"{pos_lbl}: {uname}", card)
                    pill.setWordWrap(True)
                    pill.setStyleSheet(
                        "background: rgba(255, 255, 255, 210); border: 1px solid #bce0f0; "
                        "border-radius: 3px; padding: 3px 6px; color: #15283a;"
                    )
                    grid.addWidget(pill, row_i, col_i)
                c_layout.addLayout(grid)

                if rec.warnings:
                    w_lbl = QLabel(f"Warning: {' '.join(rec.warnings)}", card)
                    w_lbl.setWordWrap(True)
                    w_lbl.setStyleSheet("color: #b45309; border: none; background: transparent;")
                    c_layout.addWidget(w_lbl)

                self.solver_results_layout.addWidget(card)
        except Exception as exc:
            err_lbl = QLabel(f"Solver failed: {exc}", self.solver_results_container)
            err_lbl.setWordWrap(True)
            self.solver_results_layout.addWidget(err_lbl)

    def _build_maze_dive_page(self) -> QScrollArea:
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        content = QWidget(scroll)
        content.setObjectName("ScrollContent")
        layout = QVBoxLayout(content)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(8)

        # Row 1: Area & Combat
        area_box, area_layout = make_section_card("Area", content)
        area_start_row = QHBoxLayout()
        area_start_row.setSpacing(6)
        area_start_row.addWidget(QLabel("Start:", area_box))
        self.start_area_input = QLineEdit(area_box)
        self.start_area_input.setPlaceholderText("Auto")
        self.start_area_input.setToolTip("Auto (or enter area number...)")
        self.start_area_input.setFixedWidth(58)
        self.start_area_input.setValidator(QIntValidator(1, 999, self.start_area_input))
        area_start_row.addWidget(self.start_area_input)
        area_start_row.addStretch(1)
        area_layout.addLayout(area_start_row)

        area_mode_row = QHBoxLayout()
        area_mode_row.setSpacing(6)
        area_mode_row.addWidget(QLabel("Mode:", area_box))
        self.area_mode_current = QRadioButton("Current", area_box)
        self.area_mode_fixed = QRadioButton("Fixed", area_box)
        self.area_mode_progression = QRadioButton("Progression", area_box)
        self.area_mode_group = QButtonGroup(area_box)
        for rb in (self.area_mode_current, self.area_mode_fixed, self.area_mode_progression):
            apply_no_focus(rb)
            self.area_mode_group.addButton(rb)
            area_mode_row.addWidget(rb)
        area_mode_row.addStretch(1)
        area_layout.addLayout(area_mode_row)
        area_layout.addStretch(1)

        combat_box, combat_layout = make_section_card("Combat", content)
        self.auto_skip_check = QCheckBox("Auto Skip", combat_box)
        apply_no_focus(self.auto_skip_check)
        combat_layout.addWidget(self.auto_skip_check)

        defeat_row = QHBoxLayout()
        defeat_row.setSpacing(6)
        defeat_row.addWidget(QLabel("On Defeat:", combat_box))
        self.defeat_retry_radio = QRadioButton("Retry", combat_box)
        self.defeat_stop_radio = QRadioButton("Stop", combat_box)
        self.defeat_group = QButtonGroup(combat_box)
        for rb in (self.defeat_retry_radio, self.defeat_stop_radio):
            apply_no_focus(rb)
            self.defeat_group.addButton(rb)
            defeat_row.addWidget(rb)
        defeat_row.addStretch(1)
        combat_layout.addLayout(defeat_row)
        combat_layout.addStretch(1)

        row1 = QHBoxLayout()
        row1.setSpacing(8)
        row1.addWidget(area_box, 13)
        row1.addWidget(combat_box, 10)
        layout.addLayout(row1)

        # Row 2: Relic & Route
        relic_box, relic_layout = make_section_card("Relic", content)
        relic_box.setFixedHeight(_RELIC_ROUTE_CARD_HEIGHT)
        self.relic_editor = PriorityListEditor([], relic_box, removable=True)
        self.relic_editor.list_widget.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Expanding,
        )
        relic_layout.addWidget(self.relic_editor, 1)

        relic_add_row = QHBoxLayout()
        relic_add_row.setSpacing(4)
        self.relic_search_combo = _NoWheelComboBox(relic_box)
        self.relic_search_combo.setEditable(True)
        self.relic_search_combo.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.relic_search_combo.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.relic_search_combo.setMinimumContentsLength(10)
        self.relic_search_combo.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Fixed,
        )
        if self.relic_search_combo.lineEdit() is not None:
            self.relic_search_combo.lineEdit().setPlaceholderText("Search & add relic...")
            self.relic_search_combo.lineEdit().returnPressed.connect(self._add_selected_relic)
        completer = QCompleter(self.relic_search_combo.model(), self.relic_search_combo)
        completer.setFilterMode(Qt.MatchFlag.MatchContains)
        completer.setCaseSensitivity(Qt.CaseSensitivity.CaseInsensitive)
        self.relic_search_combo.setCompleter(completer)

        self.relic_add_btn = QPushButton("+", relic_box)
        self.relic_add_btn.setObjectName("CompactToolBtn")
        self.relic_add_btn.setFixedSize(24, 24)
        apply_no_focus(self.relic_add_btn)
        self.relic_add_btn.clicked.connect(self._add_selected_relic)
        relic_add_row.addWidget(self.relic_search_combo, 1)
        relic_add_row.addWidget(self.relic_add_btn)
        relic_layout.addLayout(relic_add_row)

        self.relic_auto_fill_btn = QPushButton("Auto-Fill Smart Relic Priority", relic_box)
        self.relic_auto_fill_btn.setObjectName("ActionSecondary")
        apply_no_focus(self.relic_auto_fill_btn)
        self.relic_auto_fill_btn.setToolTip("Rank relics from offline MasterDB by rarity & combat value.")
        self.relic_auto_fill_btn.clicked.connect(self._auto_fill_smart_relics)
        relic_layout.addWidget(self.relic_auto_fill_btn)
        self._populate_relic_picker()

        route_box, route_layout = make_section_card("Route", content)
        route_box.setFixedHeight(_RELIC_ROUTE_CARD_HEIGHT)
        self.route_editor = PriorityListEditor([], route_box)
        self.route_editor.list_widget.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Expanding,
        )
        route_layout.addWidget(self.route_editor, 1)
        self.route_smart_risk_check = QCheckBox("Smart Risk Routing (avoid lethal fights)", route_box)
        apply_no_focus(self.route_smart_risk_check)
        self.route_smart_risk_check.setToolTip(
            "Uses live squad HP, KO count, and relics to avoid Risky/lethal battles when injured."
        )
        route_layout.addWidget(self.route_smart_risk_check)
        give_up_row = QHBoxLayout()
        give_up_row.setSpacing(6)
        give_up_row.addWidget(QLabel("Auto Give Up:", route_box))
        self.auto_give_up_spin = QSpinBox(route_box)
        self.auto_give_up_spin.setRange(0, 20)
        self.auto_give_up_spin.setSpecialValueText("Off")
        self.auto_give_up_spin.setSuffix(" battle(s)")
        self.auto_give_up_spin.setFixedWidth(96)
        self.auto_give_up_help = make_help_badge(
            "Automatically Suspend/Give Up the Maze Dive run on the next Route Selection "
            "after winning N battles (0 = disabled; set to 1 to farm Tsumiya Core on high areas "
            "after the first fight).",
            route_box,
        )
        give_up_row.addWidget(self.auto_give_up_spin)
        give_up_row.addWidget(self.auto_give_up_help)
        give_up_row.addStretch(1)
        route_layout.addLayout(give_up_row)

        row2 = QHBoxLayout()
        row2.setSpacing(8)
        row2.addWidget(relic_box, 1)
        row2.addWidget(route_box, 1)
        layout.addLayout(row2)

        # Row 3: Tune Up
        tune_box, tune_layout = make_section_card("Tune Up", content)

        status_strip = QHBoxLayout()
        status_strip.setSpacing(4)
        lv_prefix = QLabel("Lv:", tune_box)
        lv_prefix.setObjectName("MutedHint")
        self.tuneup_area_lbl = QLabel("-", tune_box)
        self.tuneup_area_lbl.setObjectName("MonoStat")
        node_prefix = QLabel("| Node:", tune_box)
        node_prefix.setObjectName("MutedHint")
        self.tuneup_node_lbl = QLabel("-", tune_box)
        self.tuneup_node_lbl.setObjectName("MonoStat")
        runs_prefix = QLabel("| Runs:", tune_box)
        runs_prefix.setObjectName("MutedHint")
        self.tuneup_runs_lbl = QLabel("0", tune_box)
        self.tuneup_runs_lbl.setObjectName("MonoStat")

        self.tuneup_tracker_check = QCheckBox("Use Persistent Tracker", tune_box)
        apply_no_focus(self.tuneup_tracker_check)
        self.tuneup_reset_tracker_btn = QPushButton("Reset Tracker", tune_box)
        self.tuneup_reset_tracker_btn.setObjectName("ActionSecondary")
        apply_no_focus(self.tuneup_reset_tracker_btn)
        self.tuneup_reset_tracker_btn.clicked.connect(self._reset_tuneup_tracker)

        status_strip.addWidget(lv_prefix)
        status_strip.addWidget(self.tuneup_area_lbl)
        status_strip.addWidget(node_prefix)
        status_strip.addWidget(self.tuneup_node_lbl)
        status_strip.addWidget(runs_prefix)
        status_strip.addWidget(self.tuneup_runs_lbl)
        status_strip.addStretch(1)
        status_strip.addWidget(self.tuneup_tracker_check)
        status_strip.addWidget(self.tuneup_reset_tracker_btn)
        tune_layout.addLayout(status_strip)

        self._tuneup_item_modes: dict[tuple[str, str, str], str] = {}
        self._active_tuneup_tab: str = "Daily"
        self._active_tuneup_subtab: str = "Skill Report I"

        tab_row = QHBoxLayout()
        tab_row.setSpacing(6)
        self.tuneup_tab_group = QButtonGroup(self)
        self.tuneup_tab_group.setExclusive(True)
        self.tuneup_tab_buttons: dict[str, QPushButton] = {}
        for tab_name in ("Daily", "Mining", "Artifacts", "Type Gear"):
            t_btn = QPushButton(tab_name, tune_box)
            t_btn.setObjectName("TuneUpTabBtn")
            t_btn.setCheckable(True)
            apply_no_focus(t_btn)
            t_btn.clicked.connect(lambda _c=False, t=tab_name: self._on_tuneup_tab_selected(t))
            self.tuneup_tab_group.addButton(t_btn)
            self.tuneup_tab_buttons[tab_name] = t_btn
            tab_row.addWidget(t_btn)
        tune_layout.addLayout(tab_row)

        self.tuneup_subtab_col = QWidget(tune_box)
        self.tuneup_subtab_layout = QHBoxLayout(self.tuneup_subtab_col)
        self.tuneup_subtab_layout.setContentsMargins(0, 0, 0, 0)
        self.tuneup_subtab_layout.setSpacing(4)
        self.tuneup_subtab_group = QButtonGroup(self)
        self.tuneup_subtab_group.setExclusive(True)
        self.tuneup_subtab_buttons: dict[str, QPushButton] = {}
        tune_layout.addWidget(self.tuneup_subtab_col)

        self.tuneup_items_panel = QFrame(tune_box)
        self.tuneup_items_panel.setFrameShape(QFrame.Shape.NoFrame)
        self.tuneup_items_panel.setStyleSheet("background: transparent; border: none;")
        self.tuneup_items_layout = QVBoxLayout(self.tuneup_items_panel)
        self.tuneup_items_layout.setContentsMargins(0, 2, 0, 0)
        self.tuneup_items_layout.setSpacing(4)
        tune_layout.addWidget(self.tuneup_items_panel)

        self.tuneup_tab_buttons["Daily"].setChecked(True)
        self._on_tuneup_tab_selected("Daily")

        layout.addWidget(tune_box)
        layout.addStretch(1)
        scroll.setWidget(content)
        return scroll

    def _build_log_panel(self) -> QFrame:
        panel = QFrame(self)
        panel.setObjectName("LogPanel")
        panel.setFixedWidth(LOG_WIDTH)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(6)

        hdr = QLabel("LOG", panel)
        hdr.setObjectName("LogHeader")
        hdr.setFixedHeight(16)
        layout.addWidget(hdr)

        self.status_label = QLabel("IDLE | Ready", panel)
        self.status_label.setObjectName("PanelStatus")
        self.status_label.setWordWrap(True)
        self.status_label.setSizePolicy(
            QSizePolicy.Policy.Ignored,
            QSizePolicy.Policy.Minimum,
        )
        layout.addWidget(self.status_label)

        self.log_output = QPlainTextEdit(panel)
        self.log_output.setObjectName("LogText")
        self.log_output.setReadOnly(True)
        self.log_output.setMaximumBlockCount(2000)
        self.log_output.viewport().setAutoFillBackground(False)
        self.log_output.viewport().setStyleSheet("background: transparent;")
        layout.addWidget(self.log_output, 1)

        self.dry_run_check = QCheckBox("Dry Run (no clicks)", panel)
        apply_no_focus(self.dry_run_check)
        layout.addWidget(self.dry_run_check)

        start_row = QHBoxLayout()
        start_row.setContentsMargins(0, 0, 0, 0)
        start_row.setSpacing(6)
        self.start_btn = QPushButton("Start", panel)
        self.start_btn.setObjectName("ActionPrimary")
        apply_no_focus(self.start_btn)
        self.start_btn.clicked.connect(self.start_runner)
        self.start_help_badge = make_help_badge(_TAB_START_HELP["Main"], panel)
        start_row.addWidget(self.start_btn, 1)
        start_row.addWidget(self.start_help_badge)
        layout.addLayout(start_row)

        btn_row1 = QHBoxLayout()
        btn_row1.setContentsMargins(0, 0, 0, 0)
        btn_row1.setSpacing(6)
        self.pause_btn = QPushButton("Pause (F8)", panel)
        self.pause_btn.setObjectName("ActionSecondary")
        apply_no_focus(self.pause_btn)
        self.pause_btn.setEnabled(False)
        self.pause_btn.clicked.connect(self.toggle_pause)

        self.stop_btn = QPushButton("Stop (F9)", panel)
        self.stop_btn.setObjectName("ActionDanger")
        apply_no_focus(self.stop_btn)
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(self.stop_runner)

        btn_row1.addWidget(self.pause_btn, 1)
        btn_row1.addWidget(self.stop_btn, 1)
        layout.addLayout(btn_row1)

        return panel

    def _on_nav_clicked(self, idx: int) -> None:
        self.stack.setCurrentIndex(idx)
        self._update_start_button_for_tab(idx)

    def _update_start_button_for_tab(self, idx: int) -> None:
        running = self._worker is not None and self._worker.isRunning()
        tab_name = _NAV_TABS[idx] if 0 <= idx < len(_NAV_TABS) else ""
        label = _TAB_START_LABELS.get(tab_name)
        if label is not None:
            self.start_btn.setText(label)
            self.start_btn.setToolTip("")
            self.start_btn.setEnabled(not running)
            self.start_help_badge.set_help_text(
                _TAB_START_HELP.get(tab_name, f"Starts {tab_name}.")
            )
        else:
            self.start_btn.setText("Start")
            placeholder_tip = (
                "Switch to Main, Main Quest, Maze Dive, Simulation, or Exercises to start"
            )
            self.start_btn.setToolTip(placeholder_tip)
            self.start_btn.setEnabled(False)
            self.start_help_badge.set_help_text(placeholder_tip)

    def _reset_tuneup_tracker(self) -> None:
        TuneUpTracker.load(Path(self.cfg.tune_up.tracker_path)).reset()
        self._refresh_tuneup_items()
        self.append_log("[INFO] Tune-up tracker reset")

    def _populate_relic_picker(self) -> None:
        import re

        self.relic_search_combo.clear()
        db = getattr(self, "_solver_db", None)
        relics: dict[str, str] = {}
        if db is not None:
            for row in db.tables.get("MazeRelicMaster", []):
                names_val = row.get("Names")
                name = ""
                if isinstance(names_val, dict):
                    for v in names_val.values():
                        s = str(v or "").strip()
                        if s:
                            name = s
                            break
                if not name:
                    name = str(row.get("Name") or "").strip()
                if not name or name in relics:
                    continue

                raw_desc = ""
                descs_val = row.get("Descriptions")
                if isinstance(descs_val, dict):
                    def _rarity_key(k: object) -> tuple[int, str]:
                        ks = str(k)
                        return (int(ks) if ks.isdigit() else -1, ks)

                    for k in sorted(descs_val.keys(), key=_rarity_key, reverse=True):
                        s = str(descs_val[k] or "").strip()
                        if s:
                            raw_desc = s
                            break
                if not raw_desc:
                    raw_desc = str(row.get("Description") or row.get("Descriptions") or "")
                clean_desc = re.sub(r"<[^>]+>", "", raw_desc).strip()
                relics[name] = clean_desc

        if relics:
            for name in sorted(relics):
                idx = self.relic_search_combo.count()
                self.relic_search_combo.addItem(name)
                if relics[name]:
                    self.relic_search_combo.setItemData(idx, relics[name], Qt.ItemDataRole.ToolTipRole)
        else:
            for name in sorted(_ALL_RELICS):
                self.relic_search_combo.addItem(name)
        self.relic_search_combo.setCurrentIndex(-1)
        self.relic_search_combo.clearEditText()

    def _add_selected_relic(self) -> None:
        name = self.relic_search_combo.currentText().strip()
        if not name:
            return
        idx = self.relic_search_combo.findText(name)
        tooltip = ""
        if idx >= 0:
            tooltip = str(self.relic_search_combo.itemData(idx, Qt.ItemDataRole.ToolTipRole) or "")
        self.relic_editor.add_item(name, checked=True, tooltip=tooltip)
        self.relic_search_combo.setCurrentIndex(-1)
        self.relic_search_combo.clearEditText()

    def _auto_fill_smart_relics(self) -> None:
        from muvluv_assist.maze.advisor import recommend_relic_priority

        db = getattr(self, "_solver_db", None)
        if db is None:
            try:
                from muvluv_assist.data.master_db import load_master_db

                db = load_master_db()
                self._solver_db = db
            except Exception as exc:
                self.append_log(f"[WARN] Could not load MasterDB for smart relics: {exc}")
                return
        recs = recommend_relic_priority(db, strategy="balanced", limit=25)
        if not recs:
            self.append_log("[WARN] No relics found in MasterDB.")
            return
        self.relic_editor.set_items(
            [(r.name, True) for r in recs],
            tooltips={r.name: f"[Score {r.score:.0f}] {r.description}" for r in recs},
        )
        self.append_log(f"[INFO] Auto-filled top {len(recs)} smart relics from MasterDB")

    def _on_tuneup_tab_selected(self, tab_name: str) -> None:
        self._active_tuneup_tab = tab_name

        def _detach_subtab_btn(widget: QWidget) -> None:
            if isinstance(widget, QPushButton):
                self.tuneup_subtab_group.removeButton(widget)

        _clear_layout(self.tuneup_subtab_layout, before_detach=_detach_subtab_btn)
        self.tuneup_subtab_buttons.clear()

        subtabs = _SUBTABS_BY_TAB.get(tab_name, ())
        if not subtabs:
            self.tuneup_subtab_col.setVisible(False)
            self._active_tuneup_subtab = ""
        else:
            self.tuneup_subtab_col.setVisible(True)
            for idx, sub in enumerate(subtabs):
                s_btn = QPushButton(sub, self.tuneup_subtab_col)
                s_btn.setObjectName("TuneUpSubTabBtn")
                s_btn.setCheckable(True)
                apply_no_focus(s_btn)
                s_btn.clicked.connect(lambda _c=False, s=sub: self._on_tuneup_subtab_selected(s))
                self.tuneup_subtab_group.addButton(s_btn)
                self.tuneup_subtab_buttons[sub] = s_btn
                self.tuneup_subtab_layout.addWidget(s_btn)
                if idx == 0:
                    s_btn.setChecked(True)
                    self._active_tuneup_subtab = sub
            self.tuneup_subtab_layout.addStretch(1)
        self._refresh_tuneup_items()

    def _on_tuneup_subtab_selected(self, sub_name: str) -> None:
        self._active_tuneup_subtab = sub_name
        self._refresh_tuneup_items()

    def _refresh_tuneup_items(self) -> None:
        _clear_layout(self.tuneup_items_layout)

        tab = self._active_tuneup_tab
        sub = self._active_tuneup_subtab
        tracker = (
            TuneUpTracker.load(Path(self.cfg.tune_up.tracker_path))
            if self.cfg.tune_up.use_tracker
            else None
        )
        items = _TUNEUP_ITEMS_BY_TAB_SUBTAB.get((tab, sub), ())
        for name in items:
            row = QHBoxLayout()
            row.setSpacing(6)
            badge = ""
            if tracker is not None:
                prog = tracker.items.get(f"{tab}|{sub}|{name}")
                if prog is not None:
                    if prog.is_maxed:
                        badge = " [LvMAX]"
                    elif prog.current_lv is not None and prog.max_lv is not None:
                        badge = f" [Lv{prog.current_lv}/{prog.max_lv}]"
            label_text = f"{name}{badge}"
            lbl = QLabel(label_text, self.tuneup_items_panel)
            lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
            lbl.setToolTip(label_text)
            combo = _NoWheelComboBox(self.tuneup_items_panel)
            combo.addItems(["Single", "Multiple", "Max", "Skip"])
            current_mode = self._tuneup_item_modes.get((tab, sub, name), "Max")
            combo.setCurrentText(current_mode)
            combo.setFixedWidth(92)
            combo.currentTextChanged.connect(
                lambda val, k=(tab, sub, name): self._tuneup_item_modes.__setitem__(k, val)
            )
            row.addWidget(lbl, 1)
            row.addWidget(combo)
            self.tuneup_items_layout.addLayout(row)
        self.tuneup_items_layout.addStretch(1)

    def _on_panel_updated(self, text: str) -> None:
        self.status_label.setText(text)
        m_run = re.search(r"Run #(\d+)", text)
        m_area = re.search(r"Area (\d+|\?\?\?)", text)
        m_node = re.search(r"Node ([^\s|]+)", text)
        if m_run:
            self.tuneup_runs_lbl.setText(m_run.group(1))
        if m_area and m_area.group(1) != "???":
            self.tuneup_area_lbl.setText(m_area.group(1))
        if m_node and m_node.group(1) != "?/?":
            self.tuneup_node_lbl.setText(m_node.group(1))

    def load_from_config(self, cfg: AppConfig) -> None:
        self.start_area_input.setText(
            str(cfg.start_area.target_area) if cfg.start_area.target_area > 0 else ""
        )
        if cfg.start_area.mode == "fixed":
            self.area_mode_fixed.setChecked(True)
        elif cfg.start_area.mode == "progression":
            self.area_mode_progression.setChecked(True)
        else:
            self.area_mode_current.setChecked(True)

        self.auto_skip_check.setChecked(bool(cfg.combat.auto_skip))
        if cfg.combat.on_defeat == "stop":
            self.defeat_stop_radio.setChecked(True)
        else:
            self.defeat_retry_radio.setChecked(True)

        relic_items: list[tuple[str, bool]] = [(name, True) for name in cfg.relic_priority]
        for fallback in _ALL_RELICS:
            if fallback not in cfg.relic_priority:
                relic_items.append((fallback, False))
        self.relic_editor.set_items(relic_items)

        route_items: list[tuple[str, bool]] = []
        seen_keys: set[str] = set()
        for key in cfg.route.priority:
            seen_keys.add(key)
            route_items.append((_ROUTE_LABELS.get(key, key), True))
        for key, label in _ROUTE_LABELS.items():
            if key not in seen_keys:
                route_items.append((label, False))
        self.route_editor.set_items(route_items)
        self.route_smart_risk_check.setChecked(bool(cfg.route.smart_risk_routing))
        self.auto_give_up_spin.setValue(max(0, int(cfg.route.auto_give_up_after_battles)))

        self.tuneup_tracker_check.setChecked(bool(cfg.tune_up.use_tracker))
        self._tuneup_item_modes.clear()
        mode_label_map = {"single": "Single", "multiple": "Multiple", "maximal": "Max"}
        default_label = mode_label_map.get(cfg.tune_up.spend_mode, "Max")
        for rule in cfg.tune_up.priority_queue:
            sub = rule.sub_tab or _infer_sub_tab(rule.tab, rule.item, None) or ""
            if rule.target_mode == "skip":
                val = "Skip"
            elif rule.spend_mode:
                val = mode_label_map.get(rule.spend_mode, default_label)
            else:
                val = default_label
            self._tuneup_item_modes[(rule.tab, sub, rule.item)] = val
        self._refresh_tuneup_items()

        self.dry_run_check.setChecked(bool(cfg.window.dry_run))
        exec_idx = self.execution_mode_combo.findData(cfg.window.execution_mode)
        self.execution_mode_combo.setCurrentIndex(max(0, exec_idx))
        self._loading_config = True
        try:
            self.bridge_bypass_skip_check.setChecked(bool(cfg.window.bypass_skip_lock))
            self.bridge_time_scale_spin.setValue(
                max(MIN_TIME_SCALE, min(MAX_TIME_SCALE, float(cfg.window.battle_time_scale)))
            )
        finally:
            self._loading_config = False
        if self._manual_speed_active:
            self._on_manual_speed_settings_changed()
        self.bridge_min_interval_spin.setValue(max(0.0, float(cfg.window.min_battle_interval_sec)))

        tower_idx = self.sim_tower_combo.findData(cfg.simulation.tower)
        self.sim_tower_combo.setCurrentIndex(max(0, tower_idx))
        self.sim_auto_run_check.setChecked(bool(cfg.simulation.auto_run))
        self.sim_auto_skip_check.setChecked(bool(cfg.simulation.auto_skip))
        self.sim_stop_zero_attempts_check.setChecked(bool(cfg.simulation.stop_on_zero_attempts))
        self.sim_max_defeat_spin.setValue(int(cfg.simulation.max_defeat_retries))
        form_idx = self.sim_auto_form_combo.findData(cfg.simulation.auto_formation)
        self.sim_auto_form_combo.setCurrentIndex(max(0, form_idx))
        self.sim_equip_memory_check.setChecked(bool(cfg.simulation.equip_memory))

        self.extra_collect_all_check.setChecked(bool(cfg.extracurricular.collect_all))
        self.extra_do_all_check.setChecked(bool(cfg.extracurricular.do_all))
        self.extra_idle_collect_check.setChecked(bool(cfg.extracurricular.idle_mining_collect))

        self.daily_run_extracurricular.setChecked(bool(cfg.daily.run_extracurricular))
        self.daily_run_idle.setChecked(bool(cfg.daily.run_idle_mining))
        self.daily_run_sim.setChecked(bool(cfg.daily.run_simulation))
        self.daily_run_exercises.setChecked(bool(cfg.daily.run_exercises))
        self.daily_run_main_quest.setChecked(bool(cfg.daily.run_main_quest))
        self.daily_run_maze.setChecked(bool(cfg.daily.run_maze_dive))

        mq_mode_idx = self.mq_mode_combo.findData(cfg.main_quest.mode)
        self.mq_mode_combo.setCurrentIndex(max(0, mq_mode_idx))
        self.mq_auto_skip_combat_check.setChecked(bool(cfg.main_quest.auto_skip_combat))
        self.mq_auto_skip_scenario_check.setChecked(bool(cfg.main_quest.auto_skip_scenario))
        self.mq_max_defeat_spin.setValue(int(cfg.main_quest.max_defeat_retries))
        mq_form_idx = self.mq_auto_form_combo.findData(cfg.main_quest.auto_formation)
        self.mq_auto_form_combo.setCurrentIndex(max(0, mq_form_idx))
        self.mq_equip_memory_check.setChecked(bool(cfg.main_quest.equip_memory))

        diff_idx = self.ex_difficulty_combo.findData(cfg.exercises.difficulty)
        self.ex_difficulty_combo.setCurrentIndex(max(0, diff_idx))
        self.ex_auto_skip_check.setChecked(bool(cfg.exercises.auto_skip))
        self.ex_stop_zero_attempts_check.setChecked(bool(cfg.exercises.stop_on_zero_attempts))
        self.ex_max_defeat_spin.setValue(int(cfg.exercises.max_defeat_retries))
        ex_form_idx = self.ex_auto_form_combo.findData(cfg.exercises.auto_formation)
        self.ex_auto_form_combo.setCurrentIndex(max(0, ex_form_idx))
        self.ex_equip_memory_check.setChecked(bool(cfg.exercises.equip_memory))

    def to_config(self) -> AppConfig:
        cfg = deepcopy(self.cfg)
        raw_area = self.start_area_input.text().strip()
        if self.area_mode_progression.isChecked():
            area_mode = "progression"
            target_area = int(raw_area) if raw_area.isdigit() and int(raw_area) >= 1 else 0
        elif self.area_mode_fixed.isChecked():
            area_mode = "fixed"
            target_area = int(raw_area) if raw_area.isdigit() and int(raw_area) >= 1 else 1
        else:
            area_mode = "current"
            target_area = int(raw_area) if raw_area.isdigit() and int(raw_area) >= 1 else 1

        on_defeat = "stop" if self.defeat_stop_radio.isChecked() else "retry"
        selected_relics = self.relic_editor.checked_labels() or list(cfg.relic_priority)

        selected_route_labels = self.route_editor.checked_labels()
        selected_routes = [_ROUTE_KEYS.get(lbl, lbl) for lbl in selected_route_labels]
        if not selected_routes:
            selected_routes = list(cfg.route.priority)

        queue: list[TuneUpRule] = []
        label_to_spend = {"Single": "single", "Multiple": "multiple", "Max": "maximal"}
        for tab in ("Daily", "Mining", "Artifacts", "Type Gear"):
            subtabs = _SUBTABS_BY_TAB.get(tab, ())
            sub_iter = subtabs if subtabs else ("",)
            for sub in sub_iter:
                for item in _TUNEUP_ITEMS_BY_TAB_SUBTAB.get((tab, sub), ()):
                    sel = self._tuneup_item_modes.get((tab, sub, item), "Max")
                    if sel == "Skip":
                        queue.append(
                            TuneUpRule(
                                tab=tab,
                                item=item,
                                sub_tab=sub or None,
                                target_mode="skip",
                            )
                        )
                    else:
                        queue.append(
                            TuneUpRule(
                                tab=tab,
                                item=item,
                                sub_tab=sub or None,
                                spend_mode=label_to_spend.get(sel, "maximal"),
                                target_mode="max",
                            )
                        )

        return replace(
            cfg,
            window=replace(
                cfg.window,
                dry_run=self.dry_run_check.isChecked(),
                execution_mode=str(self.execution_mode_combo.currentData() or "semi_background"),
                bypass_skip_lock=self.bridge_bypass_skip_check.isChecked(),
                battle_time_scale=float(self.bridge_time_scale_spin.value()),
                min_battle_interval_sec=float(self.bridge_min_interval_spin.value()),
            ),
            start_area=replace(cfg.start_area, mode=area_mode, target_area=target_area),
            combat=replace(
                cfg.combat,
                auto_skip=self.auto_skip_check.isChecked(),
                on_defeat=on_defeat,
            ),
            relic_priority=selected_relics,
            route=replace(
                cfg.route,
                priority=selected_routes,
                smart_risk_routing=self.route_smart_risk_check.isChecked(),
                auto_give_up_after_battles=int(self.auto_give_up_spin.value()),
            ),
            tune_up=replace(
                cfg.tune_up,
                use_tracker=self.tuneup_tracker_check.isChecked(),
                priority_queue=queue,
            ),
            simulation=replace(
                cfg.simulation,
                tower=str(self.sim_tower_combo.currentData() or "all_attributes"),
                auto_run=self.sim_auto_run_check.isChecked(),
                auto_skip=self.sim_auto_skip_check.isChecked(),
                max_defeat_retries=int(self.sim_max_defeat_spin.value()),
                auto_formation=str(self.sim_auto_form_combo.currentData() or "none"),
                equip_memory=self.sim_equip_memory_check.isChecked(),
                stop_on_zero_attempts=self.sim_stop_zero_attempts_check.isChecked(),
            ),
            extracurricular=replace(
                cfg.extracurricular,
                collect_all=self.extra_collect_all_check.isChecked(),
                do_all=self.extra_do_all_check.isChecked(),
                idle_mining_collect=self.extra_idle_collect_check.isChecked(),
            ),
            exercises=replace(
                cfg.exercises,
                difficulty=str(self.ex_difficulty_combo.currentData() or "highest"),
                auto_skip=self.ex_auto_skip_check.isChecked(),
                stop_on_zero_attempts=self.ex_stop_zero_attempts_check.isChecked(),
                max_defeat_retries=int(self.ex_max_defeat_spin.value()),
                auto_formation=str(self.ex_auto_form_combo.currentData() or "none"),
                equip_memory=self.ex_equip_memory_check.isChecked(),
            ),
            main_quest=replace(
                cfg.main_quest,
                mode=str(self.mq_mode_combo.currentData() or "normal"),
                auto_skip_combat=self.mq_auto_skip_combat_check.isChecked(),
                auto_skip_scenario=self.mq_auto_skip_scenario_check.isChecked(),
                max_defeat_retries=int(self.mq_max_defeat_spin.value()),
                auto_formation=str(self.mq_auto_form_combo.currentData() or "none"),
                equip_memory=self.mq_equip_memory_check.isChecked(),
            ),
            daily=replace(
                cfg.daily,
                run_extracurricular=self.daily_run_extracurricular.isChecked(),
                run_idle_mining=self.daily_run_idle.isChecked(),
                run_simulation=self.daily_run_sim.isChecked(),
                run_exercises=self.daily_run_exercises.isChecked(),
                run_main_quest=self.daily_run_main_quest.isChecked(),
                run_maze_dive=self.daily_run_maze.isChecked(),
            ),
        )

    def append_log(self, line: str) -> None:
        self.log_output.appendPlainText(line)

    def _set_manual_speed_ui_state(self, active: bool, speed: float | None = None) -> None:
        self._manual_speed_active = bool(active)
        eff_speed = float(self.bridge_time_scale_spin.value()) if speed is None else float(speed)
        self.bridge_manual_speed_btn.blockSignals(True)
        try:
            self.bridge_manual_speed_btn.setChecked(self._manual_speed_active)
            self.bridge_manual_speed_btn.setText(
                f"Manual Play Speed-Up: ON ({eff_speed:.1f}x)"
                if self._manual_speed_active
                else "Manual Play Speed-Up: OFF"
            )
        finally:
            self.bridge_manual_speed_btn.blockSignals(False)

    def _apply_manual_speed_to_bridge(self, *, enabled: bool, show_error_dialog: bool = True) -> bool:
        if enabled:
            target_bypass = self.bridge_bypass_skip_check.isChecked()
            target_scale = float(self.bridge_time_scale_spin.value())
        else:
            target_bypass = False
            target_scale = 1.0
        try:
            if enabled and getattr(self.cfg.window, "native_attach", True):
                attach_res = ensure_native_bridge_attached(
                    bridge_url=self.cfg.window.bridge_url,
                    process_name=self.cfg.window.process_name,
                    delivery_mode=self.cfg.window.native_delivery_mode,
                    loader_dir=self.cfg.window.native_loader_dir,
                )
                level = "INFO" if attach_res.ok else "WARN"
                attach_msg = f"[NativeBridge] {attach_res.message}"
                self.append_log(f"[{level}] {attach_msg}")
                self._log_bridge_event(level, attach_msg)
            ctrl = DirectBridgeInputController(
                cooldown_sec=0.0,
                bridge_url=self.cfg.window.bridge_url,
                timeout_sec=self.cfg.window.bridge_timeout_sec,
            )
            ctrl.apply_battle_config(target_bypass, target_scale)
            if enabled:
                msg = (
                    f"[ManualSpeed] Enabled (speed={target_scale:.1f}x, "
                    f"bypass_animation={target_bypass})"
                )
                self.append_log(f"[INFO] {msg}")
                self._log_bridge_event("INFO", msg)
                if target_scale <= 1.0 and not target_bypass:
                    hint = (
                        "[ManualSpeed] Global Speed Modifier is 1.0x — raise it above 1.0x "
                        "or check Bypass Animation to speed up manual play"
                    )
                    self.append_log(f"[INFO] {hint}")
                    self._log_bridge_event("INFO", hint)
            else:
                msg = "[ManualSpeed] Disabled (reset speed=1.0x, bypass_animation=False)"
                self.append_log(f"[INFO] {msg}")
                self._log_bridge_event("INFO", msg)
            return True
        except Exception as exc:
            err_msg = f"[ManualSpeed] {exc}"
            self.append_log(f"[WARN] {err_msg}")
            self._log_bridge_event("WARN", err_msg)
            if show_error_dialog:
                QMessageBox.warning(self, "Manual Play Speed-Up", str(exc))
            return False

    def _manual_speed_toggled(self, checked: bool) -> None:
        if checked:
            if self._apply_manual_speed_to_bridge(enabled=True, show_error_dialog=True):
                self._set_manual_speed_ui_state(True, float(self.bridge_time_scale_spin.value()))
            else:
                self._set_manual_speed_ui_state(False)
        else:
            self._apply_manual_speed_to_bridge(enabled=False, show_error_dialog=False)
            self._set_manual_speed_ui_state(False)

    def _on_manual_speed_settings_changed(self, *_args: object) -> None:
        if self._loading_config or not self._manual_speed_active:
            return
        speed = float(self.bridge_time_scale_spin.value())
        self._apply_manual_speed_to_bridge(enabled=True, show_error_dialog=False)
        self._set_manual_speed_ui_state(True, speed)

    def _toggle_noa_debugger_clicked(self) -> None:
        try:
            if getattr(self.cfg.window, "native_attach", True):
                attach_res = ensure_native_bridge_attached(
                    bridge_url=self.cfg.window.bridge_url,
                    process_name=self.cfg.window.process_name,
                    delivery_mode=self.cfg.window.native_delivery_mode,
                    loader_dir=self.cfg.window.native_loader_dir,
                )
                level = "INFO" if attach_res.ok else "WARN"
                self.append_log(f"[{level}] [NativeBridge] {attach_res.message}")
            ctrl = DirectBridgeInputController(
                cooldown_sec=0.0,
                bridge_url=self.cfg.window.bridge_url,
                timeout_sec=self.cfg.window.bridge_timeout_sec,
            )
            res = ctrl.toggle_noa_debugger()
            self.append_log(f"[INFO] NoaDebugger visible={res.get('noa_debugger_visible')}")
        except Exception as exc:
            QMessageBox.warning(self, "Direct Bridge", str(exc))

    def _log_bridge_event(self, level: str, msg: str) -> None:
        bridge_logger = AssistLogger(self.log_dir)
        try:
            upper = level.upper()
            if upper in ("WARN", "WARNING"):
                bridge_logger.warning(msg)
            elif upper == "ERROR":
                bridge_logger.error(msg)
            else:
                bridge_logger.status(msg)
        finally:
            bridge_logger.close()

    def _attach_native_bridge_clicked(self) -> None:
        result = ensure_native_bridge_attached(
            bridge_url=self.cfg.window.bridge_url,
            process_name=self.cfg.window.process_name,
            delivery_mode=self.cfg.window.native_delivery_mode,
            loader_dir=self.cfg.window.native_loader_dir,
        )
        msg = f"[NativeBridge] {result.message}"
        if result.ok:
            self.append_log(f"[INFO] {msg}")
            self._log_bridge_event("INFO", msg)
            QMessageBox.information(self, "Native Bridge Attached", result.message)
        else:
            self.append_log(f"[WARN] {msg}")
            self._log_bridge_event("WARN", msg)
            QMessageBox.warning(self, "Native Bridge Attach Failed", result.message)

    def _detach_native_bridge_clicked(self) -> None:
        result = detach_native_bridge(bridge_url=self.cfg.window.bridge_url)
        msg = f"[NativeBridge] {result.message}"
        if result.ok:
            if self._manual_speed_active:
                self._set_manual_speed_ui_state(False)
            self.append_log(f"[INFO] {msg}")
            self._log_bridge_event("INFO", msg)
            QMessageBox.information(self, "Native Bridge Detached", result.message)
        else:
            self.append_log(f"[WARN] {msg}")
            self._log_bridge_event("WARN", msg)
            QMessageBox.warning(self, "Native Bridge Detach Failed", result.message)

    def _uninstall_bridge_plugin_clicked(self) -> None:
        detected = detect_game_dir()
        start_dir = str(detected) if detected is not None else ""
        chosen_dir = QFileDialog.getExistingDirectory(
            self,
            "Select Muv-Luv Girls Garden X Game Folder to Uninstall Bridge",
            start_dir,
        )
        if not chosen_dir:
            return
        chosen_path = Path(chosen_dir)
        reply = QMessageBox.question(
            self,
            "Remove BepInEx 6 Too?",
            (
                "Remove only MuvLuvBridge.dll, or also remove BepInEx 6 (winhttp.dll & BepInEx/)?\n\n"
                "Yes = Remove BepInEx 6 + MuvLuvBridge.dll\n"
                "No = Remove MuvLuvBridge.dll only"
            ),
            QMessageBox.StandardButton.Yes
            | QMessageBox.StandardButton.No
            | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Cancel:
            return
        result = uninstall_bridge_plugin(
            chosen_path,
            remove_bepinex=(reply == QMessageBox.StandardButton.Yes),
        )
        if result.ok:
            self.append_log(f"[INFO] {result.message}")
            QMessageBox.information(self, "Bridge Plugin Uninstalled", result.message)
        else:
            self.append_log(f"[WARN] {result.message}")
            QMessageBox.warning(self, "Bridge Plugin Uninstall Failed", result.message)

    def save_current_config(self) -> None:
        try:
            self.cfg = self.to_config()
            save_config(self.cfg, self.config_path)
            self.append_log(f"[INFO] Saved configuration to {self.config_path}")
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "Save Config Failed", str(exc))

    def load_saved_config(self) -> None:
        try:
            self.cfg = load_config(self.config_path)
            self.load_from_config(self.cfg)
            self.append_log(f"[INFO] Loaded configuration from {self.config_path}")
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "Load Config Failed", str(exc))

    def reset_default_config(self) -> None:
        self.cfg = AppConfig()
        self.load_from_config(self.cfg)
        self.append_log("[INFO] Reset configuration to defaults (click Save to persist)")

    def start_runner(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            return
        try:
            self.cfg = self.to_config()
            save_config(self.cfg, self.config_path)
        except (ValueError, OSError) as exc:
            QMessageBox.warning(self, "Invalid Configuration", str(exc))
            return

        cur_idx = self.stack.currentIndex()
        tab_name = _NAV_TABS[cur_idx] if 0 <= cur_idx < len(_NAV_TABS) else ""
        active_mode = _TAB_WORKER_MODES.get(tab_name, "maze")
        if self._worker_factory is not None:
            worker = self._worker_factory(self.cfg, self.log_dir, self.verbose)
        elif self._manual_speed_active:
            worker = MazeWorker(
                self.cfg,
                self.log_dir,
                verbose=self.verbose,
                mode=active_mode,
                restore_time_scale=float(self.bridge_time_scale_spin.value()),
                restore_bypass_skip=self.bridge_bypass_skip_check.isChecked(),
            )
        else:
            worker = MazeWorker(self.cfg, self.log_dir, verbose=self.verbose, mode=active_mode)
        worker.log_line.connect(self.append_log)
        worker.panel_updated.connect(self._on_panel_updated)
        worker.run_finished.connect(self._on_worker_finished)
        worker.run_failed.connect(self._on_worker_failed)

        self._worker = worker
        self.start_btn.setEnabled(False)
        self.pause_btn.setEnabled(True)
        self.stop_btn.setEnabled(True)
        self.status_label.setText("STARTING...")
        worker.start()

    def toggle_pause(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_pause_toggle()

    def stop_runner(self) -> None:
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_stop()
            self.stop_btn.setEnabled(False)

    def _on_worker_finished(self, exit_code: int) -> None:
        self.pause_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        self._update_start_button_for_tab(self.stack.currentIndex())
        if self._manual_speed_active:
            self._set_manual_speed_ui_state(True, float(self.bridge_time_scale_spin.value()))
        self.status_label.setText(f"IDLE | Finished (exit={exit_code})")

    def _on_worker_failed(self, err: str) -> None:
        self.pause_btn.setEnabled(False)
        self.stop_btn.setEnabled(False)
        self._update_start_button_for_tab(self.stack.currentIndex())
        if self._manual_speed_active:
            self._set_manual_speed_ui_state(True, float(self.bridge_time_scale_spin.value()))
        self.status_label.setText(f"ERROR | {err}")

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override
        if self._worker is not None and self._worker.isRunning():
            self._worker.request_stop()
            self._worker.wait(3000)
        if self._manual_speed_active:
            self._apply_manual_speed_to_bridge(enabled=False, show_error_dialog=False)
            self._set_manual_speed_ui_state(False)
        super().closeEvent(event)


def launch_ui(
    config_path: Path | None = None,
    *,
    log_dir: Path | None = None,
    verbose: bool = False,
) -> int:
    """Create the Qt application and run the Muv-LuvAssist desktop UI event loop."""
    app = QApplication.instance() or QApplication(sys.argv)
    apply_app_theme(app)
    win = MainWindow(config_path=config_path, log_dir=log_dir, verbose=verbose)
    win.show()
    return int(app.exec())


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `muvluv-assist-ui`."""
    parser = argparse.ArgumentParser(
        prog="muvluv-assist-ui",
        description="Desktop UI for Muv-Luv Girls Garden X Maze Dive Assistant.",
    )
    parser.add_argument("--config", type=Path, default=None, help="Path to config.yaml")
    parser.add_argument("--log-dir", type=Path, default=None, help="Log directory")
    parser.add_argument("--verbose", action="store_true", help="Stream DEBUG logs to UI")
    args = parser.parse_args(argv)
    return launch_ui(config_path=args.config, log_dir=args.log_dir, verbose=args.verbose)


if __name__ == "__main__":
    raise SystemExit(main())
