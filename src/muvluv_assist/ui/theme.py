"""Crisp Tactical Glass theme constants, QSS builder, and UI widget helpers."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPalette, QPixmap
from PySide6.QtWidgets import QApplication, QFrame, QLabel, QToolTip, QVBoxLayout, QWidget

DEFAULT_WINDOW_SIZE = (960, 600)
MIN_WINDOW_SIZE = (840, 500)
NAV_WIDTH = 128
LOG_WIDTH = 244
HEADER_HEIGHT = 30
GLASS_ALPHA = 199
MASCOT_HEIGHT = 225
MASCOT_OPACITY = 0.58
FONT_MONO = '"Cascadia Mono", "Consolas", monospace'


def build_app_qss(
    check_svg: str,
    chevron_down_svg: str,
    chevron_up_svg: str,
    *,
    glass_alpha: int = GLASS_ALPHA,
) -> str:
    """Build the Crisp Tactical Glass stylesheet using resolved SVG asset paths."""
    check_rule = f'image: url("{check_svg}");' if check_svg else ""
    chevron_down_rule = f'image: url("{chevron_down_svg}");' if chevron_down_svg else ""
    chevron_up_rule = f'image: url("{chevron_up_svg}");' if chevron_up_svg else ""

    return f"""
QWidget, QLabel, QCheckBox, QRadioButton, QPushButton,
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QListWidget {{
    font-family: {FONT_MONO};
    font-size: 9.5px;
    outline: none;
}}
QWidget#RootWidget {{
    background: transparent;
    color: #13283c;
    font-family: {FONT_MONO};
    font-size: 9.5px;
}}
QFrame#GlassContainer {{
    background-color: rgba(220, 238, 253, {glass_alpha});
    border: 1px solid rgba(92, 162, 218, 195);
    border-radius: 8px;
}}
QFrame#HeaderBar {{
    background-color: rgba(232, 245, 255, 165);
    border: none;
    border-bottom: 1px solid rgba(110, 172, 224, 105);
    border-top-left-radius: 7px;
    border-top-right-radius: 7px;
}}
QLabel#HeaderTitle {{
    color: #0e2c44;
    font-family: {FONT_MONO};
    font-size: 11px;
    font-weight: 700;
}}
QPushButton#WindowCtrlBtn {{
    background: transparent;
    border: 1px solid transparent;
    border-radius: 3px;
    color: #1c3952;
    font-family: {FONT_MONO};
    font-size: 12px;
    font-weight: 600;
    padding-bottom: 1px;
}}
QPushButton#WindowCtrlBtn:hover {{
    background-color: rgba(6, 182, 212, 42);
    border: 1px solid rgba(6, 182, 212, 135);
}}
QPushButton#WindowCtrlBtn[closeBtn="true"]:hover {{
    background-color: rgba(239, 68, 68, 46);
    border: 1px solid rgba(220, 38, 38, 135);
    color: #881337;
}}
QFrame#NavPanel {{
    background-color: rgba(208, 231, 250, 95);
    border: none;
    border-right: 1px solid rgba(110, 172, 224, 105);
    border-bottom-left-radius: 7px;
}}
QFrame#CenterPanel {{
    background: transparent;
    border: none;
}}
QPushButton#NavButton {{
    background: transparent;
    border: none;
    border-left: 3px solid transparent;
    border-radius: 4px;
    padding: 5px 9px;
    text-align: left;
    color: #365068;
    font-family: {FONT_MONO};
    font-size: 10px;
    font-weight: 500;
}}
QPushButton#NavButton:hover {{
    background-color: rgba(6, 182, 212, 22);
    color: #0f2940;
}}
QPushButton#NavButton:checked {{
    background-color: rgba(6, 182, 212, 42);
    border-left: 3px solid #06b6d4;
    color: #0b2438;
    font-weight: 600;
}}
QPushButton#NavPlaceholderBtn {{
    background: transparent;
    border: none;
    border-left: 3px solid transparent;
    border-radius: 4px;
    padding: 4px 9px;
    text-align: left;
    color: #6a8399;
    font-family: {FONT_MONO};
    font-size: 10px;
    font-weight: 500;
}}
QPushButton#NavPlaceholderBtn:hover {{
    background-color: rgba(255, 255, 255, 75);
    color: #486278;
}}
QPushButton#NavPlaceholderBtn:checked {{
    background-color: rgba(6, 182, 212, 24);
    border-left: 3px solid #67c5dc;
    color: #274359;
    font-weight: 600;
}}
QFrame#HairlineH {{
    background-color: rgba(110, 172, 224, 105);
    border: none;
    max-height: 1px;
    min-height: 1px;
}}
QFrame#HairlineV {{
    background-color: rgba(110, 172, 224, 105);
    border: none;
    max-width: 1px;
    min-width: 1px;
}}
QFrame#SectionDivider {{
    background-color: rgba(126, 182, 224, 95);
    border: none;
    max-height: 1px;
    min-height: 1px;
}}
QScrollArea, QWidget#ScrollContent {{
    background: transparent;
    border: none;
}}
QFrame#SectionCard {{
    background-color: rgba(242, 250, 255, 135);
    border: 1px solid rgba(126, 182, 224, 115);
    border-radius: 4px;
}}
QLabel#SectionTitle {{
    color: #0e7490;
    font-family: {FONT_MONO};
    font-size: 9.5px;
    font-weight: 700;
    letter-spacing: 0.4px;
}}
QLabel#MonoStat {{
    color: #0e4a66;
    font-family: {FONT_MONO};
    font-size: 9.5px;
    font-weight: 600;
}}
QLabel#MutedHint {{
    color: #4f6c84;
    font-family: {FONT_MONO};
    font-size: 9.5px;
}}
QCheckBox, QRadioButton {{
    spacing: 5px;
    color: #162b3e;
    font-family: {FONT_MONO};
    font-size: 9.5px;
    outline: none;
}}
QCheckBox::indicator, QRadioButton::indicator {{
    width: 13px;
    height: 13px;
    border: 1px solid #67b6d6;
    background-color: rgba(244, 251, 255, 220);
}}
QCheckBox::indicator {{
    border-radius: 3px;
}}
QRadioButton::indicator {{
    border-radius: 6px;
}}
QCheckBox::indicator:checked {{
    background-color: #06b6d4;
    border: 1px solid #0891b2;
    {check_rule}
}}
QRadioButton::indicator:checked {{
    background-color: qradialgradient(
        cx:0.5, cy:0.5, radius:0.5, fx:0.5, fy:0.5,
        stop:0 #06b6d4, stop:0.5 #06b6d4, stop:0.58 #eef9fc, stop:1 #eef9fc
    );
    border: 1px solid #06b6d4;
    border-radius: 6px;
}}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background-color: rgba(244, 251, 255, 220);
    border: 1px solid rgba(116, 178, 218, 170);
    border-radius: 3px;
    padding: 3px 7px;
    color: #122638;
    font-family: {FONT_MONO};
    font-size: 9.5px;
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border: 1px solid #06b6d4;
}}
QSpinBox, QDoubleSpinBox {{
    padding-right: 18px;
}}
QSpinBox QLineEdit, QDoubleSpinBox QLineEdit {{
    border: none;
    background: transparent;
    padding: 0 0 0 2px;
}}
QSpinBox::up-button, QDoubleSpinBox::up-button,
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    width: 15px;
    border-left: 1px solid rgba(120, 184, 224, 130);
    background-color: rgba(6, 182, 212, 22);
}}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
    background-color: rgba(6, 182, 212, 55);
}}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    {chevron_up_rule}
    width: 7px;
    height: 7px;
}}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    {chevron_down_rule}
    width: 7px;
    height: 7px;
}}
QComboBox {{
    padding-right: 18px;
}}
QComboBox::drop-down {{
    subcontrol-origin: padding;
    subcontrol-position: top right;
    width: 16px;
    border-left: 1px solid rgba(120, 184, 224, 130);
    border-top-right-radius: 3px;
    border-bottom-right-radius: 3px;
    background-color: rgba(6, 182, 212, 22);
}}
QComboBox::down-arrow {{
    {chevron_down_rule}
    width: 10px;
    height: 10px;
}}
QComboBox QAbstractItemView,
QListView {{
    background-color: #eef8fd;
    color: #122638;
    border: 1px solid #7fc3e2;
    border-radius: 4px;
    selection-background-color: #bce8f7;
    selection-color: #0e2438;
    outline: none;
}}
QComboBox QAbstractItemView::item {{
    background-color: #eef8fd;
    color: #122638;
    padding: 3px 6px;
    outline: none;
}}
QComboBox QAbstractItemView::item:hover {{
    background-color: #dceefd;
    color: #0e2438;
}}
QComboBox QAbstractItemView::item:selected {{
    background-color: #bce8f7;
    color: #0e2438;
}}
QComboBoxPrivateContainer {{
    background-color: #eef8fd;
    color: #122638;
    border: 1px solid #7fc3e2;
    outline: none;
}}
QListWidget {{
    background-color: rgba(244, 251, 255, 200);
    border: 1px solid rgba(116, 178, 218, 165);
    border-radius: 4px;
    padding: 2px;
    font-family: {FONT_MONO};
    font-size: 9.5px;
    outline: none;
}}
QListWidget::item {{
    padding: 1px 3px;
    border-radius: 3px;
    outline: none;
}}
QListWidget::item:selected, QListWidget::item:selected:!active {{
    background-color: rgba(6, 182, 212, 46);
    color: #0b2438;
    border-left: 2px solid #06b6d4;
}}
QListWidget::indicator {{
    width: 13px;
    height: 13px;
    border: 1px solid #67b6d6;
    border-radius: 3px;
    background-color: #eef9fc;
}}
QListWidget::indicator:checked {{
    background-color: #06b6d4;
    border: 1px solid #0891b2;
    {check_rule}
}}
QPushButton#ActionPrimary {{
    background-color: #06b6d4;
    border: 1px solid #0891b2;
    border-radius: 4px;
    padding: 5px 10px;
    font-family: {FONT_MONO};
    font-size: 9.5px;
    font-weight: 700;
    color: #ffffff;
}}
QPushButton#ActionPrimary:hover {{
    background-color: #0891b2;
}}
QPushButton#ActionPrimary:disabled {{
    background-color: #9ed8e6;
    border-color: #8cc4d2;
}}
QPushButton#ActionSecondary {{
    background-color: rgba(242, 250, 255, 205);
    border: 1px solid rgba(116, 178, 218, 175);
    border-radius: 4px;
    padding: 4px 9px;
    font-family: {FONT_MONO};
    font-size: 9.5px;
    font-weight: 500;
    color: #15344a;
}}
QPushButton#ActionSecondary:hover {{
    background-color: rgba(214, 241, 252, 235);
    border-color: #06b6d4;
}}
QPushButton#ActionSecondary:checked {{
    background-color: #06b6d4;
    border: 1px solid #0891b2;
    color: #ffffff;
    font-weight: 700;
}}
QPushButton#ActionSecondary:checked:hover {{
    background-color: #0891b2;
    border-color: #0891b2;
}}
QPushButton#ActionDanger {{
    background-color: rgba(254, 226, 226, 220);
    border: 1px solid #fca5a5;
    border-radius: 4px;
    padding: 4px 9px;
    font-family: {FONT_MONO};
    font-size: 9.5px;
    font-weight: 600;
    color: #881337;
}}
QPushButton#ActionDanger:hover {{
    background-color: #fecaca;
}}
QPushButton#CompactToolBtn {{
    background-color: rgba(242, 250, 255, 205);
    border: 1px solid rgba(116, 178, 218, 170);
    border-radius: 3px;
    padding: 0px;
    color: #15344a;
    font-family: {FONT_MONO};
    font-size: 10px;
    font-weight: 700;
}}
QPushButton#CompactToolBtn:hover {{
    background-color: rgba(6, 182, 212, 36);
    border-color: #06b6d4;
}}
QPushButton#TuneUpTabBtn {{
    text-align: center;
    padding: 3px 10px;
    border-radius: 4px;
    background-color: rgba(244, 251, 255, 165);
    border: 1px solid rgba(126, 182, 224, 140);
    color: #243c52;
    font-family: {FONT_MONO};
    font-size: 10px;
    font-weight: 500;
}}
QPushButton#TuneUpTabBtn:hover {{
    background-color: rgba(226, 246, 255, 220);
}}
QPushButton#TuneUpTabBtn:checked {{
    background-color: rgba(6, 182, 212, 36);
    border: 1px solid #06b6d4;
    border-bottom: 2px solid #06b6d4;
    color: #0b2438;
    font-weight: 700;
}}
QPushButton#TuneUpSubTabBtn {{
    text-align: center;
    padding: 2px 8px;
    border-radius: 3px;
    background-color: rgba(244, 251, 255, 130);
    border: 1px solid rgba(126, 182, 224, 110);
    color: #355168;
    font-family: {FONT_MONO};
    font-size: 9.5px;
    font-weight: 500;
}}
QPushButton#TuneUpSubTabBtn:checked {{
    background-color: rgba(6, 182, 212, 32);
    border: 1px solid rgba(6, 182, 212, 170);
    color: #0b2438;
    font-weight: 600;
}}
QScrollBar:vertical {{
    background: transparent;
    width: 6px;
    margin: 2px 0 2px 0;
}}
QScrollBar::handle:vertical {{
    background: rgba(6, 182, 212, 110);
    border-radius: 3px;
    min-height: 22px;
}}
QScrollBar::handle:vertical:hover {{
    background: rgba(6, 182, 212, 180);
}}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    background: transparent;
    height: 0px;
}}
QFrame#LogPanel {{
    background: transparent;
    border: none;
    border-left: 1px solid rgba(110, 172, 224, 105);
    border-bottom-right-radius: 7px;
}}
QLabel#LogHeader {{
    color: #0e4a66;
    font-family: {FONT_MONO};
    font-size: 9.5px;
    font-weight: 700;
    letter-spacing: 0.5px;
}}
QLabel#PanelStatus {{
    background-color: rgba(235, 249, 255, 190);
    border: 1px solid rgba(120, 188, 228, 165);
    border-radius: 3px;
    padding: 3px 6px;
    font-family: {FONT_MONO};
    font-size: 9px;
    font-weight: 600;
    color: #0e4a66;
}}
QPlainTextEdit#LogText {{
    background-color: rgba(244, 251, 255, 115);
    border: 1px solid rgba(126, 182, 224, 115);
    border-radius: 4px;
    padding: 4px;
    font-family: {FONT_MONO};
    font-size: 9.5px;
    color: #12273a;
}}
QLabel#HelpBadge {{
    background-color: rgba(235, 249, 255, 220);
    border: 1px solid rgba(103, 182, 214, 200);
    border-radius: 8px;
    color: #0e7490;
    font-family: {FONT_MONO};
    font-size: 9.5px;
    font-weight: 700;
}}
QLabel#HelpBadge:hover {{
    background-color: rgba(6, 182, 212, 38);
    border-color: #06b6d4;
    color: #0b2438;
}}
QToolTip {{
    background-color: #eef8fd;
    color: #122638;
    border: 1px solid #0891b2;
    border-radius: 4px;
    padding: 4px 7px;
    font-family: {FONT_MONO};
    font-size: 9.5px;
}}
"""


def build_light_palette() -> QPalette:
    """Build an explicit light palette so Windows Dark Mode never bleeds into popups."""
    palette = QPalette()
    surface_light = QColor("#eef8fd")
    surface_alt = QColor("#dceefd")
    text_dark = QColor("#122638")
    highlight_bg = QColor("#bce8f7")
    highlight_fg = QColor("#0e2438")

    palette.setColor(QPalette.ColorRole.Window, surface_alt)
    palette.setColor(QPalette.ColorRole.Base, surface_light)
    palette.setColor(QPalette.ColorRole.AlternateBase, surface_alt)
    palette.setColor(QPalette.ColorRole.Button, surface_alt)
    palette.setColor(QPalette.ColorRole.ToolTipBase, surface_light)

    palette.setColor(QPalette.ColorRole.Text, text_dark)
    palette.setColor(QPalette.ColorRole.WindowText, text_dark)
    palette.setColor(QPalette.ColorRole.ButtonText, text_dark)
    palette.setColor(QPalette.ColorRole.ToolTipText, text_dark)
    palette.setColor(QPalette.ColorRole.PlaceholderText, QColor("#4f6c84"))

    palette.setColor(QPalette.ColorRole.Highlight, highlight_bg)
    palette.setColor(QPalette.ColorRole.HighlightedText, highlight_fg)
    return palette


def apply_app_font(app: QApplication | None) -> None:
    """Apply the default monospace font to the QApplication instance."""
    if app is None:
        return
    font = QFont("Cascadia Mono", 9)
    font.setStyleHint(QFont.StyleHint.Monospace)
    if app.font() != font:
        app.setFont(font)


def apply_app_theme(app: QApplication | None, qss: str | None = None) -> None:
    """Force light Fusion style, palette, font, and optional stylesheet on QApplication."""
    if app is None:
        return
    current_style = app.style()
    style_cls = current_style.metaObject().className() if current_style is not None else ""
    already_fusion = (
        current_style is not None and current_style.name().lower() == "fusion"
    ) or (
        style_cls == "QStyleSheetStyle" and app.property("_ml_fusion_applied") is True
    )
    if not already_fusion:
        app.setStyle("Fusion")
    if app.property("_ml_fusion_applied") is not True:
        app.setProperty("_ml_fusion_applied", True)
    palette = build_light_palette()
    if app.palette() != palette:
        app.setPalette(palette)
    apply_app_font(app)
    if qss and app.styleSheet() != qss:
        app.setStyleSheet(qss)


def apply_no_focus(widget: QWidget) -> None:
    """Disable focus policy so clickable controls never draw dotted focus rings."""
    widget.setFocusPolicy(Qt.FocusPolicy.NoFocus)


class HelpBadge(QLabel):
    """Circular `(?)` badge that displays a styled popup immediately on hover."""

    def __init__(self, help_text: str, parent: QWidget | None = None) -> None:
        super().__init__("?", parent)
        self._help_text = help_text
        self.setObjectName("HelpBadge")
        self.setFixedSize(16, 16)
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setCursor(Qt.CursorShape.WhatsThisCursor)
        apply_no_focus(self)
        self.setToolTip(help_text)

    def set_help_text(self, help_text: str) -> None:
        self._help_text = help_text
        self.setToolTip(help_text)

    def enterEvent(self, event) -> None:
        if self._help_text:
            QToolTip.showText(self.mapToGlobal(QPoint(self.width() + 4, 0)), self._help_text, self)
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        QToolTip.hideText()
        super().leaveEvent(event)


def make_help_badge(help_text: str, parent: QWidget | None = None) -> HelpBadge:
    """Create a reusable `(?)` hover tooltip badge."""
    return HelpBadge(help_text, parent)


def make_hairline(
    parent: QWidget | None = None,
    *,
    orientation: str = "horizontal",
) -> QFrame:
    """Create a 1px horizontal or vertical hairline separator."""
    line = QFrame(parent)
    line.setFrameShape(QFrame.Shape.NoFrame)
    if orientation == "horizontal":
        line.setObjectName("HairlineH")
        line.setFixedHeight(1)
    elif orientation == "vertical":
        line.setObjectName("HairlineV")
        line.setFixedWidth(1)
    else:
        raise ValueError(f"Unsupported hairline orientation: {orientation!r}")
    return line


def make_section_card(
    title: str,
    parent: QWidget | None = None,
) -> tuple[QFrame, QVBoxLayout]:
    """Create a section card with an uppercase title and 1px hairline divider."""
    card = QFrame(parent)
    card.setObjectName("SectionCard")
    body = QVBoxLayout(card)
    body.setContentsMargins(9, 6, 9, 8)
    body.setSpacing(5)

    title_lbl = QLabel(title.upper(), card)
    title_lbl.setObjectName("SectionTitle")
    body.addWidget(title_lbl)

    divider = make_hairline(card)
    divider.setObjectName("SectionDivider")
    body.addWidget(divider)
    return card, body


def make_mascot_pixmap(
    mascot_path: Path,
    *,
    target_height: int = MASCOT_HEIGHT,
    opacity: float = MASCOT_OPACITY,
) -> QPixmap | None:
    """Load, scale, and pre-composite mascot artwork onto a transparent ARGB pixmap."""
    path = Path(mascot_path)
    if target_height <= 0 or not path.is_file():
        return None
    src_pix = QPixmap(str(path))
    if src_pix.isNull():
        return None

    scaled = src_pix.scaledToHeight(
        target_height,
        Qt.TransformationMode.SmoothTransformation,
    )
    if scaled.isNull():
        return None

    faded = QPixmap(scaled.size())
    faded.fill(Qt.GlobalColor.transparent)
    painter = QPainter(faded)
    try:
        painter.setOpacity(max(0.0, min(1.0, opacity)))
        painter.drawPixmap(0, 0, scaled)
    finally:
        painter.end()
    return faded
