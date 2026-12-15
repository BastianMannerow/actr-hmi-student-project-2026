"""Simple paint-style editor for custom fire-grid environments."""

from __future__ import annotations

import copy
from typing import Any

from PyQt6.QtCore import QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPen
from PyQt6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from gui.environment_symbols import EnvironmentSymbol, draw_environment_symbol
from simulation.config.models import (
    CUSTOM_CELL_CODES,
    CUSTOM_LEVEL_MAX_SIZE,
    CUSTOM_LEVEL_MIN_SIZE,
    default_custom_level,
    normalize_custom_level,
)

_TOOL_LABELS: tuple[tuple[str, str], ...] = (
    (".", "Free"),
    ("X", "Wall"),
    ("B", "Fire"),
    ("F", "Person"),
    ("A", "Agent start"),
)

_SYMBOLS = {
    "X": EnvironmentSymbol.BURNING_TREE,
    "B": EnvironmentSymbol.BURNING_BUSH,
    "F": EnvironmentSymbol.FIRE_TARGET,
    "A": EnvironmentSymbol.ACTR_AGENT,
}


class LevelPaintCanvas(QWidget):
    """Grid canvas: left click/drag paints the selected tool, right erases."""

    cell_painted = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.rows: list[list[str]] = []
        self.tool = "X"
        self._cell = 0.0
        self._origin = (0.0, 0.0)
        self._painting_code: str | None = None
        self.setMouseTracking(True)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMinimumSize(320, 260)

    def sizeHint(self) -> QSize:
        return QSize(560, 480)

    def set_rows(self, rows: list[str]) -> None:
        self.rows = [list(row) for row in rows]
        self.update()

    def layout_rows(self) -> list[str]:
        return ["".join(row) for row in self.rows]

    def _geometry(self) -> None:
        if not self.rows or not self.rows[0]:
            self._cell = 0.0
            return
        height, width = len(self.rows), len(self.rows[0])
        self._cell = max(
            4.0,
            min((self.width() - 16) / width, (self.height() - 16) / height),
        )
        self._origin = (
            (self.width() - self._cell * width) / 2,
            (self.height() - self._cell * height) / 2,
        )

    def _cell_at(self, x: float, y: float) -> tuple[int, int] | None:
        self._geometry()
        if self._cell <= 0:
            return None
        column = int((x - self._origin[0]) // self._cell)
        row = int((y - self._origin[1]) // self._cell)
        if 0 <= row < len(self.rows) and 0 <= column < len(self.rows[0]):
            return row, column
        return None

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0b141b"))
        self._geometry()
        if self._cell <= 0:
            return
        for row_index, row in enumerate(self.rows):
            for column_index, code in enumerate(row):
                rect = QRectF(
                    self._origin[0] + column_index * self._cell,
                    self._origin[1] + row_index * self._cell,
                    self._cell,
                    self._cell,
                )
                painter.fillRect(
                    rect,
                    QColor("#1e3037") if (row_index + column_index) % 2 else QColor("#21363c"),
                )
                painter.setPen(QPen(QColor("#2d434a"), 0.6))
                painter.drawRect(rect)
                symbol = _SYMBOLS.get(code)
                if symbol is not None:
                    draw_environment_symbol(painter, rect, symbol)
                if code == "A" and self._cell >= 14:
                    painter.setPen(QColor("#fde68a"))
                    font = QFont(self.font())
                    font.setPixelSize(max(8, int(self._cell * 0.3)))
                    font.setBold(True)
                    painter.setFont(font)
                    painter.drawText(
                        rect.adjusted(2, 0, 0, -1),
                        Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignLeft,
                        "S",
                    )

    def mousePressEvent(self, event) -> None:  # noqa: N802
        code = "." if event.button() == Qt.MouseButton.RightButton else self.tool
        self._painting_code = code
        self._paint(event.position().x(), event.position().y())

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._painting_code is not None and event.buttons():
            self._paint(event.position().x(), event.position().y())

    def mouseReleaseEvent(self, _event) -> None:  # noqa: N802
        self._painting_code = None

    def _paint(self, x: float, y: float) -> None:
        cell = self._cell_at(x, y)
        if cell is None or self._painting_code is None:
            return
        row, column = cell
        if self.rows[row][column] != self._painting_code:
            self.rows[row][column] = self._painting_code
            self.update()
            self.cell_painted.emit()


class LevelEditorView(QFrame):
    """Build the fire grid by hand: size, walls, fires, persons and starts.

    Changes are stored in the configuration and used by every following
    start or restart with the "Custom Grid (Level Editor)" level, with the
    same or a different agent selection.
    """

    layout_changed = pyqtSignal(dict)
    start_requested = pyqtSignal()

    def __init__(self, layout: dict[str, Any] | None = None, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("panel")
        self._saved_layout = normalize_custom_level(layout)
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        heading = QHBoxLayout()
        title = QLabel("Level Editor")
        title.setObjectName("sectionTitle")
        self.info = QLabel("")
        self.info.setObjectName("muted")
        heading.addWidget(title)
        heading.addStretch(1)
        heading.addWidget(self.info)
        root.addLayout(heading)

        self.disabled_banner = QLabel("")
        self.disabled_banner.setObjectName("infoBanner")
        self.disabled_banner.setWordWrap(True)
        self.disabled_banner.setVisible(False)
        root.addWidget(self.disabled_banner)

        self.controls = QFrame(self)
        controls = QGridLayout(self.controls)
        controls.setContentsMargins(0, 0, 0, 0)
        controls.setHorizontalSpacing(8)
        self.width_spin = QSpinBox()
        self.width_spin.setRange(CUSTOM_LEVEL_MIN_SIZE, CUSTOM_LEVEL_MAX_SIZE)
        self.height_spin = QSpinBox()
        self.height_spin.setRange(CUSTOM_LEVEL_MIN_SIZE, CUSTOM_LEVEL_MAX_SIZE)
        resize_button = QPushButton("Apply Size")
        resize_button.clicked.connect(self._apply_size)
        controls.addWidget(QLabel("Width"), 0, 0)
        controls.addWidget(self.width_spin, 0, 1)
        controls.addWidget(QLabel("Height"), 0, 2)
        controls.addWidget(self.height_spin, 0, 3)
        controls.addWidget(resize_button, 0, 4)

        tool_row = QHBoxLayout()
        self.tool_group = QButtonGroup(self)
        self.tool_group.setExclusive(True)
        for code, label in _TOOL_LABELS:
            button = QPushButton(label)
            button.setCheckable(True)
            button.setObjectName("modeSegment")
            button.setProperty("toolCode", code)
            button.setToolTip(CUSTOM_CELL_CODES[code])
            self.tool_group.addButton(button)
            tool_row.addWidget(button)
            if code == "X":
                button.setChecked(True)
        self.tool_group.buttonClicked.connect(self._tool_clicked)
        tool_frame = QFrame()
        tool_frame.setObjectName("modeToggle")
        tool_frame.setLayout(tool_row)
        controls.addWidget(QLabel("Paint"), 1, 0)
        controls.addWidget(tool_frame, 1, 1, 1, 4)

        actions = QHBoxLayout()
        for text, handler, tip in (
            ("Randomize", self._randomize, "Random walls, three persons and fires."),
            ("Border Walls", self._border, "Surround the grid with walls."),
            ("Clear", self._clear, "Remove everything."),
            ("Reset", self._reset, "Revert to the default arena."),
        ):
            button = QPushButton(text)
            button.setToolTip(tip)
            button.clicked.connect(handler)
            actions.addWidget(button)
        actions.addStretch(1)
        self.start_button = QPushButton("Start / Restart with this Grid")
        self.start_button.setObjectName("primaryButton")
        self.start_button.setToolTip(
            "Select the Custom Grid level and (re)start with the agents "
            "currently configured in the Configuration tab."
        )
        self.start_button.clicked.connect(self.start_requested.emit)
        actions.addWidget(self.start_button)
        controls.addLayout(actions, 2, 0, 1, 5)
        root.addWidget(self.controls)

        self.canvas = LevelPaintCanvas(self)
        self.canvas.cell_painted.connect(self._emit_layout)
        root.addWidget(self.canvas, 1)
        hint = QLabel(
            "Left click/drag paints, right click erases. Agent starts are used in "
            "reading order; extra agents are placed on random free cells. Fires are "
            "passable and go out after being driven through twice."
        )
        hint.setObjectName("muted")
        hint.setWordWrap(True)
        root.addWidget(hint)
        self.set_layout(self._saved_layout, emit=False)

    # ------------------------------------------------------------------
    def current_layout(self) -> dict[str, Any]:
        rows = self.canvas.layout_rows()
        return normalize_custom_level(
            {"width": len(rows[0]) if rows else 0, "height": len(rows), "rows": rows}
        )

    def set_layout(self, layout: dict[str, Any] | None, *, emit: bool = True) -> None:
        normalized = normalize_custom_level(layout)
        self.width_spin.setValue(int(normalized["width"]))
        self.height_spin.setValue(int(normalized["height"]))
        self.canvas.set_rows(list(normalized["rows"]))
        self._update_info()
        if emit:
            self._emit_layout()

    def set_editor_enabled(self, enabled: bool, reason: str = "") -> None:
        """Grey the editor out, e.g. for environments without a grid."""
        self.controls.setEnabled(enabled)
        self.canvas.setEnabled(enabled)
        self.disabled_banner.setVisible(not enabled)
        self.disabled_banner.setText(reason)
        self.canvas.setGraphicsEffect(None)
        if not enabled:
            from PyQt6.QtWidgets import QGraphicsOpacityEffect

            effect = QGraphicsOpacityEffect(self.canvas)
            effect.setOpacity(0.35)
            self.canvas.setGraphicsEffect(effect)

    # ------------------------------------------------------------------
    def _tool_clicked(self, button: QPushButton) -> None:
        self.canvas.tool = str(button.property("toolCode"))

    def _apply_size(self) -> None:
        width, height = self.width_spin.value(), self.height_spin.value()
        old = self.canvas.rows
        rows = []
        for row in range(height):
            cells = []
            for column in range(width):
                if row < len(old) and column < len(old[row]):
                    cells.append(old[row][column])
                else:
                    cells.append(".")
            rows.append("".join(cells))
        self.canvas.set_rows(rows)
        self._emit_layout()

    def _randomize(self) -> None:
        from simulation.world.level_builder import random_custom_layout

        self.set_layout(
            random_custom_layout(self.width_spin.value(), self.height_spin.value())
        )

    def _border(self) -> None:
        rows = self.canvas.rows
        height = len(rows)
        for row_index, row in enumerate(rows):
            for column_index in range(len(row)):
                if row_index in {0, height - 1} or column_index in {0, len(row) - 1}:
                    row[column_index] = "X"
        self.canvas.update()
        self._emit_layout()

    def _clear(self) -> None:
        self.canvas.set_rows(
            ["." * self.width_spin.value() for _ in range(self.height_spin.value())]
        )
        self._emit_layout()

    def _reset(self) -> None:
        self.set_layout(default_custom_level())

    def _emit_layout(self) -> None:
        self._update_info()
        self.layout_changed.emit(copy.deepcopy(self.current_layout()))

    def _update_info(self) -> None:
        rows = self.canvas.layout_rows()
        joined = "".join(rows)
        self.info.setText(
            f"{len(rows[0]) if rows else 0} × {len(rows)} · "
            f"{joined.count('X')} walls · {joined.count('B')} fires · "
            f"{joined.count('F')} persons · {joined.count('A')} starts"
        )
