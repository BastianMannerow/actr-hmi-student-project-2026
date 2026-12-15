"""Panel-level presentation of the simulation environment."""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QCheckBox, QFrame, QHBoxLayout, QLabel, QVBoxLayout, QWidget

from gui.environment_canvas import GridCanvas
from gui.environment_symbols import EnvironmentLegendMarker, EnvironmentSymbol
from gui.real_life_panel import RealLifeRobotPanel


class EnvironmentView(QFrame):
    """Panel containing grid metadata, legend, and the reusable renderer."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("panel")
        self.environment: Any | None = None

        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 14, 14, 14)
        layout.setSpacing(10)

        heading = QHBoxLayout()
        title = QLabel("Environment")
        title.setObjectName("sectionTitle")
        self.info_label = QLabel("Not initialized")
        self.info_label.setObjectName("muted")
        self.info_label.setAlignment(
            Qt.AlignmentFlag.AlignRight
            | Qt.AlignmentFlag.AlignVCenter
        )
        heading.addWidget(title)
        heading.addStretch(1)
        heading.addWidget(self.info_label)
        self.animation_toggle = QCheckBox("Animate fire")
        self.animation_toggle.setChecked(True)
        self.animation_toggle.setToolTip("Disable animation to minimize rendering work.")
        heading.addWidget(self.animation_toggle)
        self.heat_toggle = QCheckBox("Heat effect")
        self.heat_toggle.setChecked(True)
        self.heat_toggle.setToolTip(
            "Purely visual: the air heats up and fire glows grow over simulated time."
        )
        heading.addWidget(self.heat_toggle)
        layout.addLayout(heading)

        self.canvas = GridCanvas(self)
        self.animation_toggle.toggled.connect(self.canvas.set_animation_enabled)
        self.heat_toggle.toggled.connect(self.canvas.set_heat_enabled)
        layout.addWidget(self.canvas, 1)
        self.robot_panel = RealLifeRobotPanel(self)
        self.robot_panel.setVisible(False)
        layout.addWidget(self.robot_panel)
        layout.addWidget(self._build_legend())

    def _build_legend(self) -> QWidget:
        legend = QFrame(self)
        legend.setObjectName("toolbar")
        row = QHBoxLayout(legend)
        row.setContentsMargins(10, 7, 10, 7)
        row.setSpacing(14)
        row.addWidget(self._legend_item(EnvironmentSymbol.BURNING_TREE, "Wall"))
        row.addWidget(self._legend_item(EnvironmentSymbol.BURNING_BUSH, "Fire (passable, out after 2 passes)"))
        row.addWidget(self._legend_item(EnvironmentSymbol.FIRE_TARGET, "Rescue person"))
        row.addWidget(self._legend_item(EnvironmentSymbol.ACTR_AGENT, "Squirtle"))
        row.addWidget(self._legend_item(EnvironmentSymbol.HUMAN_AGENT, "Human agent"))
        row.addStretch(1)
        return legend

    @staticmethod
    def _legend_item(symbol: EnvironmentSymbol, text: str) -> QWidget:
        item = QWidget()
        item_layout = QHBoxLayout(item)
        item_layout.setContentsMargins(0, 0, 0, 0)
        item_layout.setSpacing(5)
        marker = EnvironmentLegendMarker(symbol, item)
        label = QLabel(text)
        label.setObjectName("muted")
        item_layout.addWidget(marker)
        item_layout.addWidget(label)
        return item

    def set_environment(self, environment: Any) -> None:
        self.environment = environment
        self.canvas.set_environment(environment)
        self.refresh()

    def refresh(self) -> None:
        matrix = getattr(self.environment, "level_matrix", None)
        if matrix and matrix[0]:
            indexed_count = getattr(self.environment, "agent_count", None)
            agent_count = int(
                indexed_count if indexed_count is not None else sum(
                        1
                        for row in matrix
                        for cell in row
                        for obj in cell
                        if getattr(obj, "name", None)
                    )
            )
            backend = str(getattr(self.environment, "backend_name", "virtual")).upper()
            level_name = str(getattr(self.environment, "level_name", "")).strip()
            level_text = f" · {level_name}" if level_name else ""
            self.info_label.setText(
                f"{backend}{level_text} · {len(matrix[0])} × {len(matrix)} · "
                f"{agent_count} agent"
                f"{'s' if agent_count != 1 else ''}"
            )
        else:
            self.info_label.setText("Not initialized")
        real_life = callable(getattr(self.environment, "robot_status", None))
        if self.robot_panel.isVisible() != real_life:
            self.robot_panel.setVisible(real_life)
        if real_life:
            self.robot_panel.refresh(self.environment)
        self.canvas.refresh_from_environment()
