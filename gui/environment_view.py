"""Panel-level presentation of the simulation environment."""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from gui.arena3d_view import COLOUR_HEX, Arena3DCanvas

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
        # 3D-only controls (hidden for grid levels).
        self.belief_combo = QComboBox(self)
        self.belief_combo.setToolTip(
            "Show where the chosen agent believes the others are (dashed = estimate, % = confidence)."
        )
        self.belief_combo.currentIndexChanged.connect(self._belief_agent_changed)
        self.fov_toggle = QCheckBox("Field of view")
        self.fov_toggle.setChecked(True)
        self.trail_toggle = QCheckBox("Trails")
        self.trail_toggle.setChecked(True)
        self.top_view_button = QPushButton("Top view")
        self.top_view_button.setObjectName("ghostButton")
        self.reset_view_button = QPushButton("Reset view")
        self.reset_view_button.setObjectName("ghostButton")
        self._controls_3d = [
            self.belief_combo, self.fov_toggle, self.trail_toggle,
            self.top_view_button, self.reset_view_button,
        ]
        layout.addLayout(heading)
        self.controls_3d_row = QWidget(self)
        row_3d = QHBoxLayout(self.controls_3d_row)
        row_3d.setContentsMargins(0, 0, 0, 0)
        row_3d.setSpacing(10)
        self.belief_combo.setMinimumWidth(200)
        for widget in self._controls_3d:
            row_3d.addWidget(widget)
            if widget is self.trail_toggle:
                row_3d.addStretch(1)
        self.controls_3d_row.setVisible(False)
        layout.addWidget(self.controls_3d_row)

        self.canvas = GridCanvas(self)
        self.animation_toggle.toggled.connect(self.canvas.set_animation_enabled)
        self.heat_toggle.toggled.connect(self.canvas.set_heat_enabled)
        self.arena_canvas = Arena3DCanvas(self)
        self.fov_toggle.toggled.connect(self._set_fov)
        self.trail_toggle.toggled.connect(self._set_trails)
        self.top_view_button.clicked.connect(self.arena_canvas.top_view)
        self.reset_view_button.clicked.connect(self.arena_canvas.reset_camera)
        self.canvas_stack = QStackedWidget(self)
        self.canvas_stack.addWidget(self.canvas)
        self.canvas_stack.addWidget(self.arena_canvas)
        layout.addWidget(self.canvas_stack, 1)
        self.robot_panel = RealLifeRobotPanel(self)
        self.robot_panel.setVisible(False)
        layout.addWidget(self.robot_panel)
        self._restore_view_toggles()
        self.grid_legend = self._build_legend()
        self.arena_legend = self._build_arena_legend()
        self.arena_legend.setVisible(False)
        layout.addWidget(self.grid_legend)
        layout.addWidget(self.arena_legend)

    def _build_arena_legend(self) -> QWidget:
        legend = QFrame(self)
        legend.setObjectName("toolbar")
        row = QHBoxLayout(legend)
        row.setContentsMargins(10, 7, 10, 7)
        row.setSpacing(16)
        from simulation.world.space3d import COLOUR_POKEMON, ENEMY_COLOURS

        def dot(colour: str) -> str:
            return (
                f"<span style='color:{COLOUR_HEX[colour]}; font-size:13pt'>●</span> "
                f"{COLOUR_POKEMON[colour]}"
            )

        for colour in ("green", "red", "blue"):
            row.addWidget(QLabel(
                f"{dot(colour)} <span style='color:#8b93a5'>&nbsp;hates&nbsp;</span> "
                f"{dot(ENEMY_COLOURS[colour][0])}"
            ))
        row.addWidget(QLabel(
            f"{dot('yellow')} <span style='color:#8b93a5'>&nbsp;hates all others</span>"
        ))
        hint = QLabel("Everyone likes its own colour and Pikachu")
        hint.setObjectName("muted")
        row.addWidget(hint)
        row.addStretch(1)
        return legend

    _VIEW_TOGGLES = ("animation_toggle", "heat_toggle", "fov_toggle", "trail_toggle")

    def _restore_view_toggles(self) -> None:
        """Remember the view options (fire animation, heat, FOV, trails)."""
        from PyQt6.QtCore import QSettings

        settings = QSettings()
        for attribute in self._VIEW_TOGGLES:
            toggle = getattr(self, attribute)
            key = f"environment_view/{attribute}"
            stored = settings.value(key, None)
            if stored is not None:
                toggle.setChecked(str(stored).lower() in {"true", "1"})

            def remember(checked: bool, key: str = key) -> None:
                store = QSettings()
                store.setValue(key, bool(checked))

            toggle.toggled.connect(remember)

    def _set_fov(self, enabled: bool) -> None:
        self.arena_canvas.show_fov = enabled
        self.arena_canvas.update()

    def _set_trails(self, enabled: bool) -> None:
        self.arena_canvas.show_trails = enabled
        self.arena_canvas.update()

    def _belief_agent_changed(self) -> None:
        self.arena_canvas.belief_agent = self.belief_combo.currentData()
        self.arena_canvas.update()

    def _sync_belief_combo(self) -> None:
        agents = getattr(self.environment, "agents", None)
        names = [str(getattr(a, "name", "")) for a in agents()] if callable(agents) else []
        current = [self.belief_combo.itemData(i) for i in range(1, self.belief_combo.count())]
        if names == current:
            return
        selected = self.belief_combo.currentData()
        self.belief_combo.blockSignals(True)
        self.belief_combo.clear()
        self.belief_combo.addItem("Beliefs: off", None)
        for name in names:
            self.belief_combo.addItem(f"Beliefs of {name}", name)
        index = self.belief_combo.findData(selected) if selected else -1
        if index < 0 and names and not getattr(self, "_belief_initialised", False):
            self._belief_initialised = True
            index = 1  # show the first agent's situational awareness by default
        self.belief_combo.setCurrentIndex(max(0, index))
        self.belief_combo.blockSignals(False)
        self._belief_agent_changed()

    @property
    def is_3d(self) -> bool:
        return bool(getattr(self.environment, "is_3d", False))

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
        self._belief_initialised = False
        three_d = self.is_3d
        self.canvas_stack.setCurrentWidget(self.arena_canvas if three_d else self.canvas)
        self.canvas.set_environment(None if three_d else environment)
        self.arena_canvas.set_environment(environment if three_d else None)
        self.controls_3d_row.setVisible(three_d)
        # Fire and heat only exist in the grid world.
        self.animation_toggle.setVisible(not three_d)
        self.heat_toggle.setVisible(not three_d)
        self.grid_legend.setVisible(not three_d)
        self.arena_legend.setVisible(three_d)
        self.refresh()

    def refresh(self) -> None:
        matrix = getattr(self.environment, "level_matrix", None)
        if self.is_3d:
            settings = getattr(self.environment, "settings", None)
            backend = str(getattr(self.environment, "backend_name", "virtual-3d")).upper()
            count = int(getattr(self.environment, "agent_count", 0) or 0)
            self.info_label.setText(
                f"{backend} · 3D arena {getattr(settings, 'width', 0):.0f} × "
                f"{getattr(settings, 'depth', 0):.0f} m · {count} agents"
            )
            self._sync_belief_combo()
            real_life = callable(getattr(self.environment, "robot_status", None))
            if self.robot_panel.isVisible() != real_life:
                self.robot_panel.setVisible(real_life)
            if real_life:
                self.robot_panel.refresh(self.environment)
            self.arena_canvas.refresh_from_environment()
            return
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
