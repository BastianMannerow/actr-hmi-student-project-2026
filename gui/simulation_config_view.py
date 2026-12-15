"""GUI editor for persistent simulation, TurtleBot environment and plug-in settings."""

from __future__ import annotations

from dataclasses import dataclass

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from simulation.config.models import (
    AgentTypeConfig,
    ENVIRONMENT_MODES,
    ROBOT_HEADINGS,
    RosConfig,
    SimulationConfig,
    TURN_STRATEGIES,
    VIRTUAL_LEVELS,
    normalize_custom_level,
)
from gui.collapsible_section import CollapsibleSection
from simulation.discovery.agent_discovery import AgentDiscovery, AgentTypeInfo
from simulation.world.level_builder import level_dimensions


@dataclass(slots=True)
class _AgentRow:
    info: AgentTypeInfo
    count: QSpinBox
    print_actions: QCheckBox
    status: QLabel


class SimulationConfigView(QFrame):
    agents_changed = pyqtSignal()
    reset_requested = pyqtSignal()
    environment_mode_changed = pyqtSignal(str)
    level_changed = pyqtSignal(str)

    def __init__(self, initial_config: SimulationConfig, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("panel")
        self.discovery = AgentDiscovery()
        self._agent_rows: dict[str, _AgentRow] = {}
        self._current_config = initial_config
        self.custom_level = normalize_custom_level(initial_config.custom_level)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 14, 14, 14)
        outer.setSpacing(10)
        heading = QHBoxLayout()
        title = QLabel("Setup")
        title.setObjectName("sectionTitle")
        self.discovery_summary = QLabel("")
        self.discovery_summary.setObjectName("muted")
        self.refresh_agents_button = QPushButton("↻ Rescan agents")
        self.refresh_agents_button.setObjectName("ghostButton")
        self.refresh_agents_button.clicked.connect(self.refresh_agent_types)
        self.reset_button = QPushButton("Reset to defaults")
        self.reset_button.setObjectName("ghostButton")
        self.reset_button.clicked.connect(self.reset_requested.emit)
        heading.addWidget(title)
        heading.addStretch(1)
        heading.addWidget(self.discovery_summary)
        heading.addWidget(self.refresh_agents_button)
        heading.addWidget(self.reset_button)
        outer.addLayout(heading)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget(scroll)
        content_layout = QVBoxLayout(content)
        content_layout.setContentsMargins(2, 2, 8, 2)
        content_layout.setSpacing(12)

        # Ordered by how often they are needed: who runs, where, then the
        # rarely touched details (collapsed by default).
        self.agent_group = QGroupBox("Agents")
        self.agent_grid = QGridLayout(self.agent_group)
        self.agent_grid.setColumnStretch(0, 1)
        self.agent_grid.setColumnStretch(3, 2)
        self.agent_section = CollapsibleSection(
            "Agents", self.agent_group, subtitle="from the agents folder"
        )
        content_layout.addWidget(self.agent_section)
        self.world_section = CollapsibleSection("World", self._build_world_group())
        content_layout.addWidget(self.world_section)
        self.ros_group = CollapsibleSection(
            "Real-life robots", self._build_ros_group(), subtitle="ROS 2 TurtleBots"
        )
        content_layout.addWidget(self.ros_group)
        self.human_section = CollapsibleSection(
            "Human player", self._build_human_agent_group(), expanded=False,
            subtitle="optional, WASD / arrow keys",
        )
        content_layout.addWidget(self.human_section)
        self.advanced_section = CollapsibleSection(
            "Advanced", self._build_logging_group(), expanded=False,
            subtitle="focus position, logging, performance",
        )
        content_layout.addWidget(self.advanced_section)
        content_layout.addStretch(1)
        scroll.setWidget(content)
        outer.addWidget(scroll, 1)
        self.refresh_agent_types()
        self._environment_mode_changed()

    def _build_world_group(self) -> QGroupBox:
        group = QGroupBox("Environment")
        form = QFormLayout(group)
        self.environment_mode_combo = QComboBox(group)
        for label, value in ENVIRONMENT_MODES:
            self.environment_mode_combo.addItem(label, value)
        self.environment_mode_combo.setCurrentIndex(
            max(0, self.environment_mode_combo.findData(self._current_config.environment_mode))
        )
        self.environment_mode_combo.currentIndexChanged.connect(self._environment_mode_changed)
        # The backend is chosen with the switch in the command bar; the combo
        # stays as the single source of truth but is not shown twice.
        self.environment_mode_combo.setVisible(False)

        self.virtual_level_combo = QComboBox(group)
        for label, value in VIRTUAL_LEVELS:
            self.virtual_level_combo.addItem(label, value)
        self.virtual_level_combo.setCurrentIndex(
            max(0, self.virtual_level_combo.findData(self._current_config.virtual_level))
        )
        self.virtual_level_combo.currentIndexChanged.connect(self._virtual_level_changed)
        form.addRow("Level", self.virtual_level_combo)

        self.matrix_size_label = QLabel(group)
        self.matrix_size_label.setObjectName("muted")
        form.addRow("Size", self.matrix_size_label)

        focus_row = QWidget(group)
        focus_layout = QHBoxLayout(focus_row)
        focus_layout.setContentsMargins(0, 0, 0, 0)
        self.focus_x_spin = self._integer_spin(-10000, 10000, self._current_config.focus_position[0])
        self.focus_y_spin = self._integer_spin(-10000, 10000, self._current_config.focus_position[1])
        focus_layout.addWidget(QLabel("X"))
        focus_layout.addWidget(self.focus_x_spin)
        focus_layout.addSpacing(12)
        focus_layout.addWidget(QLabel("Y"))
        focus_layout.addWidget(self.focus_y_spin)
        focus_layout.addStretch(1)
        self._focus_row = focus_row
        self.los_spin = self._integer_spin(0, 1000, self._current_config.los)
        self.los_spin.setToolTip("How many cells an agent can see in each direction.")
        form.addRow("Line of sight (cells)", self.los_spin)
        return group

    def _build_ros_group(self) -> QGroupBox:
        group = QGroupBox("Real-life robots")
        form = QFormLayout(group)
        ros = self._current_config.ros
        self.ros_interface_combo = QComboBox(group)
        self.ros_interface_combo.addItem("iRobot Create actions (repository)", "irobot_actions")
        self.ros_interface_combo.addItem("Generic cmd_vel", "cmd_vel")
        self.ros_interface_combo.setCurrentIndex(
            max(0, self.ros_interface_combo.findData(ros.interface_mode))
        )
        self.ros_namespace_edit = QLineEdit(ros.namespace, group)
        self.ros_cmd_vel_edit = QLineEdit(ros.cmd_vel_topic, group)
        self.ros_drive_action_edit = QLineEdit(ros.drive_action_topic, group)
        self.ros_rotate_action_edit = QLineEdit(ros.rotate_action_topic, group)
        self.ros_odom_edit = QLineEdit(ros.odom_topic, group)
        self.ros_bumper_edit = QLineEdit(ros.bumper_topic, group)
        self.ros_node_prefix_edit = QLineEdit(ros.node_name_prefix, group)
        self.ros_linear_spin = self._double_spin(0.01, 3.0, ros.linear_speed, 3)
        self.ros_angular_spin = self._double_spin(0.05, 6.0, ros.angular_speed, 3)
        self.ros_cell_size_spin = self._double_spin(0.01, 10.0, ros.cell_size_m, 3)
        self.ros_timeout_spin = self._double_spin(0.1, 120.0, ros.command_timeout_s, 1)
        self.ros_heading_combo = QComboBox(group)
        for label, value in ROBOT_HEADINGS:
            self.ros_heading_combo.addItem(label, value)
        self.ros_heading_combo.setCurrentIndex(
            max(0, self.ros_heading_combo.findData(ros.initial_heading))
        )
        self.ros_turn_combo = QComboBox(group)
        for label, value in TURN_STRATEGIES:
            self.ros_turn_combo.addItem(label, value)
        self.ros_turn_combo.setCurrentIndex(
            max(0, self.ros_turn_combo.findData(ros.turn_strategy))
        )
        self.ros_return_check = QCheckBox(
            "After a bumper hit, reverse to the start cell before reporting the bump",
            group,
        )
        self.ros_return_check.setChecked(ros.return_on_bump)
        self.ros_settle_spin = self._double_spin(0.0, 10.0, ros.settle_time_s, 2)
        self.ros_dry_run_check = QCheckBox(
            "Dry run: simulate robot timing without ROS (for testing the pacing)",
            group,
        )
        self.ros_dry_run_check.setChecked(ros.dry_run)
        self.ros_domain_spin = QSpinBox(group)
        self.ros_domain_spin.setRange(-1, 232)
        self.ros_domain_spin.setSpecialValueText("from shell (ROS_DOMAIN_ID)")
        self.ros_domain_spin.setValue(ros.domain_id)
        self.ros_discovery_edit = QLineEdit(ros.discovery_server, group)
        self.ros_discovery_edit.setPlaceholderText(
            "empty = simple discovery / shell value; e.g. 192.168.0.42:11811 (RPi4)"
        )
        self.ros_super_client_check = QCheckBox(
            "Super client (see all robots' topics via the discovery server)", group
        )
        self.ros_super_client_check.setChecked(ros.super_client)
        self.ros_rmw_edit = QLineEdit(ros.rmw_implementation, group)
        self.ros_rmw_edit.setPlaceholderText("empty = shell value (rmw_fastrtps_cpp with a discovery server)")
        form.addRow(self.ros_dry_run_check)
        form.addRow("ROS domain ID", self.ros_domain_spin)
        form.addRow("Discovery server", self.ros_discovery_edit)
        form.addRow("Namespace template", self.ros_namespace_edit)
        form.addRow("Robot start heading", self.ros_heading_combo)
        note = QLabel(
            "Agent 1 drives tb1, agent 2 drives tb2, … Each agent waits until its "
            "robot has turned, driven and settled; the digital twin moves only "
            "after the robot has arrived."
        )
        note.setWordWrap(True)
        note.setObjectName("muted")
        form.addRow(note)

        details = QGroupBox("Robot details", group)
        details_form = QFormLayout(details)
        details_form.addRow(self.ros_super_client_check)
        details_form.addRow("RMW implementation", self.ros_rmw_edit)
        details_form.addRow("Control interface", self.ros_interface_combo)
        details_form.addRow("Velocity topic", self.ros_cmd_vel_edit)
        details_form.addRow("Drive action", self.ros_drive_action_edit)
        details_form.addRow("Rotate action", self.ros_rotate_action_edit)
        details_form.addRow("Odometry topic", self.ros_odom_edit)
        details_form.addRow("Bumper topic", self.ros_bumper_edit)
        details_form.addRow("Node prefix", self.ros_node_prefix_edit)
        details_form.addRow("Linear speed (m/s)", self.ros_linear_spin)
        details_form.addRow("Angular speed (rad/s)", self.ros_angular_spin)
        details_form.addRow("Grid cell size (m)", self.ros_cell_size_spin)
        details_form.addRow("Command timeout (s)", self.ros_timeout_spin)
        details_form.addRow("Turning", self.ros_turn_combo)
        details_form.addRow("Settle time after a move (s)", self.ros_settle_spin)
        details_form.addRow(self.ros_return_check)
        self.ros_details_section = CollapsibleSection(
            "Topics, speeds and timing", details, expanded=False,
            subtitle="defaults match the lab setup",
        )
        form.addRow(self.ros_details_section)
        self.ros_interface_combo.currentIndexChanged.connect(self._ros_interface_changed)
        return group

    def _ros_interface_changed(self) -> None:
        action_mode = self.ros_interface_combo.currentData() == "irobot_actions"
        self.ros_cmd_vel_edit.setEnabled(not action_mode)
        self.ros_drive_action_edit.setEnabled(action_mode)
        self.ros_rotate_action_edit.setEnabled(action_mode)

    def _build_human_agent_group(self) -> QGroupBox:
        self.human_group = QGroupBox("Human-Controlled Agent")
        form = QFormLayout(self.human_group)
        self.human_enabled_check = QCheckBox(
            "Add a human-controlled agent to normal virtual simulations",
            self.human_group,
        )
        self.human_enabled_check.setChecked(self._current_config.human_agent_enabled)
        self.human_name_edit = QLineEdit(self._current_config.human_agent_name, self.human_group)
        self.human_name_edit.setPlaceholderText("Human Player")
        self.human_name_edit.setEnabled(self.human_enabled_check.isChecked())
        self.human_enabled_check.toggled.connect(self.human_name_edit.setEnabled)
        form.addRow(self.human_enabled_check)
        form.addRow("Name", self.human_name_edit)
        controls = QLabel("Controls: WASD or arrow keys")
        controls.setObjectName("muted")
        form.addRow(controls)
        return self.human_group

    def _build_logging_group(self) -> QGroupBox:
        group = QGroupBox("Advanced")
        form = QFormLayout(group)
        form.addRow("ACT-R focus position", self._focus_row)
        self.print_middleman_check = QCheckBox("Print Middleman actions to stdout", group)
        self.print_middleman_check.setChecked(self._current_config.print_middleman)
        form.addRow(self.print_middleman_check)
        self.print_agent_actions_check = QCheckBox("Print agent actions by default", group)
        self.print_agent_actions_check.setChecked(self._current_config.print_agent_actions)
        form.addRow(self.print_agent_actions_check)
        self.experimental_pyactr_boost_check = QCheckBox(
            "pyactr performance boost (recommended)", group
        )
        self.experimental_pyactr_boost_check.setChecked(
            self._current_config.experimental_pyactr_performance_boost
        )
        self.experimental_pyactr_boost_check.setToolTip(
            "On by default. Activates reversible overrides from pyactr_overrides for the next "
            "simulation (cached chunk parser, indexed retrieval, goal-state prefilter). "
            "If they cannot be applied, the run falls back to plain pyactr automatically."
        )
        form.addRow(self.experimental_pyactr_boost_check)
        return group

    def _environment_mode_changed(self) -> None:
        ros_mode = self.environment_mode_combo.currentData() == "ros"
        self.environment_mode_changed.emit(str(self.environment_mode_combo.currentData()))
        self.ros_group.setVisible(ros_mode)
        self.virtual_level_combo.setEnabled(True)
        self._virtual_level_changed()
        self.human_section.setEnabled(not ros_mode)
        if ros_mode:
            self.human_enabled_check.setChecked(False)
        self._ros_interface_changed()

    def set_environment_mode(self, mode: str) -> None:
        index = self.environment_mode_combo.findData(mode)
        if index >= 0 and index != self.environment_mode_combo.currentIndex():
            self.environment_mode_combo.setCurrentIndex(index)

    def set_virtual_level(self, level: str) -> None:
        index = self.virtual_level_combo.findData(level)
        if index >= 0 and index != self.virtual_level_combo.currentIndex():
            self.virtual_level_combo.setCurrentIndex(index)

    def set_custom_level(self, layout: dict) -> None:
        self.custom_level = normalize_custom_level(layout)
        self._virtual_level_changed()

    def _virtual_level_changed(self) -> None:
        level = str(self.virtual_level_combo.currentData())
        height, width = level_dimensions(level, self.custom_level)
        source = "Level Editor" if level == "custom_grid" else "Level Builder"
        self.matrix_size_label.setText(f"{width} × {height} (defined by {source})")
        self.level_changed.emit(level)

    def refresh_agent_types(self) -> None:
        previous = {
            name: (row.count.value(), row.print_actions.isChecked())
            for name, row in self._agent_rows.items()
        }
        self._clear_grid()
        self._agent_rows.clear()
        infos = self.discovery.discover()
        for column, text in enumerate(("Agent model", "Count", "Log actions", "Adapter status")):
            label = QLabel(text)
            label.setObjectName("muted")
            self.agent_grid.addWidget(label, 0, column)
        usable_count = 0
        for row_index, info in enumerate(infos, start=1):
            name_label = QLabel(info.name)
            if info.model_error:
                name_label.setToolTip(info.model_error)
            count = self._integer_spin(0, 999, 1)
            print_actions = QCheckBox()
            configured = self._current_config.agent_type_config.get(info.name)
            if info.name in previous:
                count.setValue(previous[info.name][0])
                print_actions.setChecked(previous[info.name][1])
            elif configured is not None:
                count.setValue(configured.count)
                print_actions.setChecked(configured.print_agent_actions)
            else:
                count.setValue(1)
                print_actions.setChecked(self._current_config.print_agent_actions)
            status = QLabel()
            if not info.model_available:
                status.setText("Model could not be loaded")
                status.setProperty("status", "error")
                status.setToolTip(info.model_error or "Unknown model error")
                count.setEnabled(False)
                print_actions.setEnabled(False)
            elif info.adapter_error:
                status.setText("Adapter is invalid — start blocked")
                status.setProperty("status", "error")
                status.setToolTip(info.adapter_error)
                count.setEnabled(False)
                print_actions.setEnabled(False)
            elif info.adapter_available:
                usable_count += 1
                status.setText(f"Available: {info.adapter_class_name}")
                status.setProperty("status", "ok")
            else:
                usable_count += 1
                status.setText("Not present — no-op adapter will be used")
                status.setProperty("status", "warning")
            self.agent_grid.addWidget(name_label, row_index, 0)
            self.agent_grid.addWidget(count, row_index, 1)
            self.agent_grid.addWidget(print_actions, row_index, 2)
            self.agent_grid.addWidget(status, row_index, 3)
            self._agent_rows[info.name] = _AgentRow(info, count, print_actions, status)
        if not infos:
            self.agent_grid.addWidget(QLabel("No agent models were found."), 1, 0, 1, 4)
        self.discovery_summary.setText(f"{usable_count} usable model{'s' if usable_count != 1 else ''} detected")
        self.agents_changed.emit()

    def collect_config(self, *, execution_mode: str, speed_factor: float) -> SimulationConfig:
        config = SimulationConfig(
            focus_position=(self.focus_x_spin.value(), self.focus_y_spin.value()),
            print_middleman=self.print_middleman_check.isChecked(),
            speed_factor=float(speed_factor),
            print_agent_actions=self.print_agent_actions_check.isChecked(),
            experimental_pyactr_performance_boost=(
                self.experimental_pyactr_boost_check.isChecked()
            ),
            los=self.los_spin.value(),
            execution_mode=execution_mode,
            environment_mode=str(self.environment_mode_combo.currentData()),
            virtual_level=str(self.virtual_level_combo.currentData()),
            ros=RosConfig(
                interface_mode=str(self.ros_interface_combo.currentData()),
                namespace=self.ros_namespace_edit.text().strip() or "/tb{index}",
                cmd_vel_topic=self.ros_cmd_vel_edit.text().strip() or "cmd_vel",
                drive_action_topic=self.ros_drive_action_edit.text().strip() or "drive_distance",
                rotate_action_topic=self.ros_rotate_action_edit.text().strip() or "rotate_angle",
                odom_topic=self.ros_odom_edit.text().strip() or "odom",
                bumper_topic=self.ros_bumper_edit.text().strip() or "hazard_detection",
                node_name_prefix=self.ros_node_prefix_edit.text().strip() or "actr_turtle_bridge",
                linear_speed=self.ros_linear_spin.value(),
                angular_speed=self.ros_angular_spin.value(),
                cell_size_m=self.ros_cell_size_spin.value(),
                command_timeout_s=self.ros_timeout_spin.value(),
                initial_heading=str(self.ros_heading_combo.currentData()),
                turn_strategy=str(self.ros_turn_combo.currentData()),
                return_on_bump=self.ros_return_check.isChecked(),
                dry_run=self.ros_dry_run_check.isChecked(),
                settle_time_s=self.ros_settle_spin.value(),
                domain_id=self.ros_domain_spin.value(),
                discovery_server=self.ros_discovery_edit.text().strip(),
                super_client=self.ros_super_client_check.isChecked(),
                rmw_implementation=self.ros_rmw_edit.text().strip(),
            ),
            custom_level=normalize_custom_level(self.custom_level),
            human_agent_enabled=self.human_enabled_check.isChecked(),
            human_agent_name=self.human_name_edit.text().strip() or "Human Player",
            agent_type_config={
                name: AgentTypeConfig(
                    count=row.count.value(),
                    print_agent_actions=row.print_actions.isChecked(),
                )
                for name, row in self._agent_rows.items()
                # Disabled types (count 0) are kept so the choice survives a restart.
                if row.info.model_available and row.info.adapter_error is None
            },
        )
        config.validate()
        return config

    def apply_config(self, config: SimulationConfig) -> None:
        self._current_config = config
        self.environment_mode_combo.setCurrentIndex(max(0, self.environment_mode_combo.findData(config.environment_mode)))
        self.virtual_level_combo.setCurrentIndex(max(0, self.virtual_level_combo.findData(config.virtual_level)))
        self.focus_x_spin.setValue(config.focus_position[0])
        self.focus_y_spin.setValue(config.focus_position[1])
        self.los_spin.setValue(config.los)
        self.ros_interface_combo.setCurrentIndex(max(0, self.ros_interface_combo.findData(config.ros.interface_mode)))
        self.ros_namespace_edit.setText(config.ros.namespace)
        self.ros_cmd_vel_edit.setText(config.ros.cmd_vel_topic)
        self.ros_drive_action_edit.setText(config.ros.drive_action_topic)
        self.ros_rotate_action_edit.setText(config.ros.rotate_action_topic)
        self.ros_odom_edit.setText(config.ros.odom_topic)
        self.ros_bumper_edit.setText(config.ros.bumper_topic)
        self.ros_node_prefix_edit.setText(config.ros.node_name_prefix)
        self.ros_linear_spin.setValue(config.ros.linear_speed)
        self.ros_angular_spin.setValue(config.ros.angular_speed)
        self.ros_cell_size_spin.setValue(config.ros.cell_size_m)
        self.ros_timeout_spin.setValue(config.ros.command_timeout_s)
        self.ros_heading_combo.setCurrentIndex(max(0, self.ros_heading_combo.findData(config.ros.initial_heading)))
        self.ros_turn_combo.setCurrentIndex(max(0, self.ros_turn_combo.findData(config.ros.turn_strategy)))
        self.ros_return_check.setChecked(config.ros.return_on_bump)
        self.ros_dry_run_check.setChecked(config.ros.dry_run)
        self.ros_settle_spin.setValue(config.ros.settle_time_s)
        self.ros_domain_spin.setValue(config.ros.domain_id)
        self.ros_discovery_edit.setText(config.ros.discovery_server)
        self.ros_super_client_check.setChecked(config.ros.super_client)
        self.ros_rmw_edit.setText(config.ros.rmw_implementation)
        self.custom_level = normalize_custom_level(config.custom_level)
        self.human_enabled_check.setChecked(config.human_agent_enabled)
        self.human_name_edit.setText(config.human_agent_name)
        self.print_middleman_check.setChecked(config.print_middleman)
        self.print_agent_actions_check.setChecked(config.print_agent_actions)
        self.experimental_pyactr_boost_check.setChecked(
            config.experimental_pyactr_performance_boost
        )
        self.refresh_agent_types()
        self._environment_mode_changed()

    def set_runtime_locked(self, locked: bool) -> None:
        for widget in (
            self.environment_mode_combo,
            self.virtual_level_combo,
            self.focus_x_spin,
            self.focus_y_spin,
            self.los_spin,
            self.ros_group,
            self.human_group,
            self.print_middleman_check,
            self.print_agent_actions_check,
            self.experimental_pyactr_boost_check,
            self.refresh_agents_button,
        ):
            widget.setEnabled(not locked)
        for row in self._agent_rows.values():
            usable = row.info.model_available and row.info.adapter_error is None
            row.count.setEnabled(not locked and usable)
            row.print_actions.setEnabled(not locked and usable)
        if not locked:
            self._environment_mode_changed()

    @staticmethod
    def _integer_spin(minimum: int, maximum: int, value: int) -> QSpinBox:
        spin = QSpinBox()
        spin.setRange(minimum, maximum)
        spin.setValue(value)
        return spin

    @staticmethod
    def _double_spin(minimum: float, maximum: float, value: float, decimals: int) -> QDoubleSpinBox:
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(decimals)
        spin.setValue(value)
        return spin

    def _clear_grid(self) -> None:
        while self.agent_grid.count():
            item = self.agent_grid.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
