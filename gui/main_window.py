"""Unified shell for simulation control and advanced agent analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from PyQt6.QtCore import QTimer, QStringListModel, Qt, pyqtSignal
from PyQt6.QtGui import QCloseEvent, QIcon, QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QComboBox,
    QCompleter,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QSplitter,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
)

from gui.agent_analysis_view import AgentAnalysisView
from gui.background_tasks import BackgroundTaskManager, TaskProgressWidget
from gui.environment_view import EnvironmentView
from gui.human_input_controller import HumanInputController
from gui.jump_progress_dialog import JumpProgressDialog
from gui.level_editor_view import LevelEditorView
from gui.mode_toggle import ExecutionModeToggle, SimulationBackendToggle
from gui.resources import application_icon_path
from gui.multi_simulation_view import MultiSimulationRunView
from gui.simulation_config_view import SimulationConfigView
from gui.step_log_view import StepLogView
from simulation.config.models import (
    REAL_LIFE_MAX_SPEED_FACTOR,
    SPEED_PRESETS,
    SimulationConfig,
)


class SimulationMainWindow(QMainWindow):
    """Single-window UI with coalesced, visibility-aware runtime refreshes."""

    refresh_requested = pyqtSignal()
    AUTOMATIC_REFRESH_INTERVAL_MS = 50
    IDLE_REFRESH_INTERVAL_MS = 0

    def __init__(self, tracer: Any, simulation: Any, parent=None) -> None:
        super().__init__(parent)
        self.tracer = tracer
        self.simulation = simulation
        self._known_jump_agents: tuple[str, ...] = ()
        self._known_production_key: tuple[str | None, tuple[str, ...]] = (
            None,
            (),
        )
        self.jump_dialog: JumpProgressDialog | None = None
        self._refresh_pending = False
        self._refresh_timer = QTimer(self)
        self._refresh_timer.setSingleShot(True)
        self._refresh_timer.timeout.connect(self._perform_scheduled_refresh)
        self.human_input_controller = HumanInputController(
            self.simulation,
            enabled_predicate=self._human_controls_active,
            parent=self,
        )
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self.human_input_controller)
        self.setWindowTitle("ACT-R Multi-Agent Simulation")
        self.refresh_requested.connect(self.request_refresh)
        icon_path = application_icon_path()
        if icon_path.exists():
            self.setWindowIcon(QIcon(str(icon_path)))
        self.setMinimumSize(1280, 800)

        root = QFrame(self)
        root.setObjectName("appRoot")
        shell_layout = QHBoxLayout(root)
        shell_layout.setContentsMargins(0, 0, 0, 0)
        shell_layout.setSpacing(0)
        self.setCentralWidget(root)
        main_column = QFrame(root)
        main_column.setObjectName("mainColumn")
        root_layout = QVBoxLayout(main_column)
        root_layout.setContentsMargins(14, 12, 14, 6)
        root_layout.setSpacing(10)

        self.background_task_progress = TaskProgressWidget(self)
        self.statusBar().addWidget(self.background_task_progress, 0)
        self.background_tasks = BackgroundTaskManager(
            self.background_task_progress, self
        )
        self.background_tasks.task_failed.connect(
            lambda message: self.statusBar().showMessage(message, 8000)
        )

        root_layout.addWidget(self._build_command_bar())

        self.content_stack = QStackedWidget(root)
        simulation_tab = QFrame(self.content_stack)
        simulation_layout = QVBoxLayout(simulation_tab)
        simulation_layout.setContentsMargins(0, 0, 0, 0)
        simulation_layout.setSpacing(0)
        simulation_layout.addWidget(self._build_simulation_splitter())
        self.content_stack.addWidget(simulation_tab)

        self.analysis_view = AgentAnalysisView(
            self.simulation,
            self.content_stack,
            task_manager=self.background_tasks,
        )
        self.content_stack.addWidget(self.analysis_view)
        self.multi_run_view = MultiSimulationRunView(
            self.simulation,
            self.content_stack,
        )
        self.multi_run_view.set_config_provider(self._collect_current_config)
        self.content_stack.addWidget(self.multi_run_view)
        self.content_stack.currentChanged.connect(self._visible_view_changed)
        self.left_tabs.currentChanged.connect(self._visible_view_changed)
        root_layout.addWidget(self.content_stack, 1)
        shell_layout.addWidget(self._build_navigation_rail())
        shell_layout.addWidget(main_column, 1)

        self.config_view.reset_requested.connect(
            self._reset_default_settings
        )
        self.config_view.environment_mode_changed.connect(
            self._config_backend_changed
        )
        self.config_view.level_changed.connect(self._level_selection_changed)
        self._level_selection_changed(
            str(self.config_view.virtual_level_combo.currentData())
        )
        self.environment_view.robot_panel.emergency_stop_requested.connect(
            self._emergency_stop
        )
        # A slow wall-clock tick keeps the robot panel live while every
        # agent waits for its robot (no ACT-R events, hence no refreshes).
        self._robot_panel_timer = QTimer(self)
        self._robot_panel_timer.setInterval(250)
        self._robot_panel_timer.timeout.connect(self._robot_panel_tick)
        self._robot_panel_timer.start()

        self.statusBar().showMessage(
            "Review the configuration and start the simulation."
        )
        QShortcut(
            QKeySequence(Qt.Key.Key_Space),
            self,
            activated=self._trigger_step,
        )
        QShortcut(
            QKeySequence("F11"),
            self,
            activated=self.toggle_fullscreen,
        )
        QShortcut(QKeySequence("Ctrl+Q"), self, activated=self.close)
        QShortcut(
            QKeySequence(Qt.Key.Key_Escape),
            self,
            activated=self._leave_fullscreen,
        )
        self.refresh()

    def _human_controls_active(self) -> bool:
        """Enable movement only while the interactive Environment page is visible."""
        return (
            hasattr(self, "content_stack")
            and self.content_stack.currentIndex() == 0
            and hasattr(self, "left_tabs")
            and self.left_tabs.currentWidget() is self.environment_view
        )

    def _build_navigation_rail(self) -> QFrame:
        """Slim vertical rail: the three workspaces, always in the same place."""
        frame = QFrame(self)
        frame.setObjectName("navRail")
        frame.setFixedWidth(92)
        layout = QVBoxLayout(frame)
        layout.setContentsMargins(8, 14, 8, 14)
        layout.setSpacing(6)
        logo = QLabel("ACT-R")
        logo.setObjectName("railLogo")
        logo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(logo)
        layout.addSpacing(10)
        self.navigation_group = QButtonGroup(self)
        self.navigation_group.setExclusive(True)
        self.simulation_nav_button = QPushButton("▶\nSimulate", frame)
        self.analysis_nav_button = QPushButton("◈\nAnalyze", frame)
        self.multi_run_nav_button = QPushButton("☰\nBatch runs", frame)
        tips = (
            "Run and watch the simulation, inspect agents live",
            "State graphs, buffer interactions and memory of an agent model",
            "Run many simulations unattended and compare them",
        )
        for index, button in enumerate(
            (
                self.simulation_nav_button,
                self.analysis_nav_button,
                self.multi_run_nav_button,
            )
        ):
            button.setObjectName("railButton")
            button.setCheckable(True)
            button.setFixedHeight(64)
            button.setToolTip(tips[index])
            self.navigation_group.addButton(button, index)
            layout.addWidget(button)
        layout.addStretch(1)
        self.simulation_nav_button.setChecked(True)
        self.navigation_group.idClicked.connect(
            self.content_stack.setCurrentIndex
        )
        self.content_stack.currentChanged.connect(
            lambda index: self.navigation_group.button(index).setChecked(True)
        )
        return frame

    def _build_simulation_splitter(self) -> QSplitter:
        splitter = QSplitter(Qt.Orientation.Horizontal, self)
        splitter.setChildrenCollapsible(False)

        self.left_tabs = QTabWidget(splitter)
        self.environment_view = EnvironmentView(self.left_tabs)
        self.config_view = SimulationConfigView(
            self.simulation.config,
            self.left_tabs,
        )
        self.level_editor = LevelEditorView(
            self.simulation.config.custom_level, self.left_tabs
        )
        self.level_editor.layout_changed.connect(self._custom_level_changed)
        self.level_editor.start_requested.connect(self._start_custom_grid)
        # Workflow order: set up → (optionally) draw a level → watch it run.
        self.left_tabs.setObjectName("workflowTabs")
        self.left_tabs.addTab(self.config_view, "Setup")
        self.left_tabs.addTab(self.level_editor, "Level editor")
        self.left_tabs.addTab(self.environment_view, "Live world")
        self.left_tabs.setCurrentWidget(self.config_view)

        inspector_column = QFrame(splitter)
        inspector_layout = QVBoxLayout(inspector_column)
        inspector_layout.setContentsMargins(0, 0, 0, 0)
        inspector_layout.setSpacing(8)
        self.step_log_view = StepLogView(
            self.tracer,
            self.simulation,
            inspector_column,
            task_manager=self.background_tasks,
        )
        inspector_layout.addWidget(self.step_log_view, 1)
        inspector_layout.addWidget(self._build_jump_bar())
        splitter.addWidget(self.left_tabs)
        splitter.addWidget(inspector_column)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 7)
        splitter.setSizes([650, 1050])
        return splitter

    def _build_command_bar(self) -> QFrame:
        """One row: what runs where, transport controls, live status."""
        frame = QFrame(self)
        frame.setObjectName("commandBar")
        layout = QHBoxLayout(frame)
        layout.setContentsMargins(14, 8, 10, 8)
        layout.setSpacing(10)

        self.backend_toggle = SimulationBackendToggle(
            self.simulation.config.environment_mode, frame
        )
        self.backend_toggle.setToolTip(
            "Digital: virtual world only. Real life: each agent drives a TurtleBot."
        )
        self.backend_toggle.backend_changed.connect(self._backend_toggled)
        layout.addWidget(self.backend_toggle)
        layout.addWidget(self._separator(frame))

        self.start_button = QPushButton("▶  Start")
        self.start_button.setObjectName("primaryButton")
        self.start_button.setMinimumWidth(112)
        self.start_button.clicked.connect(self._start_simulation)
        layout.addWidget(self.start_button)
        self.pause_button = QPushButton("⏸  Pause")
        self.pause_button.setMinimumWidth(104)
        self.pause_button.clicked.connect(self._toggle_pause)
        layout.addWidget(self.pause_button)
        self.step_button = QPushButton("⏭  Step")
        self.step_button.setToolTip("Execute one step (Space)")
        self.step_button.clicked.connect(self._trigger_step)
        layout.addWidget(self.step_button)

        self.mode_toggle = ExecutionModeToggle(
            self.simulation.config.execution_mode, frame
        )
        self.mode_toggle.setToolTip(
            "Step: advance with the Step button or Space. Automatic: run continuously."
        )
        self.mode_toggle.mode_changed.connect(self._mode_changed)
        layout.addWidget(self.mode_toggle)

        self.speed_slider = QSlider(Qt.Orientation.Horizontal, frame)
        self.speed_slider.setRange(0, len(SPEED_PRESETS) - 1)
        self.speed_slider.setSingleStep(1)
        self.speed_slider.setPageStep(1)
        self.speed_slider.setMinimumWidth(90)
        self.speed_slider.setMaximumWidth(140)
        self.speed_slider.setToolTip(
            "Speed in Automatic mode: 1/4 Realtime · 1/2 Realtime · Realtime · 2x Realtime · ASAP"
        )
        self.speed_value = QLabel("")
        self.speed_value.setObjectName("chip")
        self.speed_value.setMinimumWidth(80)
        self.speed_value.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.speed_slider.setValue(
            self._speed_index(self.simulation.config.speed_factor)
        )
        self.speed_slider.valueChanged.connect(self._speed_changed)
        self._update_speed_label()
        layout.addWidget(self.speed_slider)
        layout.addWidget(self.speed_value)

        layout.addStretch(1)
        self.state_value = QLabel("Not started")
        self.state_value.setObjectName("stateChip")
        self.state_value.setProperty("state", "idle")
        self.time_value = QLabel("Time 0.00")
        self.time_value.setObjectName("chip")
        self.agent_value = QLabel("0 agents")
        self.agent_value.setObjectName("chip")
        layout.addWidget(self.state_value)
        layout.addWidget(self.time_value)
        layout.addWidget(self.agent_value)

        self.export_button = QPushButton("⤓  Export")
        self.export_button.setObjectName("ghostButton")
        self.export_button.setToolTip(
            "Save the complete history (timeline, buffers, memory, settings) as ZIP"
        )
        self.export_button.clicked.connect(self._export_history)
        layout.addWidget(self.export_button)
        return frame

    @staticmethod
    def _separator(parent) -> QFrame:
        line = QFrame(parent)
        line.setObjectName("vSeparator")
        line.setFixedWidth(1)
        line.setFixedHeight(30)
        return line

    def _build_jump_bar(self) -> QFrame:
        jump_group = QFrame(self)
        jump_group.setObjectName("jumpBar")
        jump_controls = QHBoxLayout(jump_group)
        jump_controls.setContentsMargins(12, 8, 12, 8)
        jump_title = QLabel("Run until")
        jump_title.setObjectName("groupTitle")
        jump_title.setToolTip(
            "Run automatically until the chosen agent fires the chosen production."
        )
        jump_controls.addWidget(jump_title)
        jump_controls.setSpacing(7)
        agent_label = QLabel("agent")
        agent_label.setObjectName("muted")
        jump_controls.addWidget(agent_label)
        self.jump_agent_combo = QComboBox(jump_group)
        self.jump_agent_combo.setMinimumWidth(135)
        self.jump_agent_combo.currentIndexChanged.connect(
            self._jump_agent_changed
        )
        jump_controls.addWidget(self.jump_agent_combo)
        production_label = QLabel("fires")
        production_label.setObjectName("muted")
        jump_controls.addWidget(production_label)
        self.jump_input = QComboBox(jump_group)
        self.jump_input.setEditable(True)
        self.jump_input.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self.jump_input.setMinimumWidth(180)
        self.jump_input.setMaximumWidth(280)
        self.production_completion_model = QStringListModel(self)
        self.production_completer = QCompleter(
            self.production_completion_model, self
        )
        self.production_completer.setCaseSensitivity(
            Qt.CaseSensitivity.CaseInsensitive
        )
        self.production_completer.setFilterMode(Qt.MatchFlag.MatchContains)
        self.jump_input.setCompleter(self.production_completer)
        line_edit = self.jump_input.lineEdit()
        if line_edit is not None:
            line_edit.setPlaceholderText("Select an agent first")
            line_edit.returnPressed.connect(self._trigger_jump)
        self.jump_input.setEnabled(False)
        jump_controls.addWidget(self.jump_input, 1)
        self.jump_button = QPushButton("⤳ Jump")
        self.jump_button.clicked.connect(self._trigger_jump)
        self.jump_button.setEnabled(False)
        jump_controls.addWidget(self.jump_button)
        return jump_group


    def set_environment(self, environment: Any) -> None:
        self.environment_view.set_environment(environment)
        self.refresh()

    def request_refresh(self) -> None:
        """Coalesce event-driven updates instead of repainting every ACT-R event."""
        self._refresh_pending = True
        if self._refresh_timer.isActive():
            return
        automatic_running = (
            str(getattr(self.simulation, "execution_mode", "single"))
            == "automatic"
            and str(getattr(self.simulation, "run_state", "not_started"))
            == "running"
        )
        interval = (
            self.AUTOMATIC_REFRESH_INTERVAL_MS
            if automatic_running
            else self.IDLE_REFRESH_INTERVAL_MS
        )
        self._refresh_timer.start(interval)

    def _perform_scheduled_refresh(self) -> None:
        if not self._refresh_pending:
            return
        self._refresh_pending = False
        self.refresh(force=False)

    def _visible_view_changed(self, *_args) -> None:
        """Paint the newly selected page first, then load only that page."""
        QTimer.singleShot(0, lambda: self.refresh(force=True))

    def refresh(self, *, force: bool = True) -> None:
        if force and self._refresh_timer.isActive():
            self._refresh_timer.stop()
        if force:
            self._refresh_pending = False

        # Runtime views are mutually exclusive. Hidden graphs and tables must
        # not consume time while Automatic continues in the GUI event loop.
        current_page = self.content_stack.currentIndex()
        if current_page == 0:
            if self.left_tabs.currentWidget() is self.environment_view:
                self.environment_view.refresh()
            self.step_log_view.refresh(force=force)
        elif current_page == 1:
            self.analysis_view.refresh(force=force)
        elif current_page == 2:
            self.multi_run_view.refresh()

        initialized = bool(getattr(self.simulation, "initialized", False))
        run_state = str(
            getattr(self.simulation, "run_state", "not_started")
        )
        mode = (
            str(getattr(self.simulation, "execution_mode", "single"))
            if initialized
            else self.mode_toggle.mode()
        )
        jumping = bool(getattr(self.simulation, "jumping", False))

        time_text = (
            f"Time {float(getattr(self.simulation, 'global_sim_time', 0.0)):.2f}"
        )
        if initialized and getattr(self.simulation, "real_life_wall_started", None):
            holds = len(getattr(self.simulation, "_motion_holds", {}) or {})
            time_text += f" · {holds} robot(s) moving" if holds else " · robots idle"
        self.time_value.setText(time_text)
        agent_count = len(getattr(self.simulation, "spatial_agents", []))
        self.agent_value.setText(
            f"{agent_count} agent{'s' if agent_count != 1 else ''}"
        )
        state_text = self._state_label(run_state, mode)
        if initialized and run_state == "running" and getattr(
            self.simulation, "waiting_for_robots", False
        ):
            state_text = "Waiting for TurtleBots"
        self.state_value.setText(state_text)
        chip_state = {
            "running": "running", "paused": "paused", "finished": "done",
            "stopped": "done",
        }.get(run_state, "idle")
        if self.state_value.property("state") != chip_state:
            self.state_value.setProperty("state", chip_state)
            self.state_value.style().unpolish(self.state_value)
            self.state_value.style().polish(self.state_value)

        self.start_button.setText("↻  Restart" if initialized else "▶  Start")
        self.pause_button.setEnabled(
            initialized and run_state not in {"finished", "stopped"}
        )
        self.pause_button.setText(
            "▶  Resume"
            if run_state == "paused"
            else ("■  Stop jump" if jumping else "⏸  Pause")
        )
        self.step_button.setEnabled(
            initialized
            and run_state == "running"
            and mode == "single"
            and not jumping
        )
        self.export_button.setEnabled(initialized)

        if initialized and self.mode_toggle.mode() != mode:
            self.mode_toggle.set_mode(mode, emit=False)

        self._refresh_jump_options()
        self._update_jump_control_state()

        if self.jump_dialog is not None and self.jump_dialog.isVisible():
            self.jump_dialog.refresh()

        if jumping:
            target = getattr(self.simulation, "jump_target", "") or ""
            self.statusBar().showMessage(
                f"Running until production '{target}' fires."
            )
        elif getattr(self.simulation, "last_error", None):
            self.statusBar().showMessage(
                str(self.simulation.last_error),
                10000,
            )

    def _start_simulation(self) -> None:
        if self.simulation.initialized:
            answer = QMessageBox.question(
                self,
                "Restart Simulation",
                "Restarting discards the current in-memory history. "
                "Export it first if needed. Continue?",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        try:
            config = self._collect_current_config()
            self.simulation.start_simulation(config)
            self.left_tabs.setCurrentWidget(self.environment_view)
            self.content_stack.setCurrentIndex(0)
            self.environment_view.canvas.setFocus()
            self.simulation_nav_button.setChecked(True)
            message = "Simulation started. Space executes one step in Step mode."
            if config.human_agent_enabled:
                message += " Move the human agent with WASD or the arrow keys."
            self.statusBar().showMessage(message, 8000)
        except Exception as exc:
            self.report_error(
                "Simulation could not be started",
                str(exc),
            )
        self.refresh()

    def _toggle_pause(self) -> None:
        if self.simulation.run_state == "paused":
            self.simulation.resume()
            self.statusBar().showMessage("Simulation resumed", 2500)
        else:
            self.simulation.pause()
            self.statusBar().showMessage("Simulation paused", 2500)
        self.refresh()

    def _trigger_step(self) -> None:
        focus = self.focusWidget()
        if isinstance(focus, (QLineEdit, QComboBox, QSlider)) or (
            focus is not None and self.config_view.isAncestorOf(focus)
        ):
            return
        try:
            if self.simulation.step_once():
                self.statusBar().showMessage("Step executed", 1800)
            elif self.simulation.initialized:
                self.statusBar().showMessage(
                    "Step is available only while Step mode is active "
                    "and running.",
                    3500,
                )
        except Exception as exc:
            self.report_error("Simulation error", str(exc))
        self.refresh()

    def _trigger_jump(self) -> None:
        agent_name = self.jump_agent_combo.currentData()
        if not agent_name:
            QMessageBox.warning(
                self,
                "Select an agent",
                "Select the runtime agent before choosing a production.",
            )
            return
        target = self.jump_input.currentText().strip()
        available = self.simulation.get_production_names(agent_name)
        canonical = next(
            (
                name
                for name in available
                if name.casefold() == target.casefold()
            ),
            None,
        )
        if canonical is None:
            QMessageBox.warning(
                self,
                "Unknown production",
                "Choose a production from the selected agent's "
                "autocomplete list.",
            )
            return
        target = canonical

        analysis = self.analysis_view.analysis_for_agent(agent_name)
        if analysis is None:
            answer = QMessageBox.warning(
                self,
                "Reachability unavailable",
                "The static agent analysis could not be loaded. The jump "
                "can still run, but no prerequisite path can be verified.",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        else:
            production = analysis.production(target)
            path = analysis.path_to_production(target)
            if production is None or not production.reachable or path is None:
                answer = QMessageBox.warning(
                    self,
                    "Production may be unreachable",
                    "Agent Analysis found no statically reachable path from "
                    "the initial buffer state to this production. Adapter "
                    "side effects may still make it reachable. Continue?",
                    QMessageBox.StandardButton.Yes
                    | QMessageBox.StandardButton.Cancel,
                    QMessageBox.StandardButton.Cancel,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return

        if analysis is not None:
            if self.jump_dialog is not None:
                self.jump_dialog.close()
            self.jump_dialog = JumpProgressDialog(
                analysis=analysis,
                tracer=self.tracer,
                agent_name=agent_name,
                target_production=target,
                start_record_index=self._jump_progress_start_index(
                    agent_name,
                    target,
                ),
                parent=self,
                task_manager=self.background_tasks,
            )
            self.jump_dialog.show()
            self.jump_dialog.raise_()

        self.simulation.start_jump(target, agent_name)
        self.refresh()

    def _jump_progress_start_index(
        self,
        agent_name: str,
        target_production: str,
    ) -> int:
        """Start after the last target firing, retaining the current cycle path."""
        records = list(getattr(self.tracer, "records", []))
        last_target_index = -1
        for index, record in enumerate(records):
            if str(record.get("agent_name", "")) != agent_name:
                continue
            if str(record.get("type", "")).upper() != "PROCEDURAL":
                continue
            event = str(record.get("event", "")).strip()
            prefix = "RULE FIRED:"
            fired = (
                event[len(prefix) :].strip()
                if event.upper().startswith(prefix)
                else event
            )
            if fired.casefold() == target_production.casefold():
                last_target_index = index
        return last_target_index + 1

    def _mode_changed(self, mode: str) -> None:
        if self.simulation.initialized:
            self.simulation.set_execution_mode(mode)
            self.statusBar().showMessage(
                "Mode: Automatic" if mode == "automatic" else "Mode: Step",
                2500,
            )
        self._persist_current_settings()
        self.refresh()

    def _speed_changed(self, _index: int) -> None:
        self._update_speed_label()
        speed_factor = self._selected_speed_factor()
        if self.simulation.initialized:
            self.simulation.set_speed_factor(speed_factor)
        self._persist_current_settings()

    def _update_speed_label(self) -> None:
        label, value = SPEED_PRESETS[self.speed_slider.value()]
        real_life = (
            hasattr(self, "backend_toggle") and self.backend_toggle.backend() == "ros"
        )
        if real_life and (value < 0 or value > REAL_LIFE_MAX_SPEED_FACTOR):
            label += " → Realtime"
            self.speed_value.setToolTip(
                "Real Life Simulation never runs faster than Realtime so that "
                "cognition cannot outpace the physical robots."
            )
        else:
            self.speed_value.setToolTip("")
        self.speed_value.setText(label)

    # ------------------------------------------------------------------
    # Digital / Real Life switch, level editor, robots
    # ------------------------------------------------------------------
    def _backend_toggled(self, backend: str) -> None:
        self.config_view.set_environment_mode(backend)
        self._update_speed_label()
        self._persist_current_settings()
        if self.simulation.initialized:
            self.statusBar().showMessage(
                "Backend changed. Press Restart to apply it.", 6000
            )
        elif backend == "ros":
            self.statusBar().showMessage(
                "Real Life Simulation selected: configure the ROS 2 connection "
                "in the Configuration tab (or enable Dry run).",
                6000,
            )

    def _config_backend_changed(self, backend: str) -> None:
        if hasattr(self, "backend_toggle") and self.backend_toggle.backend() != backend:
            self.backend_toggle.set_backend(backend, emit=False)
        if hasattr(self, "speed_value"):
            self._update_speed_label()

    def _level_selection_changed(self, level: str) -> None:
        """The level editor only applies to grid worlds; grey it out otherwise."""
        from simulation.config.models import GRIDLESS_LEVELS

        gridless = level in GRIDLESS_LEVELS
        self.level_editor.set_editor_enabled(
            not gridless,
            "The 3D arena contains only the agents in a bounded free space; "
            "there is no grid to edit." if gridless else "",
        )
        index = self.left_tabs.indexOf(self.level_editor)
        if index >= 0:
            self.left_tabs.setTabToolTip(
                index, "Not available for the 3D arena" if gridless else ""
            )

    def _custom_level_changed(self, layout: dict) -> None:
        self.config_view.set_custom_level(layout)
        self._persist_current_settings()

    def _start_custom_grid(self) -> None:
        self.config_view.set_custom_level(self.level_editor.current_layout())
        self.config_view.set_virtual_level("custom_grid")
        self._start_simulation()

    def _emergency_stop(self) -> None:
        self.simulation.emergency_stop_robots()
        self.statusBar().showMessage(
            "Emergency stop: simulation paused and robot goals cancelled.", 8000
        )
        self.refresh()

    def _robot_panel_tick(self) -> None:
        if (
            self.content_stack.currentIndex() == 0
            and self.left_tabs.currentWidget() is self.environment_view
            and self.environment_view.robot_panel.isVisible()
        ):
            self.environment_view.robot_panel.refresh(self.environment_view.environment)

    def _jump_agent_changed(self) -> None:
        self._populate_productions_for_agent(
            self.jump_agent_combo.currentData()
        )
        self._update_jump_control_state()

    def _update_jump_control_state(self) -> None:
        initialized = bool(getattr(self.simulation, "initialized", False))
        jumping = bool(getattr(self.simulation, "jumping", False))
        selected_agent = self.jump_agent_combo.currentData()
        productions_available = bool(
            self.simulation.get_production_names(selected_agent)
            if selected_agent
            else []
        )
        jump_enabled = (
            initialized
            and bool(selected_agent)
            and productions_available
            and not jumping
        )
        self.jump_button.setEnabled(jump_enabled)
        self.jump_input.setEnabled(jump_enabled)
        self.jump_agent_combo.setEnabled(initialized and not jumping)

    def _export_history(self) -> None:
        suggested = Path.home() / "simulation_history.zip"
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Export Complete Simulation History",
            str(suggested),
            "ZIP archive (*.zip)",
        )
        if not path:
            return
        try:
            destination = self.simulation.export_history(path)
            self.statusBar().showMessage(
                f"History exported to {destination}",
                8000,
            )
        except Exception as exc:
            self.report_error(
                "History could not be exported",
                str(exc),
            )

    def _refresh_jump_options(self) -> None:
        grouped: dict[str, list[str]] = {}
        for agent in self.simulation.agent_list:
            agent_type = str(
                getattr(agent, "actr_agent_type_name", "Unknown")
            )
            grouped.setdefault(agent_type, []).append(str(agent.name))
        signature = tuple(
            (agent_type, tuple(sorted(names, key=str.lower)))
            for agent_type, names in sorted(
                grouped.items(), key=lambda item: item[0].lower()
            )
        )
        flat_names = tuple(
            name for _, names in signature for name in names
        )
        if flat_names != self._known_jump_agents:
            current = self.jump_agent_combo.currentData()
            self.jump_agent_combo.blockSignals(True)
            self.jump_agent_combo.clear()
            self.jump_agent_combo.addItem("Select agent…", None)
            for agent_type, names in signature:
                self.jump_agent_combo.addItem(agent_type, None)
                model = self.jump_agent_combo.model()
                item = getattr(model, "item", lambda _index: None)(
                    self.jump_agent_combo.count() - 1
                )
                if item is not None:
                    item.setEnabled(False)
                for name in names:
                    self.jump_agent_combo.addItem(f"  {name}", name)
            index = self.jump_agent_combo.findData(current)
            self.jump_agent_combo.setCurrentIndex(
                index if index > 0 else 0
            )
            self.jump_agent_combo.blockSignals(False)
            self._known_jump_agents = flat_names
        self._populate_productions_for_agent(
            self.jump_agent_combo.currentData()
        )

    def _populate_productions_for_agent(
        self,
        agent_name: str | None,
    ) -> None:
        productions = tuple(
            self.simulation.get_production_names(agent_name)
            if agent_name
            else []
        )
        key = (agent_name, productions)
        if key == self._known_production_key:
            return
        current_text = self.jump_input.currentText().strip()
        self.jump_input.blockSignals(True)
        self.jump_input.clear()
        self.jump_input.addItems(list(productions))
        if current_text in productions:
            self.jump_input.setCurrentText(current_text)
        elif productions:
            self.jump_input.setCurrentIndex(0)
        self.jump_input.blockSignals(False)
        line_edit = self.jump_input.lineEdit()
        if line_edit is not None:
            line_edit.setPlaceholderText(
                "Select or type a production"
                if agent_name
                else "Select an agent first"
            )
        self.production_completion_model.setStringList(list(productions))
        self._known_production_key = key

    def _reset_default_settings(self) -> None:
        if self.simulation.initialized:
            answer = QMessageBox.question(
                self,
                "Reset Settings",
                "Reset the controls to their defaults? The running "
                "simulation is not restarted until you press Restart.",
                QMessageBox.StandardButton.Yes
                | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        config = self.simulation.reset_settings()
        self.config_view.apply_config(config)
        self.level_editor.set_layout(config.custom_level, emit=False)
        self.backend_toggle.set_backend(config.environment_mode, emit=False)
        self.mode_toggle.set_mode(config.execution_mode, emit=False)
        self.speed_slider.blockSignals(True)
        self.speed_slider.setValue(
            self._speed_index(config.speed_factor)
        )
        self.speed_slider.blockSignals(False)
        self._update_speed_label()
        if self.simulation.initialized:
            self.simulation.set_execution_mode(config.execution_mode)
            self.simulation.set_speed_factor(config.speed_factor)
        self.simulation.save_settings(config)
        self.statusBar().showMessage(
            "Default settings restored.",
            4000,
        )

    def _collect_current_config(self) -> SimulationConfig:
        return self.config_view.collect_config(
            execution_mode=self.mode_toggle.mode(),
            speed_factor=self._selected_speed_factor(),
        )

    def _persist_current_settings(self) -> None:
        if not hasattr(self, "config_view"):
            return
        try:
            config = self._collect_current_config()
        except Exception:
            return
        self.simulation.save_settings(config)

    def _selected_speed_factor(self) -> float:
        return float(SPEED_PRESETS[self.speed_slider.value()][1])

    @staticmethod
    def _speed_index(speed_factor: float) -> int:
        for index, (_, value) in enumerate(SPEED_PRESETS):
            if float(value) == float(speed_factor):
                return index
        return 2

    @staticmethod
    def _state_label(run_state: str, mode: str) -> str:
        mapping = {
            "not_started": "Not started",
            "running": "Automatic" if mode == "automatic" else "Step ready",
            "paused": "Paused",
            "jumping": "Production jump",
            "external_motion": "TurtleBot moving",
            "finished": "Finished",
            "stopped": "Stopped",
        }
        return mapping.get(run_state, run_state)

    def report_error(self, title: str, message: str) -> None:
        QMessageBox.critical(self, title, message)
        self.statusBar().showMessage(message, 10000)

    def toggle_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showMaximized()
        else:
            self.showFullScreen()

    def _leave_fullscreen(self) -> None:
        if self.isFullScreen():
            self.showMaximized()

    def closeEvent(self, event: QCloseEvent) -> None:  # noqa: N802
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self.human_input_controller)
        self._persist_current_settings()
        thread = getattr(self.multi_run_view, "_thread", None)
        if thread is not None and thread.isRunning():
            thread.requestInterruption()
        self.simulation.stop_execution()
        event.accept()
