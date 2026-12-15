"""Segmented Step/Automatic execution-mode toggle."""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QButtonGroup, QFrame, QHBoxLayout, QPushButton


class ExecutionModeToggle(QFrame):
    """Two-sided toggle where the inactive side is visibly subdued."""

    mode_changed = pyqtSignal(str)

    def __init__(self, mode: str = "single", parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("modeToggle")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(0)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.step_button = QPushButton("Step", self)
        self.auto_button = QPushButton("Automatic", self)
        for button, value in (
            (self.step_button, "single"),
            (self.auto_button, "automatic"),
        ):
            button.setCheckable(True)
            button.setProperty("modeValue", value)
            button.setObjectName("modeSegment")
            self.group.addButton(button)
            layout.addWidget(button)
        self.group.buttonClicked.connect(self._clicked)
        self.set_mode(mode, emit=False)

    def mode(self) -> str:
        checked = self.group.checkedButton()
        return str(checked.property("modeValue")) if checked is not None else "single"

    def set_mode(self, mode: str, *, emit: bool = False) -> None:
        target = self.auto_button if mode == "automatic" else self.step_button
        changed = not target.isChecked()
        target.setChecked(True)
        if emit and changed:
            self.mode_changed.emit(self.mode())

    def _clicked(self, _button: QPushButton) -> None:
        self.mode_changed.emit(self.mode())


class SimulationBackendToggle(QFrame):
    """Segmented switch between the digital and the real-life simulation.

    The real-life side drives physical TurtleBots through ROS 2 while the
    digital twin, buffers and agent state stay visible in the GUI.
    """

    backend_changed = pyqtSignal(str)

    def __init__(self, backend: str = "virtual", parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("modeToggle")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(2, 2, 2, 2)
        layout.setSpacing(0)
        self.group = QButtonGroup(self)
        self.group.setExclusive(True)
        self.digital_button = QPushButton("Digital", self)
        self.real_button = QPushButton("Real life", self)
        self.digital_button.setToolTip("Digital Simulation: virtual world only")
        self.real_button.setToolTip("Real Life Simulation: every agent drives a ROS 2 TurtleBot")
        self.digital_button.setToolTip(
            "Run the ACT-R agents in the virtual grid world only."
        )
        self.real_button.setToolTip(
            "Drive one ROS 2 TurtleBot per ACT-R agent (tb1, tb2, …). The "
            "virtual grid stays visible as a live digital twin."
        )
        for button, value in (
            (self.digital_button, "virtual"),
            (self.real_button, "ros"),
        ):
            button.setCheckable(True)
            button.setProperty("modeValue", value)
            button.setObjectName("modeSegment")
            self.group.addButton(button)
            layout.addWidget(button)
        self.group.buttonClicked.connect(self._clicked)
        self.set_backend(backend, emit=False)

    def backend(self) -> str:
        checked = self.group.checkedButton()
        return str(checked.property("modeValue")) if checked is not None else "virtual"

    def set_backend(self, backend: str, *, emit: bool = False) -> None:
        target = self.real_button if backend == "ros" else self.digital_button
        changed = not target.isChecked()
        target.setChecked(True)
        if emit and changed:
            self.backend_changed.emit(self.backend())

    def _clicked(self, _button: QPushButton) -> None:
        self.backend_changed.emit(self.backend())
