"""Live status of the physical TurtleBots during a Real Life Simulation."""

from __future__ import annotations

import time
from typing import Any

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

_PHASE_COLORS = {
    "idle": "#4ade80",
    "rotating": "#fbbf24",
    "rotating back": "#fbbf24",
    "driving": "#38bdf8",
    "settling": "#a78bfa",
    "returning": "#f97316",
    "error": "#f87171",
}


class RealLifeRobotPanel(QFrame):
    """Compact per-robot table plus an emergency stop.

    Shown below the digital twin while the ROS backend is active. The table
    lists, per ACT-R agent, the mapped robot namespace, its current motion
    phase (rotating, driving, rotating back, settling, returning after a
    bump), how long the agent's cognition has been held for this movement,
    and movement statistics.
    """

    emergency_stop_requested = pyqtSignal()

    COLUMNS = (
        "Agent",
        "Robot",
        "Link",
        "Phase",
        "Command",
        "ACT-R hold",
        "Moves ✓/✗",
        "Bumps",
        "Last move",
    )

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setObjectName("toolbar")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 8)
        layout.setSpacing(6)
        heading = QHBoxLayout()
        title = QLabel("Real Life TurtleBots")
        title.setObjectName("groupTitle")
        self.summary = QLabel("")
        self.summary.setObjectName("muted")
        self.stop_button = QPushButton("Emergency Stop")
        self.stop_button.setToolTip(
            "Pause the simulation and cancel every running robot goal."
        )
        self.stop_button.clicked.connect(self.emergency_stop_requested.emit)
        heading.addWidget(title)
        heading.addWidget(self.summary, 1)
        heading.addWidget(self.stop_button)
        layout.addLayout(heading)
        self.table = QTableWidget(0, len(self.COLUMNS), self)
        self.table.setHorizontalHeaderLabels(list(self.COLUMNS))
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.ResizeToContents
        )
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.setMaximumHeight(150)
        layout.addWidget(self.table)

    def refresh(self, environment: Any) -> None:
        status_getter = getattr(environment, "robot_status", None)
        rows = list(status_getter()) if callable(status_getter) else []
        simulation = getattr(environment, "simulation", None)
        holds_getter = getattr(simulation, "motion_holds", None)
        holds = holds_getter() if callable(holds_getter) else {}
        started = getattr(simulation, "real_life_wall_started", None)
        wall = (time.monotonic() - started) if started else 0.0
        actr_time = float(getattr(simulation, "global_sim_time", 0.0) or 0.0)
        moving = sum(1 for row in rows if row.get("busy"))
        backend = str(getattr(environment, "backend_name", "ros"))
        dry = " · dry run (no ROS)" if "dry" in backend else ""
        self.summary.setText(
            f"{len(rows)} robot(s), {moving} moving · wall clock {wall:.1f}s · "
            f"ACT-R {actr_time:.2f}s{dry}"
        )
        if self.table.rowCount() != len(rows):
            self.table.setRowCount(len(rows))
        for index, row in enumerate(rows):
            hold = holds.get(str(row.get("agent")))
            phase = str(row.get("phase", "idle"))
            values = (
                str(row.get("agent", "")),
                str(row.get("namespace", "")),
                _link_text(row, dry=bool(dry)),
                phase if phase == "idle" else f"{phase} ({float(row.get('phase_seconds', 0.0)):.1f}s)",
                str(row.get("last_command", "")),
                f"waiting {float(hold['elapsed']):.1f}s" if hold else "thinking",
                f"{int(row.get('moves_completed', 0))}/{int(row.get('moves_failed', 0))}",
                str(int(row.get("bumps", 0))),
                f"{float(row.get('last_motion_seconds', 0.0)):.1f}s",
            )
            for column, value in enumerate(values):
                item = self.table.item(index, column)
                if item is None:
                    item = QTableWidgetItem()
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft
                    )
                    self.table.setItem(index, column, item)
                if item.text() != value:
                    item.setText(value)
                if column == 2:
                    item.setForeground(QColor("#4ade80" if value.startswith("odom ok") or value == "simulated" else "#f87171"))
                if column == 3:
                    item.setForeground(QColor(_PHASE_COLORS.get(phase, "#e5e7eb")))
            if row.get("last_error"):
                self.table.item(index, 4).setToolTip(str(row["last_error"]))


def _link_text(row: dict[str, Any], *, dry: bool) -> str:
    """Odometry age shows whether the robot is reachable over ROS 2."""
    if dry:
        return "simulated"
    age = row.get("odom_age_s")
    if age is None:
        return "no odom yet (domain/discovery?)"
    age = float(age)
    return f"odom ok ({age:.1f}s)" if age < 2.0 else f"odom stale {age:.0f}s"
