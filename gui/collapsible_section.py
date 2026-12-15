"""Collapsible card used to hide rarely needed settings by default."""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QFrame, QLabel, QSizePolicy, QToolButton, QVBoxLayout, QWidget, QHBoxLayout


class CollapsibleSection(QFrame):
    """A card with a clickable header; the body is shown only when expanded."""

    def __init__(
        self,
        title: str,
        content: QWidget,
        *,
        subtitle: str = "",
        expanded: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("sectionCard")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        header = QHBoxLayout()
        header.setContentsMargins(12, 8, 12, 8)
        header.setSpacing(8)
        self.toggle = QToolButton(self)
        self.toggle.setObjectName("sectionToggle")
        self.toggle.setText(title)
        self.toggle.setCheckable(True)
        self.toggle.setChecked(expanded)
        self.toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggle.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.toggle.toggled.connect(self.set_expanded)
        header.addWidget(self.toggle, 1)
        self.subtitle = QLabel(subtitle, self)
        self.subtitle.setObjectName("muted")
        header.addWidget(self.subtitle)
        layout.addLayout(header)

        self.content = content
        content.setParent(self)
        if hasattr(content, "setTitle"):
            content.setTitle("")
        content.setObjectName("sectionBody")
        layout.addWidget(content)
        self.set_expanded(expanded)

    def set_expanded(self, expanded: bool) -> None:
        if self.toggle.isChecked() != expanded:
            self.toggle.setChecked(expanded)
            return
        self.toggle.setArrowType(
            Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow
        )
        self.content.setVisible(expanded)

    def set_subtitle(self, text: str) -> None:
        self.subtitle.setText(text)
