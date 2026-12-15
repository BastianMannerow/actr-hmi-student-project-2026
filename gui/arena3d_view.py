"""Perspective 3D view of the free-navigation arena (``space3d`` level).

Painter-based (no OpenGL needed): a floor with tiles, translucent boundary
walls, each agent as its Pokémon on a colour ring, a heading arrow, the
camera field of view and, for one chosen agent, its beliefs about where the
others probably are after losing sight of them (fading "ghosts").

Mouse: drag to orbit, wheel to zoom, double click to reset.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QLinearGradient,
    QPainter,
    QPen,
    QPolygonF,
    QRadialGradient,
)
from PyQt6.QtWidgets import QWidget

from gui.pokemon_sprites import draw_pokemon

COLOUR_HEX = {
    "blue": "#3d8bff",
    "red": "#ff5147",
    "green": "#38c172",
    "yellow": "#ffd12e",
}
SPRITE_HEIGHT_M = 0.42


def _short_label(name: str) -> str:
    """'3DSquirtle3' -> '#3', '3DSquirtleNoVisModule2' -> 'NoVis #2'."""
    if name.startswith("3DSquirtleNoVisModule"):
        return "NoVis #" + name[len("3DSquirtleNoVisModule"):]
    return name.replace("3DSquirtle", "#")


@dataclass
class _Camera:
    yaw: float = math.radians(-120.0)
    pitch: float = math.radians(48.0)
    distance: float = 8.2


class Arena3DCanvas(QWidget):
    """Renders an :class:`Environment3D` from an orbiting camera."""

    camera_changed = pyqtSignal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.environment: Any | None = None
        self.camera = _Camera()
        self.belief_agent: str | None = None
        self.show_fov = True
        self.show_trails = True
        self._drag_origin: QPointF | None = None
        self._drag_camera: tuple[float, float] | None = None
        self.setMinimumSize(360, 300)
        self.setMouseTracking(False)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    # ------------------------------------------------------------------
    # Public API (mirrors GridCanvas where the view expects it)
    # ------------------------------------------------------------------
    def set_environment(self, environment: Any) -> None:
        self.environment = environment
        self.update()

    def refresh_from_environment(self) -> None:
        if self.isVisible():
            self.update()

    def reset_camera(self) -> None:
        self.camera = _Camera()
        self.camera_changed.emit()
        self.update()

    def top_view(self) -> None:
        self.camera.pitch = math.radians(88.0)
        self.camera.yaw = math.radians(-90.0)
        self.camera_changed.emit()
        self.update()

    # ------------------------------------------------------------------
    # Projection
    # ------------------------------------------------------------------
    def _arena(self) -> tuple[float, float, float]:
        settings = getattr(self.environment, "settings", None)
        return (
            float(getattr(settings, "width", 6.0)),
            float(getattr(settings, "depth", 6.0)),
            float(getattr(settings, "wall_height", 0.6)),
        )

    def _basis(self):
        width, depth, _ = self._arena()
        target = (width / 2, depth / 2, 0.0)
        c = self.camera
        eye = (
            target[0] + c.distance * math.cos(c.pitch) * math.cos(c.yaw),
            target[1] + c.distance * math.cos(c.pitch) * math.sin(c.yaw),
            target[2] + c.distance * math.sin(c.pitch),
        )
        f = _normalize(_sub(target, eye))
        r = _normalize(_cross(f, (0.0, 0.0, 1.0)))
        u = _cross(r, f)
        return eye, f, r, u

    def _project(self, point, basis=None) -> tuple[QPointF, float] | None:
        eye, f, r, u = basis or self._basis()
        d = _sub(point, eye)
        z = _dot(d, f)
        if z <= 0.05:
            return None
        focal = min(self.width(), self.height()) * 1.15
        x = _dot(d, r) * focal / z
        y = _dot(d, u) * focal / z
        return QPointF(self.width() / 2 + x, self.height() / 2 - y), z

    def _scale_at(self, depth: float) -> float:
        return min(self.width(), self.height()) * 1.15 / max(depth, 0.05)

    # ------------------------------------------------------------------
    # Painting
    # ------------------------------------------------------------------
    def paintEvent(self, _event) -> None:  # noqa: N802 - Qt API
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        sky = QLinearGradient(0, 0, 0, self.height())
        sky.setColorAt(0.0, QColor("#141a2a"))
        sky.setColorAt(1.0, QColor("#0a0c11"))
        p.fillRect(self.rect(), sky)
        if self.environment is None:
            p.setPen(QColor("#8b93a5"))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, "3D arena not started")
            return
        basis = self._basis()
        width, depth, wall_height = self._arena()
        self._paint_floor(p, basis, width, depth)
        back_walls, front_walls = self._walls(basis, width, depth, wall_height)
        for wall in back_walls:
            self._paint_wall(p, basis, wall, front=False)
        if self.show_trails:
            self._paint_trails(p, basis)
        agents = list(self._agents())
        if self.show_fov:
            for agent, pose, colour in agents:
                self._paint_fov(p, basis, pose, colour)
        self._paint_beliefs(p, basis)
        ordered = []
        for agent, pose, colour in agents:
            projected = self._project((pose.x, pose.y, 0.0), basis)
            if projected is not None:
                ordered.append((projected[1], agent, pose, colour))
        ordered.sort(key=lambda item: -item[0])
        for _depth, agent, pose, colour in ordered:
            self._paint_agent_base(p, basis, pose, colour)
        for _depth, agent, pose, colour in ordered:
            self._paint_agent_sprite(p, basis, agent, pose, colour)
        for wall in front_walls:
            self._paint_wall(p, basis, wall, front=True)
        self._paint_hud(p)
        p.end()

    def _agents(self):
        environment = self.environment
        agents = getattr(environment, "agents", None)
        if not callable(agents):
            return
        for agent in agents():
            pose = environment.pose_of(agent)
            if pose is not None:
                yield agent, pose, environment.colour_of(agent)

    def _polygon(self, basis, points) -> QPolygonF | None:
        projected = [self._project(point, basis) for point in points]
        if any(item is None for item in projected):
            return None
        return QPolygonF([item[0] for item in projected])

    def _paint_floor(self, p: QPainter, basis, width: float, depth: float) -> None:
        tile = 0.5
        columns = max(1, int(round(width / tile)))
        rows = max(1, int(round(depth / tile)))
        p.setPen(QPen(QColor(255, 255, 255, 18), 1))
        for i in range(columns):
            for j in range(rows):
                x0, y0 = i * width / columns, j * depth / rows
                x1, y1 = (i + 1) * width / columns, (j + 1) * depth / rows
                polygon = self._polygon(basis, [(x0, y0, 0), (x1, y0, 0), (x1, y1, 0), (x0, y1, 0)])
                if polygon is None:
                    continue
                shade = "#1d2433" if (i + j) % 2 == 0 else "#192030"
                p.setBrush(QColor(shade))
                p.drawPolygon(polygon)
        outline = self._polygon(basis, [(0, 0, 0), (width, 0, 0), (width, depth, 0), (0, depth, 0)])
        if outline is not None:
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor("#4f7cff"), 1.6))
            p.drawPolygon(outline)

    def _walls(self, basis, width, depth, height):
        eye = basis[0]
        walls = [
            ((0, 0), (width, 0), eye[1] < 0),          # south wall, camera outside → front
            ((width, 0), (width, depth), eye[0] > width),
            ((width, depth), (0, depth), eye[1] > depth),
            ((0, depth), (0, 0), eye[0] < 0),
        ]
        back = [((a, b), height) for a, b, front in walls if not front]
        front = [((a, b), height) for a, b, front in walls if front]
        return back, front

    def _paint_wall(self, p: QPainter, basis, wall, *, front: bool) -> None:
        ((a, b), height) = wall
        polygon = self._polygon(basis, [(a[0], a[1], 0), (b[0], b[1], 0), (b[0], b[1], height), (a[0], a[1], height)])
        if polygon is None:
            return
        colour = QColor(120, 150, 230, 34 if front else 70)
        p.setBrush(colour)
        p.setPen(QPen(QColor(150, 175, 255, 70 if front else 120), 1.2))
        p.drawPolygon(polygon)

    def _paint_trails(self, p: QPainter, basis) -> None:
        trails = getattr(self.environment, "trails", {}) or {}
        for agent, _pose, colour in self._agents():
            trail = trails.get(str(getattr(agent, "name", "")), [])[-40:]
            if len(trail) < 2:
                continue
            base = QColor(COLOUR_HEX.get(colour, "#cccccc"))
            for index in range(1, len(trail)):
                start = self._project((trail[index - 1][0], trail[index - 1][1], 0.01), basis)
                end = self._project((trail[index][0], trail[index][1], 0.01), basis)
                if start is None or end is None:
                    continue
                alpha = int(20 + 120 * index / len(trail))
                base.setAlpha(alpha)
                p.setPen(QPen(base, 2.0, cap=Qt.PenCapStyle.RoundCap))
                p.drawLine(start[0], end[0])

    def _paint_fov(self, p: QPainter, basis, pose, colour: str) -> None:
        settings = getattr(self.environment, "settings", None)
        fov = float(getattr(settings, "camera_fov", math.radians(100)))
        reach = min(1.4, float(getattr(settings, "camera_range", 4.0)))
        points = [(pose.x, pose.y, 0.005)]
        for k in range(13):
            angle = pose.heading - fov / 2 + fov * k / 12
            points.append((pose.x + math.cos(angle) * reach, pose.y + math.sin(angle) * reach, 0.005))
        polygon = self._polygon(basis, points)
        if polygon is None:
            return
        origin = polygon[0]
        gradient = QRadialGradient(origin, max(1.0, self._scale_at(self._project((pose.x, pose.y, 0), basis)[1]) * reach))
        tint = QColor(COLOUR_HEX.get(colour, "#ffffff"))
        tint.setAlpha(70)
        gradient.setColorAt(0.0, tint)
        tint.setAlpha(0)
        gradient.setColorAt(1.0, tint)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QBrush(gradient))
        p.drawPolygon(polygon)

    def _circle(self, basis, x, y, radius, z=0.01, segments=28) -> QPolygonF | None:
        return self._polygon(
            basis,
            [
                (x + math.cos(2 * math.pi * k / segments) * radius, y + math.sin(2 * math.pi * k / segments) * radius, z)
                for k in range(segments)
            ],
        )

    def _paint_agent_base(self, p: QPainter, basis, pose, colour: str) -> None:
        radius = float(getattr(getattr(self.environment, "settings", None), "agent_radius", 0.18))
        shadow = self._circle(basis, pose.x, pose.y, radius * 1.15, 0.002)
        if shadow is not None:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(0, 0, 0, 110))
            p.drawPolygon(shadow)
        ring = self._circle(basis, pose.x, pose.y, radius, 0.01)
        if ring is not None:
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(COLOUR_HEX.get(colour, "#ffffff")), 3.0))
            p.drawPolygon(ring)
        tip = (pose.x + math.cos(pose.heading) * radius * 2.0, pose.y + math.sin(pose.heading) * radius * 2.0, 0.01)
        left = (
            pose.x + math.cos(pose.heading + 2.5) * radius * 0.9,
            pose.y + math.sin(pose.heading + 2.5) * radius * 0.9,
            0.01,
        )
        right = (
            pose.x + math.cos(pose.heading - 2.5) * radius * 0.9,
            pose.y + math.sin(pose.heading - 2.5) * radius * 0.9,
            0.01,
        )
        arrow = self._polygon(basis, [tip, left, (pose.x, pose.y, 0.01), right])
        if arrow is not None:
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(COLOUR_HEX.get(colour, "#ffffff")))
            p.drawPolygon(arrow)

    def _paint_agent_sprite(self, p: QPainter, basis, agent, pose, colour: str) -> None:
        foot = self._project((pose.x, pose.y, 0.0), basis)
        if foot is None:
            return
        height_px = SPRITE_HEIGHT_M * self._scale_at(foot[1])
        rect = QRectF(foot[0].x() - height_px / 2, foot[0].y() - height_px * 0.98, height_px, height_px)
        ahead = self._project((pose.x + math.cos(pose.heading) * 0.3, pose.y + math.sin(pose.heading) * 0.3, 0.0), basis)
        facing_right = True if ahead is None else ahead[0].x() >= foot[0].x()
        draw_pokemon(p, str(getattr(agent, "pokemon", "Schiggy")), rect, facing_right=facing_right)
        name = str(getattr(agent, "name", ""))
        font = QFont(self.font())
        font.setPointSizeF(max(7.0, min(10.0, height_px / 7)))
        font.setBold(True)
        p.setFont(font)
        label_rect = QRectF(rect.center().x() - 70, rect.top() - 18, 140, 16)
        chip = QColor(COLOUR_HEX.get(colour, "#ffffff"))
        p.setPen(chip)
        p.drawText(label_rect, Qt.AlignmentFlag.AlignCenter, _short_label(name))

    def _paint_beliefs(self, p: QPainter, basis) -> None:
        if not self.belief_agent:
            return
        agent = getattr(self.environment, "agent_by_name", lambda _n: None)(self.belief_agent)
        adapter = getattr(agent, "actr_adapter", None)
        tracks = getattr(adapter, "tracks", None)
        pose = self.environment.pose_of(agent) if agent is not None else None
        if not tracks or pose is None:
            return
        for track in list(tracks.values()):
            confidence = max(0.0, min(1.0, float(track.get("confidence", 0.0))))
            colour = QColor(COLOUR_HEX.get(str(track.get("colour")), "#ffffff"))
            colour.setAlpha(int(60 + 170 * confidence))
            circle = self._circle(basis, float(track["x"]), float(track["y"]), 0.22 + 0.3 * (1 - confidence), 0.02)
            if circle is None:
                continue
            pen = QPen(colour, 2.0, Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPolygon(circle)
            start = self._project((pose.x, pose.y, 0.02), basis)
            end = self._project((float(track["x"]), float(track["y"]), 0.02), basis)
            if start and end:
                colour.setAlpha(int(40 + 80 * confidence))
                p.setPen(QPen(colour, 1.2, Qt.PenStyle.DotLine))
                p.drawLine(start[0], end[0])
                p.setPen(colour)
                p.drawText(end[0] + QPointF(8, -6), f"{confidence:.0%}")

    def _paint_hud(self, p: QPainter) -> None:
        p.setPen(QColor("#8b93a5"))
        font = QFont(self.font())
        font.setPointSizeF(8.5)
        p.setFont(font)
        p.drawText(
            QRectF(10, self.height() - 22, self.width() - 20, 18),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "Drag: orbit · Wheel: zoom · Double click: reset",
        )

    # ------------------------------------------------------------------
    # Interaction
    # ------------------------------------------------------------------
    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_origin = event.position()
            self._drag_camera = (self.camera.yaw, self.camera.pitch)

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if self._drag_origin is None or self._drag_camera is None:
            return
        delta = event.position() - self._drag_origin
        self.camera.yaw = self._drag_camera[0] - delta.x() * 0.008
        self.camera.pitch = max(math.radians(12), min(math.radians(88), self._drag_camera[1] + delta.y() * 0.006))
        self.update()

    def mouseReleaseEvent(self, _event) -> None:  # noqa: N802
        self._drag_origin = None
        self._drag_camera = None
        self.camera_changed.emit()

    def wheelEvent(self, event) -> None:  # noqa: N802
        steps = event.angleDelta().y() / 120.0
        self.camera.distance = max(3.0, min(25.0, self.camera.distance * (0.9 ** steps)))
        self.update()

    def mouseDoubleClickEvent(self, _event) -> None:  # noqa: N802
        self.reset_camera()


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _normalize(a):
    length = math.sqrt(_dot(a, a)) or 1.0
    return (a[0] / length, a[1] / length, a[2] / length)


__all__ = ["Arena3DCanvas", "COLOUR_HEX"]
