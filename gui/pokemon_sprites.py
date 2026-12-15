"""Procedural, vector-drawn Pokémon figures for the 3D arena.

Each figure is drawn into a 100 × 100 box (origin top-left, feet at the
bottom centre) facing right. The caller scales, positions and mirrors it.
Only simple shapes are used so the drawing stays crisp at every zoom level.
"""

from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPen

OUTLINE = QColor("#1b1d24")


def _pen(width: float = 2.2) -> QPen:
    pen = QPen(OUTLINE, width)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    return pen


def _eye(p: QPainter, x: float, y: float, size: float = 7.0, iris: str = "#1b1d24") -> None:
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#ffffff"))
    p.drawEllipse(QRectF(x - size / 2, y - size * 0.62, size, size * 1.25))
    p.setBrush(QColor(iris))
    p.drawEllipse(QRectF(x - size * 0.18, y - size * 0.45, size * 0.62, size * 0.85))
    p.setBrush(QColor("#ffffff"))
    p.drawEllipse(QRectF(x + size * 0.02, y - size * 0.38, size * 0.22, size * 0.22))


def draw_schiggy(p: QPainter) -> None:
    """Squirtle: light-blue turtle with a brown shell and a curled tail."""
    blue, shell, belly = QColor("#7cc6ef"), QColor("#b9773c"), QColor("#f3dc93")
    p.setPen(_pen())
    # curled tail
    tail = QPainterPath(QPointF(28, 78))
    tail.cubicTo(8, 80, 4, 58, 18, 56)
    tail.cubicTo(28, 55, 28, 66, 20, 66)
    p.setBrush(blue)
    p.drawPath(tail)
    # shell
    p.setBrush(shell)
    p.drawEllipse(QRectF(22, 46, 42, 44))
    # body + belly
    p.setBrush(blue)
    p.drawEllipse(QRectF(34, 50, 36, 42))
    p.setBrush(belly)
    p.drawEllipse(QRectF(44, 56, 24, 32))
    p.setPen(QPen(QColor("#c9a85b"), 1.4))
    for y in (64, 72, 80):
        p.drawLine(QPointF(46, y), QPointF(66, y))
    p.setPen(_pen())
    # feet and arm
    p.setBrush(blue)
    p.drawEllipse(QRectF(36, 86, 14, 10))
    p.drawEllipse(QRectF(56, 86, 14, 10))
    p.drawEllipse(QRectF(62, 60, 14, 10))
    # head
    p.drawEllipse(QRectF(38, 10, 46, 44))
    _eye(p, 70, 30, 9, "#7a3e1d")
    p.setPen(_pen(1.8))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawArc(QRectF(66, 38, 14, 8), 200 * 16, 140 * 16)


def draw_glumanda(p: QPainter) -> None:
    """Charmander: orange lizard with a cream belly and a flame on its tail."""
    orange, belly = QColor("#f28c38"), QColor("#f8dd8a")
    p.setPen(_pen())
    # tail + flame
    tail = QPainterPath(QPointF(40, 80))
    tail.cubicTo(20, 84, 12, 70, 14, 56)
    tail.lineTo(22, 56)
    tail.cubicTo(22, 68, 28, 74, 42, 72)
    p.setBrush(orange)
    p.drawPath(tail)
    flame = QPainterPath(QPointF(18, 58))
    flame.cubicTo(6, 50, 10, 38, 18, 30)
    flame.cubicTo(20, 40, 28, 42, 26, 52)
    flame.cubicTo(25, 57, 21, 59, 18, 58)
    p.setBrush(QColor("#ff5a2c"))
    p.drawPath(flame)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#ffd23f"))
    p.drawEllipse(QRectF(15, 44, 8, 11))
    p.setPen(_pen())
    # body
    p.setBrush(orange)
    p.drawEllipse(QRectF(34, 48, 34, 42))
    p.setBrush(belly)
    p.drawEllipse(QRectF(46, 56, 20, 30))
    p.setBrush(orange)
    p.drawEllipse(QRectF(36, 86, 14, 10))
    p.drawEllipse(QRectF(54, 86, 14, 10))
    p.drawEllipse(QRectF(60, 58, 14, 9))
    # head
    p.drawEllipse(QRectF(38, 8, 46, 46))
    _eye(p, 70, 28, 10, "#1f4e8a")
    p.setPen(_pen(1.8))
    p.drawLine(QPointF(70, 42), QPointF(80, 40))


def draw_bisasam(p: QPainter) -> None:
    """Bulbasaur: teal quadruped with dark spots and a green bulb."""
    teal, spot, bulb = QColor("#6fcdb6"), QColor("#3f8f7c"), QColor("#4fae4a")
    p.setPen(_pen())
    p.setBrush(teal)
    # legs
    for x in (22, 38, 58, 72):
        p.drawRoundedRect(QRectF(x, 74, 12, 20), 5, 5)
    # body
    p.drawEllipse(QRectF(16, 52, 66, 36))
    # bulb
    p.setBrush(bulb)
    bulb_path = QPainterPath(QPointF(24, 60))
    bulb_path.cubicTo(18, 34, 34, 18, 44, 22)
    bulb_path.cubicTo(52, 20, 62, 32, 58, 58)
    bulb_path.closeSubpath()
    p.drawPath(bulb_path)
    p.setPen(QPen(QColor("#2f7a30"), 1.6))
    p.drawLine(QPointF(42, 24), QPointF(40, 56))
    p.setPen(_pen())
    # head
    p.setBrush(teal)
    p.drawEllipse(QRectF(54, 36, 40, 34))
    ear = QPainterPath(QPointF(60, 42))
    ear.lineTo(58, 28)
    ear.lineTo(70, 38)
    p.drawPath(ear)
    ear2 = QPainterPath(QPointF(82, 38))
    ear2.lineTo(90, 26)
    ear2.lineTo(91, 42)
    p.drawPath(ear2)
    # spots
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(spot)
    p.drawEllipse(QRectF(64, 40, 7, 5))
    p.drawEllipse(QRectF(28, 70, 9, 6))
    p.drawEllipse(QRectF(66, 72, 7, 5))
    _eye(p, 80, 52, 9, "#c0262d")
    p.setPen(_pen(1.8))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawArc(QRectF(74, 58, 14, 6), 200 * 16, 140 * 16)


def draw_pikachu(p: QPainter) -> None:
    """Pikachu: yellow mouse with long black-tipped ears and red cheeks."""
    yellow = QColor("#ffd83a")
    p.setPen(_pen())
    # lightning tail
    tail = QPainterPath(QPointF(36, 74))
    for point in ((22, 66), (28, 60), (12, 48), (22, 44), (6, 26), (34, 46), (28, 50), (42, 62)):
        tail.lineTo(QPointF(*point))
    tail.closeSubpath()
    p.setBrush(yellow)
    p.drawPath(tail)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#8a5a2b"))
    p.drawRect(QRectF(31, 66, 8, 6))
    p.setPen(_pen())
    p.setBrush(yellow)
    # body
    p.drawEllipse(QRectF(34, 48, 36, 44))
    p.drawEllipse(QRectF(36, 86, 14, 9))
    p.drawEllipse(QRectF(54, 86, 14, 9))
    p.drawEllipse(QRectF(60, 60, 12, 9))
    # ears
    for base, tip in (((46, 22), (34, 0)), ((70, 20), (86, 0))):
        ear = QPainterPath(QPointF(base[0] - 6, base[1]))
        ear.lineTo(QPointF(*tip))
        ear.lineTo(QPointF(base[0] + 6, base[1] + 2))
        ear.closeSubpath()
        p.setBrush(yellow)
        p.drawPath(ear)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#1b1d24"))
        a = (base[0] - 6, base[1])
        b = (base[0] + 6, base[1] + 2)
        tip_path = QPainterPath(QPointF(*tip))
        tip_path.lineTo(QPointF(tip[0] + (a[0] - tip[0]) * 0.38, tip[1] + (a[1] - tip[1]) * 0.38))
        tip_path.lineTo(QPointF(tip[0] + (b[0] - tip[0]) * 0.38, tip[1] + (b[1] - tip[1]) * 0.38))
        tip_path.closeSubpath()
        p.drawPath(tip_path)
        p.setPen(_pen())
    # head
    p.setBrush(yellow)
    p.drawEllipse(QRectF(36, 14, 48, 42))
    _eye(p, 70, 30, 8)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#e8443a"))
    p.drawEllipse(QRectF(70, 38, 11, 9))
    p.setPen(_pen(1.6))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawArc(QRectF(62, 40, 8, 6), 200 * 16, 140 * 16)


SPRITES = {
    "Schiggy": draw_schiggy,
    "Glumanda": draw_glumanda,
    "Bisasam": draw_bisasam,
    "Pikachu": draw_pikachu,
}


def draw_pokemon(p: QPainter, name: str, rect: QRectF, *, facing_right: bool = True) -> None:
    """Draw ``name`` into ``rect`` (feet on the bottom edge)."""
    draw = SPRITES.get(name, draw_schiggy)
    p.save()
    p.translate(rect.left() + (0 if facing_right else rect.width()), rect.top())
    p.scale((rect.width() / 100.0) * (1 if facing_right else -1), rect.height() / 100.0)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    draw(p)
    p.restore()


__all__ = ["SPRITES", "draw_pokemon"]
