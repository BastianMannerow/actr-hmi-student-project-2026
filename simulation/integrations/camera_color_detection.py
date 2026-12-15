"""Colour-marker detection for TurtleBot camera images (numpy only).

Every TurtleBot carries a coloured marker (blue, red, green or yellow) that
matches the group colour of its ACT-R agent. This module turns an RGB frame
into the same :class:`~simulation.world.space3d.ColourDetection` objects the
simulated camera produces, so the cognitive model works identically in the
digital and in the real arena.

The detector intentionally avoids OpenCV/cv_bridge: ``sensor_msgs/Image``
frames in ``rgb8``, ``bgr8``, ``rgba8`` or ``bgra8`` are converted with numpy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable

import numpy as np

from simulation.world.space3d import ColourDetection


@dataclass(slots=True)
class HueRange:
    """Hue interval in degrees (may wrap around 360)."""

    low: float
    high: float

    def contains(self, hue: np.ndarray) -> np.ndarray:
        if self.low <= self.high:
            return (hue >= self.low) & (hue <= self.high)
        return (hue >= self.low) | (hue <= self.high)


DEFAULT_COLOUR_RANGES: dict[str, HueRange] = {
    "red": HueRange(345.0, 15.0),
    "yellow": HueRange(42.0, 68.0),
    "green": HueRange(85.0, 160.0),
    "blue": HueRange(195.0, 250.0),
}


@dataclass(slots=True)
class CameraModel:
    horizontal_fov_deg: float = 69.0
    marker_height_m: float = 0.10
    min_saturation: float = 0.45
    min_value: float = 0.25
    min_pixel_fraction: float = 0.0015
    colour_ranges: dict[str, HueRange] = field(
        default_factory=lambda: dict(DEFAULT_COLOUR_RANGES)
    )


def image_message_to_rgb(message: Any) -> np.ndarray | None:
    """Convert a ``sensor_msgs/Image`` to an ``H×W×3`` uint8 RGB array."""
    encoding = str(getattr(message, "encoding", "")).lower()
    height = int(getattr(message, "height", 0))
    width = int(getattr(message, "width", 0))
    step = int(getattr(message, "step", 0))
    data = getattr(message, "data", None)
    if not height or not width or data is None:
        return None
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4}.get(encoding)
    if channels is None:
        return None
    buffer = np.frombuffer(bytes(data), dtype=np.uint8)
    row_bytes = step or width * channels
    try:
        rows = buffer[: height * row_bytes].reshape(height, row_bytes)
    except ValueError:
        return None
    pixels = rows[:, : width * channels].reshape(height, width, channels)[:, :, :3]
    if encoding.startswith("bgr"):
        pixels = pixels[:, :, ::-1]
    return np.ascontiguousarray(pixels)


def rgb_to_hsv(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorised RGB → (hue degrees, saturation, value)."""
    values = rgb.astype(np.float32) / 255.0
    red, green, blue = values[..., 0], values[..., 1], values[..., 2]
    maximum = values.max(axis=-1)
    minimum = values.min(axis=-1)
    delta = maximum - minimum
    hue = np.zeros_like(maximum)
    nonzero = delta > 1e-6
    red_max = nonzero & (maximum == red)
    green_max = nonzero & (maximum == green) & ~red_max
    blue_max = nonzero & ~red_max & ~green_max
    hue[red_max] = ((green - blue)[red_max] / delta[red_max]) % 6.0
    hue[green_max] = ((blue - red)[green_max] / delta[green_max]) + 2.0
    hue[blue_max] = ((red - green)[blue_max] / delta[blue_max]) + 4.0
    hue *= 60.0
    saturation = np.where(maximum > 1e-6, delta / np.maximum(maximum, 1e-6), 0.0)
    return hue, saturation, maximum


def detect_colour_markers(
    rgb: np.ndarray,
    camera: CameraModel | None = None,
    colours: Iterable[str] | None = None,
) -> list[ColourDetection]:
    """Return one detection per visible marker colour, nearest first.

    Bearing is derived from the blob centroid (left positive), distance from
    the blob height using a pinhole model. Several robots with the same
    colour that overlap in the image appear as one blob; the ACT-R adapter's
    track association handles that ambiguity.
    """
    camera = camera or CameraModel()
    if rgb is None or rgb.ndim != 3 or rgb.shape[0] < 2 or rgb.shape[1] < 2:
        return []
    height, width = rgb.shape[:2]
    hue, saturation, value = rgb_to_hsv(rgb)
    vivid = (saturation >= camera.min_saturation) & (value >= camera.min_value)
    focal = (width / 2.0) / math.tan(math.radians(camera.horizontal_fov_deg) / 2.0)
    minimum_pixels = max(4, int(camera.min_pixel_fraction * width * height))
    detections: list[ColourDetection] = []
    for colour in colours or camera.colour_ranges.keys():
        hue_range = camera.colour_ranges.get(colour)
        if hue_range is None:
            continue
        mask = vivid & hue_range.contains(hue)
        count = int(mask.sum())
        if count < minimum_pixels:
            continue
        rows = np.flatnonzero(mask.any(axis=1))
        columns_weight = mask.sum(axis=0).astype(np.float64)
        centroid_x = float((columns_weight * np.arange(width)).sum() / max(1.0, columns_weight.sum()))
        blob_height = float(rows[-1] - rows[0] + 1)
        bearing = math.atan2((width / 2.0) - centroid_x, focal)
        distance = camera.marker_height_m * focal / max(1.0, blob_height)
        fill = count / max(1.0, blob_height * max(1.0, float(np.count_nonzero(columns_weight))))
        detections.append(
            ColourDetection(
                colour=colour,
                bearing=bearing,
                distance=distance,
                confidence=float(max(0.1, min(1.0, fill))),
                source="camera",
            )
        )
    detections.sort(key=lambda item: item.distance)
    return detections
