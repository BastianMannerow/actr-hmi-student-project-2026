"""Bounded, object-free 3D arena with continuous TurtleBot kinematics.

The arena contains nothing but the agents. Every agent has a continuous pose
``(x, y, heading)`` on the floor plane (``z`` is only used for rendering) and
moves with discrete motor primitives that match the TurtleBot actions:

* ``W`` — drive forward one step
* ``S`` — drive backward one step
* ``A`` — rotate left (counter-clockwise)
* ``D`` — rotate right (clockwise)

Agents perceive each other only through a simulated forward camera that
reports coloured blobs (colour, bearing, distance). The real-life backend
feeds the same detection format from the TurtleBot camera colour detector.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

#: Group rules (Bastian, Dec 2026). Every agent likes its own colour and
#: yellow (Pikachu). Hostility is directed: green hates red, red hates blue,
#: blue hates green. Pikachu (yellow) likes only itself and hates all others.
#: Colours are handed out round-robin, so 8 agents are 2 of each colour.
GROUP_COLOURS: tuple[str, ...] = ("green", "blue", "red", "yellow")
FRIEND_COLOUR = "yellow"
ENEMY_COLOURS: dict[str, tuple[str, ...]] = {
    "green": ("red",),
    "red": ("blue",),
    "blue": ("green",),
    "yellow": ("green", "blue", "red"),
}
#: Backwards-compatible single-enemy view (first hostile colour).
ENEMY_COLOUR: dict[str, str] = {colour: enemies[0] for colour, enemies in ENEMY_COLOURS.items()}
#: Pokémon used to visualise each colour in the 3D view.
COLOUR_POKEMON: dict[str, str] = {
    "blue": "Schiggy",
    "red": "Glumanda",
    "green": "Bisasam",
    "yellow": "Pikachu",
}


def enemy_colours(colour: str) -> tuple[str, ...]:
    return ENEMY_COLOURS.get(str(colour), ())


def enemy_colour(colour: str) -> str:
    """Single hostile colour, or ``others`` when an agent hates several."""
    enemies = enemy_colours(colour)
    if not enemies:
        return "none"
    return enemies[0] if len(enemies) == 1 else "others"


def friend_colours(colour: str) -> tuple[str, ...]:
    """Liked colours: the own colour and yellow (yellow likes only itself)."""
    colour = str(colour)
    return (colour,) if colour == FRIEND_COLOUR else (colour, FRIEND_COLOUR)


def relation(own: str, other: str) -> str:
    """ingroup / outgroup / neutral of ``other`` from the view of ``own``."""
    if str(other) in friend_colours(own):
        return "ingroup"
    if str(other) in enemy_colours(own):
        return "outgroup"
    return "neutral"


def colour_for_index(index: int) -> str:
    """Round-robin: green, blue, red, yellow, green, … (equal shares)."""
    return GROUP_COLOURS[index % len(GROUP_COLOURS)]


def normalize_angle(value: float) -> float:
    return (value + math.pi) % (2 * math.pi) - math.pi


@dataclass(slots=True)
class Pose3D:
    x: float
    y: float
    heading: float  # radians, 0 = +x, counter-clockwise positive

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.x, self.y, self.heading)


@dataclass(slots=True)
class ColourDetection:
    """One coloured blob seen by a (simulated or real) camera."""

    colour: str
    bearing: float  # radians relative to heading, left positive
    distance: float  # metres
    confidence: float = 1.0
    source: str = "simulated"

    def to_dict(self) -> dict[str, Any]:
        return {
            "colour": self.colour,
            "bearing_deg": round(math.degrees(self.bearing), 1),
            "distance": round(self.distance, 3),
            "confidence": round(self.confidence, 3),
            "source": self.source,
        }


@dataclass(slots=True)
class ArenaSettings:
    width: float = 6.0
    depth: float = 6.0
    wall_height: float = 0.6
    agent_radius: float = 0.18
    step_length: float = 0.30
    turn_angle: float = math.radians(45.0)
    max_free_distance: float = 0.40   # longest single free drive (m)
    camera_fov: float = math.radians(100.0)
    camera_range: float = 4.0
    distance_noise: float = 0.04
    bearing_noise: float = math.radians(2.0)


class Environment3D:
    """Continuous arena backend used by the ``space3d`` level."""

    backend_name = "virtual-3d"
    is_3d = True
    supports_level_editor = False

    def __init__(
        self,
        agents: Iterable[Any],
        *,
        simulation: Any | None = None,
        settings: ArenaSettings | None = None,
        rng: Optional[random.Random] = None,
    ) -> None:
        self.simulation = simulation
        self.settings = settings or ArenaSettings()
        self.rng = rng or random.Random()
        self.gui = None
        self.world_revision = 0
        self.static_revision = 0
        self.level_type = "space3d"
        self.level_name = "3D Arena"
        # The grid-oriented GUI and exports check ``level_matrix``; the arena
        # deliberately has none.
        self.level_matrix: list[list[list[Any]]] = []
        self.extinguished_fires: list[dict[str, Any]] = []
        self.poses: dict[int, Pose3D] = {}
        self.colours: dict[int, str] = {}
        self._agents: dict[int, Any] = {}
        self._order: list[int] = []
        self.bump_count: dict[str, int] = {}
        self.last_contact: dict[str, dict[str, Any]] = {}
        self.trails: dict[str, list[tuple[float, float]]] = {}
        for index, agent in enumerate(agents):
            self._place(agent, index)

    # ------------------------------------------------------------------
    # Setup
    # ------------------------------------------------------------------
    def _place(self, agent: Any, index: int) -> None:
        colour = colour_for_index(index)
        identifier = id(agent)
        self._agents[identifier] = agent
        self._order.append(identifier)
        self.colours[identifier] = colour
        setattr(agent, "group_colour", colour)
        setattr(agent, "enemy_colour", enemy_colour(colour))
        setattr(agent, "pokemon", COLOUR_POKEMON[colour])
        radius = self.settings.agent_radius
        for _attempt in range(500):
            pose = Pose3D(
                self.rng.uniform(radius * 2, self.settings.width - radius * 2),
                self.rng.uniform(radius * 2, self.settings.depth - radius * 2),
                self.rng.uniform(-math.pi, math.pi),
            )
            if self._is_free(pose.x, pose.y, ignore=identifier, margin=radius * 2):
                break
        self.poses[identifier] = pose
        self.trails[str(getattr(agent, "name", identifier))] = [(pose.x, pose.y)]

    # ------------------------------------------------------------------
    # Generic environment API used by runtime, GUI and exports
    # ------------------------------------------------------------------
    @property
    def agent_count(self) -> int:
        return len(self.poses)

    def agents(self) -> list[Any]:
        return [self._agents[i] for i in self._order if i in self.poses]

    def agent_by_name(self, name: str) -> Any | None:
        for agent in self.agents():
            if str(getattr(agent, "name", "")) == str(name):
                return agent
        return None

    def pose_of(self, agent: Any) -> Pose3D | None:
        return self.poses.get(id(agent))

    def colour_of(self, agent: Any) -> str:
        return self.colours.get(id(agent), "none")

    def find_agent(self, agent: Any) -> tuple[int, int] | None:
        """Grid-compatible position (0.5 m cells) for generic code."""
        pose = self.poses.get(id(agent))
        if pose is None:
            return None
        return (int(pose.y // 0.5), int(pose.x // 0.5))

    def positioned_agents(self) -> tuple[tuple[Any, tuple[int, int]], ...]:
        return tuple(
            (agent, position)
            for agent in self.agents()
            if (position := self.find_agent(agent)) is not None
        )

    def target_positions(self) -> list[tuple[int, int]]:
        return []

    def render_reached_targets(self) -> frozenset:
        return frozenset()

    def consume_render_changes(self) -> None:
        return None

    def objects_at(self, _row: int, _column: int) -> list[Any]:
        return []

    def is_blocked(self, _row: int, _column: int) -> bool:
        return False

    def set_gui(self, gui: Any) -> None:
        self.gui = gui

    def close(self) -> None:
        return None

    def mark_static_changed(self) -> None:
        self.static_revision += 1
        self.world_revision += 1

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------
    def _is_free(
        self,
        x: float,
        y: float,
        *,
        ignore: int | None = None,
        margin: float | None = None,
    ) -> bool:
        radius = self.settings.agent_radius
        if not (radius <= x <= self.settings.width - radius):
            return False
        if not (radius <= y <= self.settings.depth - radius):
            return False
        limit = (margin if margin is not None else radius * 2) ** 2
        for identifier, pose in self.poses.items():
            if identifier == ignore:
                continue
            if (pose.x - x) ** 2 + (pose.y - y) ** 2 < limit:
                return False
        return True

    def clearance(self, agent: Any, heading: float, distance: float) -> float:
        """Free distance along ``heading`` before hitting a wall or agent."""
        pose = self.poses.get(id(agent))
        if pose is None:
            return 0.0
        step = 0.05
        travelled = 0.0
        while travelled < distance:
            travelled = min(distance, travelled + step)
            x = pose.x + math.cos(heading) * travelled
            y = pose.y + math.sin(heading) * travelled
            if not self._is_free(x, y, ignore=id(agent)):
                return max(0.0, travelled - step)
        return distance

    def contact_info(self, agent: Any, direction: float, distance: float) -> dict[str, str]:
        """Software contact sensor: what blocks a drive along ``direction``.

        Returns ``obstacle`` (wall/agent), ``wall`` (north/south/east/west or
        none), ``colour`` of a blocking agent and the egocentric ``side``
        (front when driving forward, rear when reversing).
        """
        pose = self.poses.get(id(agent))
        info = {"obstacle": "unknown", "wall": "none", "colour": "none", "side": "front"}
        if pose is None:
            return info
        info["side"] = "front" if abs(normalize_angle(direction - pose.heading)) < math.pi / 2 else "rear"
        free = self.clearance(agent, direction, distance)
        x = pose.x + math.cos(direction) * (free + 0.05)
        y = pose.y + math.sin(direction) * (free + 0.05)
        radius = self.settings.agent_radius
        identifier = id(agent)
        for other_id, other in self.poses.items():
            if other_id != identifier and (other.x - x) ** 2 + (other.y - y) ** 2 < (radius * 2) ** 2:
                info["obstacle"] = "agent"
                for candidate in getattr(self.simulation, "spatial_agents", ()) or ():
                    if id(candidate) == other_id:
                        info["colour"] = str(getattr(candidate, "group_colour", "none"))
                return info
        walls = {
            "west": x - radius,
            "east": self.settings.width - radius - x,
            "south": y - radius,
            "north": self.settings.depth - radius - y,
        }
        info["obstacle"] = "wall"
        info["wall"] = min(walls, key=walls.get)
        return info

    def nearest_wall(self, agent: Any, radius: float = 0.5) -> dict[str, Any] | None:
        """Software wall sensing: closest wall within ``radius`` (egocentric)."""
        pose = self.poses.get(id(agent))
        if pose is None:
            return None
        distances = self.wall_distances(agent)
        wall = min(distances, key=distances.get)
        gap = distances[wall] - self.settings.agent_radius
        if gap > radius:
            return None
        normal = {"east": 0.0, "north": math.pi / 2, "west": math.pi, "south": -math.pi / 2}[wall]
        relative = normalize_angle(normal - pose.heading)
        if abs(relative) <= math.pi / 4:
            side = "front"
        elif abs(relative) >= 3 * math.pi / 4:
            side = "rear"
        else:
            side = "left" if relative > 0 else "right"
        return {"wall": wall, "side": side, "gap": max(0.0, gap)}

    def wall_distances(self, agent: Any) -> dict[str, float]:
        pose = self.poses.get(id(agent))
        if pose is None:
            return {}
        return {
            "west": pose.x,
            "east": self.settings.width - pose.x,
            "south": pose.y,
            "north": self.settings.depth - pose.y,
        }

    # ------------------------------------------------------------------
    # Motor primitives
    # ------------------------------------------------------------------
    def primitive_for_key(self, key: str) -> tuple[float, float] | None:
        """Return (rotation, distance) for a manual key."""
        settings = self.settings
        return {
            "W": (0.0, settings.step_length),
            "S": (0.0, -settings.step_length),
            "A": (settings.turn_angle, 0.0),
            "D": (-settings.turn_angle, 0.0),
        }.get(str(key).upper())

    def apply_primitive(self, agent: Any, rotation: float, distance: float) -> bool:
        """Rotate, then drive; a blocked drive is a bump (no movement)."""
        pose = self.poses.get(id(agent))
        if pose is None:
            return False
        heading = normalize_angle(pose.heading + rotation)
        if abs(distance) > 1e-9:
            direction = heading if distance > 0 else heading + math.pi
            free = self.clearance(agent, direction, abs(distance))
            if free + 1e-6 < abs(distance):
                pose.heading = heading
                self._changed(agent)
                contact = self.contact_info(agent, direction, abs(distance))
                self.register_bumping(agent, reason="collision", source="software", **contact)
                return False
            pose.x += math.cos(direction) * abs(distance)
            pose.y += math.sin(direction) * abs(distance)
        pose.heading = heading
        trail = self.trails.setdefault(str(getattr(agent, "name", id(agent))), [])
        trail.append((pose.x, pose.y))
        if len(trail) > 400:
            del trail[: len(trail) - 400]
        self._changed(agent)
        return True

    def _move_key(self, agent: Any, key: str) -> bool:
        primitive = self.primitive_for_key(key)
        if primitive is None:
            return False
        return self.apply_primitive(agent, *primitive)

    def move_agent_top(self, agent: Any) -> bool:
        return self._move_key(agent, "W")

    def move_agent_bottom(self, agent: Any) -> bool:
        return self._move_key(agent, "S")

    def move_agent_left(self, agent: Any) -> bool:
        return self._move_key(agent, "A")

    def move_agent_right(self, agent: Any) -> bool:
        return self._move_key(agent, "D")

    def move_agent_free(self, agent: Any) -> bool:
        """Free motion: rotate by any angle, then drive any distance.

        The agent's adapter leaves ``planned_primitive = (rotation_rad,
        distance_m)`` on the agent; the ACT-R model triggers it with key F.
        """
        primitive = getattr(agent, "planned_primitive", None)
        if not primitive:
            return False
        setattr(agent, "planned_primitive", None)
        rotation, distance = primitive
        limit = self.settings.max_free_distance
        distance = max(-limit, min(limit, float(distance)))
        return self.apply_primitive(agent, normalize_angle(float(rotation)), distance)

    def move_agent(self, agent: Any, dr: int, dc: int) -> bool:
        key = {(-1, 0): "W", (1, 0): "S", (0, -1): "A", (0, 1): "D"}.get((dr, dc))
        return self._move_key(agent, key) if key else False

    def _changed(self, agent: Any | None) -> None:
        self.world_revision += 1
        for candidate in getattr(self.simulation, "spatial_agents", ()) or ():
            marker = getattr(candidate, "mark_perception_dirty", None)
            if callable(marker):
                marker()
        refresh = getattr(self.gui, "refresh", None)
        if callable(refresh):
            refresh()

    def register_bumping(self, agent: Any, *, reason: str = "collision", **contact: Any) -> None:
        """Report a contact to the agent (software sensor or robot bumper)."""
        name = str(getattr(agent, "name", ""))
        self.bump_count[name] = self.bump_count.get(name, 0) + 1
        self.last_contact[name] = dict(contact, reason=reason)
        middleman = getattr(agent, "middleman", None)
        detect = getattr(middleman, "detect_bump", None)
        if callable(detect):
            detect(agent, reason=reason, **contact)

    def remove_agent_from_game(self, agent: Any) -> None:
        identifier = id(agent)
        self.poses.pop(identifier, None)
        self._changed(agent)

    # ------------------------------------------------------------------
    # Perception
    # ------------------------------------------------------------------
    def simulated_detections(self, agent: Any) -> list[ColourDetection]:
        pose = self.poses.get(id(agent))
        if pose is None:
            return []
        settings = self.settings
        detections: list[ColourDetection] = []
        for identifier, other in self.poses.items():
            if identifier == id(agent):
                continue
            dx, dy = other.x - pose.x, other.y - pose.y
            distance = math.hypot(dx, dy)
            if distance > settings.camera_range or distance < 1e-6:
                continue
            bearing = normalize_angle(math.atan2(dy, dx) - pose.heading)
            if abs(bearing) > settings.camera_fov / 2:
                continue
            if self._occluded(pose, other, identifier, id(agent)):
                continue
            detections.append(
                ColourDetection(
                    colour=self.colours.get(identifier, "none"),
                    bearing=bearing + self.rng.gauss(0.0, settings.bearing_noise),
                    distance=max(0.05, distance + self.rng.gauss(0.0, settings.distance_noise)),
                )
            )
        detections.sort(key=lambda item: item.distance)
        return detections

    def _occluded(self, viewer: Pose3D, target: Pose3D, target_id: int, viewer_id: int) -> bool:
        """A nearer agent standing on the line of sight hides the target."""
        dx, dy = target.x - viewer.x, target.y - viewer.y
        length_sq = dx * dx + dy * dy
        for identifier, other in self.poses.items():
            if identifier in {target_id, viewer_id}:
                continue
            t = ((other.x - viewer.x) * dx + (other.y - viewer.y) * dy) / length_sq
            if not 0.0 < t < 1.0:
                continue
            px, py = viewer.x + t * dx, viewer.y + t * dy
            if math.hypot(other.x - px, other.y - py) < self.settings.agent_radius * 0.9:
                return True
        return False

    def detections_for(self, agent: Any) -> list[ColourDetection]:
        return self.simulated_detections(agent)

    # Visual frame for the pyactr vision module: one visual object per
    # detected agent, ``text`` = its colour, ``screen_x`` = bearing (320 is
    # straight ahead, 6.4 px per degree, left is smaller), ``screen_y`` =
    # distance in centimetres.
    SCREEN_CENTRE_X = 320
    PIXELS_PER_DEGREE = 6.4

    @classmethod
    def visual_frame(cls, detections: Iterable["ColourDetection"]) -> dict[str, dict[str, Any]]:
        frame: dict[str, dict[str, Any]] = {}
        for index, item in enumerate(detections):
            screen_x = cls.SCREEN_CENTRE_X - math.degrees(item.bearing) * cls.PIXELS_PER_DEGREE
            frame[f"agent{index}"] = {
                "text": str(item.colour),
                "position": (
                    int(round(min(639.0, max(0.0, screen_x)))),
                    int(round(max(1.0, item.distance * 100.0))),
                ),
            }
        return frame

    def agent_stimulus(self, agent: Any):
        """Middleman hook: publish camera detections as pyactr visual objects."""
        detections = self.detections_for(agent)
        pose = self.poses.get(id(agent))
        agent.visual_stimuli = [item.to_dict() for item in detections]
        agent.camera_detections = detections
        agent.visual_metadata = {
            "pose": pose.as_tuple() if pose else None,
            "colour": self.colour_of(agent),
            "arena": (self.settings.width, self.settings.depth),
        }
        agent.visual_frame_origin = (0, 0)
        agent.visual_frame_valid_positions = set()
        return [set()], [self.visual_frame(detections)]

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------
    def serialize(self) -> dict[str, Any]:
        return {
            "backend": self.backend_name,
            "kind": "space3d",
            "arena": {
                "width": self.settings.width,
                "depth": self.settings.depth,
                "wall_height": self.settings.wall_height,
            },
            "agents": [
                {
                    "name": str(getattr(agent, "name", "")),
                    "colour": self.colour_of(agent),
                    "enemy_colour": enemy_colour(self.colour_of(agent)),
                    "enemy_colours": list(enemy_colours(self.colour_of(agent))),
                    "pokemon": COLOUR_POKEMON.get(self.colour_of(agent)),
                    "pose": list(self.poses[id(agent)].as_tuple()),
                    "bumps": self.bump_count.get(str(getattr(agent, "name", "")), 0),
                }
                for agent in self.agents()
            ],
        }


class RosEnvironment3D(Environment3D):
    """Real TurtleBots in the arena; the 3D view is their digital twin.

    Motor primitives are executed by the robots (rotate, then drive). The
    issuing agent is held until the robot has finished; the twin pose is then
    updated by the same primitive (dead reckoning). Perception uses the
    TurtleBot camera colour detector when frames arrive and falls back to the
    twin geometry otherwise.
    """

    backend_name = "ros-3d"

    def __init__(self, agents: Iterable[Any], *, simulation: Any, ros_config: Any, **kwargs: Any) -> None:
        agents = list(agents)
        super().__init__(agents, simulation=simulation, **kwargs)
        from simulation.integrations.ros_turtle_bridge import RosTurtleBridge, SimulatedTurtleBridge

        dry = bool(getattr(ros_config, "dry_run", False))
        if dry:
            self.backend_name = "ros-3d-dry-run"
        self._pending: dict[str, tuple[Any, float, float]] = {}
        self.bridge = (SimulatedTurtleBridge if dry else RosTurtleBridge)(
            agents=list(getattr(simulation, "agent_list", agents)),
            config=ros_config,
            on_motion_finished=self._finished_threadsafe,
            on_error=self._error_threadsafe,
            enable_camera=True,
        )
        self.bridge.start()

    def _post(self, callback: Any, *args: Any) -> None:
        poster = getattr(self.simulation, "post_external_event", None)
        if callable(poster):
            poster(callback, *args)
        else:
            callback(*args)

    def _finished_threadsafe(self, name: str, success: bool, bumped: bool = False) -> None:
        self._post(self._finished, name, success, bumped)

    def _error_threadsafe(self, name: str, message: str) -> None:
        callback = getattr(self.simulation, "external_motion_error", None)
        if callable(callback):
            self._post(callback, name, message)

    def apply_primitive(self, agent: Any, rotation: float, distance: float) -> bool:
        name = str(getattr(agent, "name", ""))
        if name in self._pending:
            return False
        # The twin predicts collisions with walls/other robots before sending.
        if abs(distance) > 1e-9:
            pose = self.poses.get(id(agent))
            if pose is not None:
                heading = normalize_angle(pose.heading + rotation)
                direction = heading if distance > 0 else heading + math.pi
                if self.clearance(agent, direction, abs(distance)) + 1e-6 < abs(distance):
                    # Software safeguard: the robot is never sent into a wall.
                    pose.heading = heading
                    contact = self.contact_info(agent, direction, abs(distance))
                    self.register_bumping(agent, reason="twin-collision", source="software", **contact)
                    return False
        self._pending[name] = (agent, rotation, distance)
        started = getattr(self.simulation, "external_motion_started", None)
        if callable(started):
            started(name, None)
        if not self.bridge.move_primitive(agent, rotation, distance):
            self._pending.pop(name, None)
            finished = getattr(self.simulation, "external_motion_finished", None)
            if callable(finished):
                finished(name, False)
            return False
        return True

    def _finished(self, name: str, success: bool, bumped: bool) -> None:
        pending = self._pending.pop(name, None)
        if pending is not None:
            agent, rotation, distance = pending
            if success:
                Environment3D.apply_primitive(self, agent, rotation, distance)
            else:
                pose = self.poses.get(id(agent))
                if pose is not None:
                    pose.heading = normalize_angle(pose.heading + rotation)
                if bumped:
                    # Hardware bumper; the twin names what was probably hit.
                    contact = {"obstacle": "unknown", "wall": "none", "colour": "none", "side": "front"}
                    if pose is not None:
                        direction = pose.heading if distance >= 0 else pose.heading + math.pi
                        contact = self.contact_info(agent, direction, abs(distance) + 0.3)
                        free = self.clearance(agent, direction, abs(distance) + 0.3)
                        if free + 1e-6 >= abs(distance) + 0.3:
                            contact["obstacle"] = "unknown"
                            contact["wall"] = "none"
                    self.register_bumping(agent, reason="ros-bumper", source="bumper", **contact)
        finished = getattr(self.simulation, "external_motion_finished", None)
        if callable(finished):
            finished(name, success)

    def detections_for(self, agent: Any) -> list[ColourDetection]:
        getter = getattr(self.bridge, "camera_detections", None)
        if callable(getter):
            detections = getter(agent)
            if detections is not None:
                return detections
        return self.simulated_detections(agent)

    def has_pending_motion(self, agent_name: str | None = None) -> bool:
        return bool(self._pending) if agent_name is None else str(agent_name) in self._pending

    def robot_status(self) -> list[dict[str, Any]]:
        snapshot = getattr(self.bridge, "status_snapshot", None)
        return list(snapshot()) if callable(snapshot) else []

    def emergency_stop(self) -> None:
        cancel = getattr(self.bridge, "cancel_all", None)
        if callable(cancel):
            cancel()

    def close(self) -> None:
        self.bridge.close()
