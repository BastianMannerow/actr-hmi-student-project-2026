"""Adapter for the 3D Squirtle variant without the pyactr visual module.

It reads camera detections directly from the environment (no visual module).

The adapter is invoked once after each production that hands control to it
(goal states named ``adapter_*``). It never runs cognition in parallel: it
performs one bounded computation, writes the purpose-specific imaginal
buffers and sets exactly one next goal state.

Responsibilities

* **Boolean group logic** – own colour vs. perceived colour vs. hostile
  colour decides in-group / out-group / neutral (written to declarative
  memory as ``group_membership`` chunks).
* **Arithmetic** – camera bearing/distance → arena coordinates, salience of
  detections, track velocities, exponential confidence decay, steering
  vectors and collision prediction.
* **Dynamic situational awareness** – agents that leave the camera view are
  kept as tracks (``agent_track`` chunks). Their position is extrapolated,
  their confidence decays over time and drops faster when the predicted
  location is inside the camera view but nobody is seen there.
"""

from __future__ import annotations

import math
import random
from typing import Any

import pyactr as actr

from simulation.integrations import pyactr_extension
from simulation.world import space3d


class Squirtle3DNoVisModuleAdapter:
    """Adapter for ``agents/3DSquirtleNoVisModule.py`` (class ``Squirtle3DNoVisModule``)."""

    COLOURS = space3d.GROUP_COLOURS

    COMFORT_DISTANCE = 0.75     # preferred distance to in-group members (m)
    TOO_CLOSE = 0.45            # back off below this distance (m)
    FLEE_RADIUS = 2.2           # out-group closer than this triggers fleeing
    SAFETY_MARGIN = 0.12        # extra free space required for a step (m)
    TRACK_GATE = 1.2            # association gate for track updates (m)
    TRACK_TAU = 25.0            # confidence time constant (ACT-R seconds)
    HIGH_CONFIDENCE = 0.35
    FORGET_CONFIDENCE = 0.05
    ALIGN_TOLERANCE = math.radians(25.0)
    EPISODE_RING = 30
    IMAGINAL_DELAYS = {
        "self_model_imaginal": 0.20,
        "perception_imaginal": 0.10,
        "social_imaginal": 0.15,
        "awareness_imaginal": 0.20,
        "navigation_imaginal": 0.15,
        "safety_imaginal": 0.10,
        "hazard_imaginal": 0.05,
    }
    MIN_ADAPTER_DELAY = 0.05
    WALL_SENSE_RANGE = 0.35   # m gap to a wall that counts as "near"

    def __init__(self, _environment=None):
        self.agent_construct = None
        self.rng = random.Random()
        self.own_colour = "none"
        self.enemy_colour = "none"            # single enemy, or "others"
        self.enemy_colours: frozenset[str] = frozenset()
        self.friend_colours: frozenset[str] = frozenset()
        self.tracks: dict[str, dict[str, float | str]] = {}
        self.track_serial = 0
        self.attended: dict[str, Any] | None = None
        self.attended_track: str | None = None
        self.planned_action = "turn_left"
        self.planned_primitive: tuple[float, float] | None = None
        self.plan_reason = "progress"
        self.focus_relation = "none"
        self.pose_before: tuple[float, float, float] | None = None
        self.ingroup_visible_before = False
        self.enemy_distance_before: float | None = None
        self.bumped = False
        self.contact: dict[str, str] | None = None
        self.contact_counter = 0
        self.hazard_state: tuple[str, str, str, str] | None = None
        self.episode_counter = 0
        self.roam_heading: float | None = None
        self.roam_steps = 0
        self._pending_production_handoff: str | None = None
        self._pending_imaginal_delay = 0.0
        self._memory_keys: dict[tuple[str, str], Any] = {}

    # ------------------------------------------------------------------
    # Dispatch (one handler per production hand-off)
    # ------------------------------------------------------------------
    def extending_actr(self) -> None:
        agent = self.agent_construct
        if agent is None:
            return
        fired = pyactr_extension.get_production_fired(agent)
        if fired:
            # Execute on the following event, after the rule's own buffer
            # writes have been applied (same protocol as SquirtleAdapter).
            self._pending_production_handoff = fired
            return
        production = self._pending_production_handoff
        self._pending_production_handoff = None
        if not production:
            return

        if production == "IDENTITY_establish_self":
            self._establish_identity()
        elif production in {"SENSE_scan_for_friends", "SENSE_scan_for_threats"}:
            self._perceive_and_attend(production.endswith("friends"))
        elif production == "DECIDE_approach_ingroup":
            self._plan_approach()
        elif production == "DECIDE_flee_outgroup":
            self._plan_flee()
        elif production in {"DECIDE_ignore_neutral", "DECIDE_explore_roam"}:
            self._plan_explore()
        elif production == "DECIDE_explore_look_around":
            self._plan_scan_turn()
        elif production == "DECIDE_blend_approach_avoid":
            self._plan_blend()
        elif production == "AWARE_search_lost_ingroup":
            self._plan_search_estimate()
        elif production == "AWARE_avoid_lost_outgroup":
            self._plan_avoid_estimate()
        elif production in {
            "HAZARD_wall_front_back_off",
            "HAZARD_wall_rear_drive_on",
            "HAZARD_agent_front_turn_left",
            "HAZARD_agent_front_turn_right",
            "HAZARD_agent_rear_drive_on",
            "HAZARD_unknown_front_back_off",
            "HAZARD_unknown_rear_drive_on",
        }:
            self._check_decided_action()
        elif production in {"MOVE_safety_veto", "MOVE_wall_ahead_veto"}:
            self._plan_evade()
        elif production in {
            "MOVE_execute_forward",
            "MOVE_execute_backward",
            "MOVE_execute_turn_left",
            "MOVE_execute_turn_right",
            "MOVE_execute_steer",
        }:
            self._remember_pre_motion_state()
        elif production == "OUTCOME_inspect_motion":
            self._evaluate_motion()

    def on_bump_detected(self, *, reason: str = "collision", **details) -> None:
        """Contact from the hardware bumper or the software contact sensor."""
        self.bumped = True
        self.contact = {
            "obstacle": str(details.get("obstacle", "unknown")),
            "wall": str(details.get("wall", "none")),
            "side": str(details.get("side", "front")),
            "source": str(details.get("source", "bumper" if "ros" in reason else "software")),
        }

    # ------------------------------------------------------------------
    # IDENTITY: boolean group logic
    # ------------------------------------------------------------------
    def _establish_identity(self) -> None:
        agent = self.agent_construct
        self.own_colour = str(getattr(agent, "group_colour", "blue"))
        # Group rules live in simulation/world/space3d.py (ENEMY_COLOURS).
        self.enemy_colour = space3d.enemy_colour(self.own_colour)
        self.enemy_colours = frozenset(space3d.enemy_colours(self.own_colour))
        self.friend_colours = frozenset(space3d.friend_colours(self.own_colour))
        for colour in self.COLOURS:
            relation = self._relation(colour)
            valence = {"ingroup": "positive", "outgroup": "negative", "neutral": "neutral"}[relation]
            tendency = {"ingroup": "approach", "outgroup": "avoid", "neutral": "ignore"}[relation]
            self._upsert_memory(
                "group_membership",
                colour,
                actr.chunkstring(
                    string=f"""
                        isa group_membership
                        colour {colour}
                        relation {relation}
                        valence {valence}
                        tendency {tendency}
                    """
                ),
            )
        self._write_imaginal(
            "self_model_imaginal",
            f"""
                isa self_model
                colour {self.own_colour}
                enemy_colour {self.enemy_colour}
                enemy_scope {"all" if len(self.enemy_colours) > 1 else "single"}
                friend_colour {space3d.FRIEND_COLOUR if self.own_colour != space3d.FRIEND_COLOUR else "none"}
                pokemon {getattr(agent, 'pokemon', 'Schiggy')}
            """,
        )
        self._sense_walls()  # hazard_imaginal is always populated
        self._set_goal("SENSE", "scan", "none", "identity_ready")

    # ------------------------------------------------------------------
    # SENSE: perception, track maintenance and attention
    # ------------------------------------------------------------------
    def _perceive_and_attend(self, friends_first: bool = False) -> None:
        detections = self._detections()
        pose = self._pose()
        now = self._now()
        seen_tracks = self._update_tracks(detections, pose, now)
        self._decay_tracks(pose, now, seen_tracks)
        self._sense_walls()

        if detections:
            # Salience: proximity, boosted for the hostile colour (threats
            # are attended first), centred detections slightly preferred.
            # ACT-R chose the priority by base utility (SENSE_scan_for_*):
            # the preferred group is attended first, then by proximity.
            preferred = self.friend_colours if friends_first else self.enemy_colours

            def salience(item: dict[str, Any]) -> float:
                proximity = 1.0 / max(0.2, float(item["distance"]))
                priority = 0.8 if item["colour"] in preferred else 0.0
                centrality = 0.3 * (1.0 - min(1.0, abs(float(item["bearing"])) / math.pi))
                return proximity + priority + centrality

            focus = max(detections, key=salience)
            self.attended = focus
            self._write_imaginal(
                "perception_imaginal",
                f"""
                    isa percept
                    status seen
                    focus_colour {focus['colour']}
                    focus_side {self._side(float(focus['bearing']))}
                    proximity {self._proximity(float(focus['distance']))}
                    visible_count {len(detections)}
                    counterpart {self._counterpart(focus, detections)}
                """,
            )
            self._set_goal("APPRAISE", "request_group", str(focus["colour"]), "seen")
            return

        self.attended = None
        self._write_imaginal(
            "perception_imaginal",
            """
                isa percept
                status none
                focus_colour none
                focus_side none
                proximity none
                visible_count 0
                counterpart no
            """,
        )
        lost = self._most_relevant_lost_track(pose)
        if lost is not None:
            track_id, track = lost
            self.attended_track = track_id
            bearing, distance = self._relative(pose, float(track["x"]), float(track["y"]))
            self._write_imaginal(
                "awareness_imaginal",
                f"""
                    isa awareness
                    status lost
                    track_id {track_id}
                    colour {track['colour']}
                    est_side {self._side(bearing)}
                    est_proximity {self._proximity(distance)}
                    confidence {self._confidence_band(float(track['confidence']))}
                """,
            )
            self._set_goal("AWARE", "recall_track", track_id, "lost")
            return
        self._set_goal("DECIDE", "explore", "none", "nothing_known")

    def _detections(self) -> list[dict[str, Any]]:
        raw = getattr(self.agent_construct, "camera_detections", None) or []
        result = []
        for item in raw:
            result.append(
                {
                    "colour": str(getattr(item, "colour", "none")),
                    "bearing": float(getattr(item, "bearing", 0.0)),
                    "distance": float(getattr(item, "distance", 9.9)),
                }
            )
        return result

    def _update_tracks(
        self,
        detections: list[dict[str, Any]],
        pose: tuple[float, float, float],
        now: float,
    ) -> set[str]:
        """Associate detections with tracks (nearest predicted position)."""
        seen: set[str] = set()
        x0, y0, heading = pose
        for detection in detections:
            angle = heading + float(detection["bearing"])
            x = x0 + math.cos(angle) * float(detection["distance"])
            y = y0 + math.sin(angle) * float(detection["distance"])
            best_id, best_distance = None, self.TRACK_GATE
            for track_id, track in self.tracks.items():
                if track["colour"] != detection["colour"] or track_id in seen:
                    continue
                gap = math.hypot(float(track["x"]) - x, float(track["y"]) - y)
                if gap < best_distance:
                    best_id, best_distance = track_id, gap
            if best_id is None:
                self.track_serial += 1
                best_id = f"track_{detection['colour']}_{self.track_serial}"
                self.tracks[best_id] = {
                    "colour": detection["colour"],
                    "x": x, "y": y, "vx": 0.0, "vy": 0.0,
                    "last_seen": now, "confidence": 1.0,
                }
            else:
                track = self.tracks[best_id]
                dt = max(0.05, now - float(track["last_seen"]))
                # Exponentially smoothed velocity estimate (m per ACT-R s).
                track["vx"] = 0.6 * float(track["vx"]) + 0.4 * (x - float(track["x"])) / dt
                track["vy"] = 0.6 * float(track["vy"]) + 0.4 * (y - float(track["y"])) / dt
                track.update({"x": x, "y": y, "last_seen": now, "confidence": 1.0})
            seen.add(best_id)
            self._store_track(best_id)
        return seen

    def _decay_tracks(self, pose: tuple[float, float, float], now: float, seen: set[str]) -> None:
        width, depth = self._arena_size()
        fov, camera_range = self._camera_limits()
        for track_id in list(self.tracks):
            if track_id in seen:
                continue
            track = self.tracks[track_id]
            dt = max(0.0, now - float(track["last_seen"]))
            # Dead reckoning with damped velocity, clipped to the arena.
            damping = math.exp(-dt / 8.0)
            track["x"] = min(width, max(0.0, float(track["x"]) + float(track["vx"]) * min(dt, 4.0) * damping))
            track["y"] = min(depth, max(0.0, float(track["y"]) + float(track["vy"]) * min(dt, 4.0) * damping))
            track["vx"] = float(track["vx"]) * damping
            track["vy"] = float(track["vy"]) * damping
            confidence = math.exp(-dt / self.TRACK_TAU)
            bearing, distance = self._relative(pose, float(track["x"]), float(track["y"]))
            if abs(bearing) < fov / 2 and distance < camera_range * 0.8:
                # Negative evidence: it should be visible but is not.
                confidence *= 0.5
            track["confidence"] = min(float(track["confidence"]), confidence)
            if float(track["confidence"]) < self.FORGET_CONFIDENCE:
                del self.tracks[track_id]
                continue
            self._store_track(track_id)

    def _most_relevant_lost_track(self, pose):
        best = None
        best_score = 0.0
        for track_id, track in self.tracks.items():
            relation = self._relation(str(track["colour"]))
            _, distance = self._relative(pose, float(track["x"]), float(track["y"]))
            weight = {"ingroup": 1.0, "outgroup": 1.3 if distance < self.FLEE_RADIUS else 0.4}.get(relation, 0.25)
            score = float(track["confidence"]) * weight
            if score > best_score:
                best, best_score = (track_id, track), score
        return best

    def _store_track(self, track_id: str) -> None:
        track = self.tracks[track_id]
        self._upsert_memory(
            "agent_track",
            track_id,
            actr.chunkstring(
                string=f"""
                    isa agent_track
                    track_id {track_id}
                    colour {track['colour']}
                    relation {self._relation(str(track['colour']))}
                    est_x {round(float(track['x']), 1)}
                    est_y {round(float(track['y']), 1)}
                    confidence {self._confidence_band(float(track['confidence']))}
                    last_seen {round(float(track['last_seen']), 1)}
                """
            ),
        )

    # ------------------------------------------------------------------
    # NAVIGATE: vector arithmetic → one motor plan
    # ------------------------------------------------------------------
    def _counterpart(self, focus: dict[str, Any], detections: list[dict[str, Any]]) -> str:
        """Is the opposite urge also present (threat near a friend, or vice versa)?"""
        colour = focus["colour"]
        if colour in self.friend_colours:
            others = [i for i in detections if i["colour"] in self.enemy_colours and float(i["distance"]) < self.FLEE_RADIUS]
        elif colour in self.enemy_colours:
            others = [i for i in detections if i["colour"] in self.friend_colours]
        else:
            others = []
        return "yes" if others else "no"

    def _plan_approach(self) -> None:
        focus = self.attended or {"bearing": 0.0, "distance": self.COMFORT_DISTANCE}
        bearing, distance = float(focus["bearing"]), float(focus["distance"])
        if distance < self.TOO_CLOSE:
            action = "backward"
        elif abs(bearing) > self.ALIGN_TOLERANCE:
            action = "turn_left" if bearing > 0 else "turn_right"
        elif distance > self.COMFORT_DISTANCE:
            action = "forward"
        else:
            # Comfortable distance reached: keep roaming randomly as a group.
            # A step away is corrected by the next approach (cohesion leash).
            action, _ = self._roam_action(self._pose())
        self._commit_plan(action, "cohesion", bearing)

    def _plan_flee(self) -> None:
        pose = self._pose()
        focus = self.attended or {"bearing": 0.0, "distance": 1.0}
        threat_x = math.cos(pose[2] + float(focus["bearing"]))
        threat_y = math.sin(pose[2] + float(focus["bearing"]))
        # Repulsion from the threat plus mild attraction to the in-group.
        vx, vy = -threat_x * 1.5, -threat_y * 1.5
        ingroup = self._ingroup_centroid()
        if ingroup is not None:
            dx, dy = ingroup[0] - pose[0], ingroup[1] - pose[1]
            norm = max(0.1, math.hypot(dx, dy))
            vx += dx / norm * 0.6
            vy += dy / norm * 0.6
        error = self._heading_error(pose, math.atan2(vy, vx))
        if float(focus["distance"]) > self.FLEE_RADIUS and abs(error) <= self.ALIGN_TOLERANCE:
            action = "forward"
        elif abs(error) > self.ALIGN_TOLERANCE:
            action = "turn_left" if error > 0 else "turn_right"
        else:
            action = "forward"
        self._commit_plan(action, "escaped", error)

    def _check_decided_action(self) -> None:
        """ACT-R chose the action (goal focus) and reason (goal outcome)."""
        buffer = pyactr_extension.get_goal(self.agent_construct)
        chunk = next(iter(buffer), None) if buffer else None
        action = str(getattr(chunk, "focus", "") or "").strip()
        reason = str(getattr(chunk, "outcome", "") or "").strip()
        if action not in {"forward", "backward", "turn_left", "turn_right"}:
            action = "turn_left"
        if reason not in {"cohesion", "escaped", "contact", "progress", "hazard"}:
            reason = "progress"
        self._commit_plan(action, reason, 0.0)

    def _plan_explore(self) -> None:
        pose = self._pose()
        ingroup = self._ingroup_centroid()
        if ingroup is not None and self.rng.random() < 0.6:
            error = self._heading_error(pose, math.atan2(ingroup[1] - pose[1], ingroup[0] - pose[0]))
        else:
            error = self.rng.uniform(-math.pi / 3, math.pi / 3)
        clearance = self._clearance(pose[2], 0.8)
        if clearance < 0.5:
            left = self._clearance(pose[2] + math.pi / 2, 1.0)
            right = self._clearance(pose[2] - math.pi / 2, 1.0)
            action = "turn_left" if left >= right else "turn_right"
        elif abs(error) > self.ALIGN_TOLERANCE * 1.6:
            action = "turn_left" if error > 0 else "turn_right"
        else:
            action = "forward"
        self._commit_plan(action, "progress", error)

    def _roam_action(self, pose: tuple[float, float, float]) -> tuple[str, float]:
        """Random roaming with a persistent heading (a few steps at a time).

        Near a wall the new heading points back into the arena, so the
        agent never grinds along the boundary.
        """
        step = self._step_length()
        blocked = self._clearance(pose[2], step + self.SAFETY_MARGIN + 0.25) < step + self.SAFETY_MARGIN + 0.25
        if self.roam_heading is None or self.roam_steps <= 0 or (
            blocked and abs(self._heading_error(pose, self.roam_heading)) <= self.ALIGN_TOLERANCE
        ):
            width, depth = self._arena_size()
            margin = min(pose[0], width - pose[0], pose[1], depth - pose[1])
            if margin < 0.9 or blocked:
                centre = math.atan2(depth / 2 - pose[1], width / 2 - pose[0])
                self.roam_heading = centre + self.rng.uniform(-math.pi / 3, math.pi / 3)
            else:
                self.roam_heading = pose[2] + self.rng.uniform(-2.2, 2.2)
            self.roam_steps = self.rng.randint(3, 7)
        error = self._heading_error(pose, self.roam_heading)
        if abs(error) > self.ALIGN_TOLERANCE:
            return ("turn_left" if error > 0 else "turn_right"), error
        self.roam_steps -= 1
        return "forward", error

    def _plan_scan_turn(self) -> None:
        action = "turn_left" if self.rng.random() < 0.6 else "turn_right"
        self._commit_plan(action, "contact", 0.0)

    def _plan_search_estimate(self) -> None:
        pose = self._pose()
        track = self.tracks.get(self.attended_track or "")
        if track is None:
            self._commit_plan("turn_left", "contact", 0.0)
            return
        error = self._heading_error(pose, math.atan2(float(track["y"]) - pose[1], float(track["x"]) - pose[0]))
        _, distance = self._relative(pose, float(track["x"]), float(track["y"]))
        if distance <= self.COMFORT_DISTANCE * 2.0:
            # The partner is probably right behind/beside us: keep roaming;
            # the estimate drifts away as we move, which pulls us back.
            action, error = self._roam_action(pose)
        elif abs(error) > self.ALIGN_TOLERANCE:
            action = "turn_left" if error > 0 else "turn_right"
        else:
            action = "forward"
        self._commit_plan(action, "contact", error)

    def _plan_avoid_estimate(self) -> None:
        pose = self._pose()
        track = self.tracks.get(self.attended_track or "")
        if track is None:
            self._commit_plan("turn_right", "escaped", 0.0)
            return
        away = math.atan2(pose[1] - float(track["y"]), pose[0] - float(track["x"]))
        error = self._heading_error(pose, away)
        action = "forward" if abs(error) <= self.ALIGN_TOLERANCE else ("turn_left" if error > 0 else "turn_right")
        self._commit_plan(action, "escaped", error)

    def _plan_evade(self) -> None:
        pose = self._pose()
        left = self._clearance(pose[2] + math.pi / 4, 1.0)
        right = self._clearance(pose[2] - math.pi / 4, 1.0)
        self._commit_plan("turn_left" if left >= right else "turn_right", "progress", 0.0)

    def _commit_plan(self, action: str, reason: str, heading_error: float) -> None:
        """Write motor plan and safety assessment, then request the safety check."""
        pose = self._pose()
        risk, band = "low", "free"
        primitive = self.planned_primitive if action == "steer" else None
        self.planned_primitive = None
        if primitive is not None and abs(primitive[1]) > 1e-6:
            heading = pose[2] + primitive[0]
            direction = heading if primitive[1] > 0 else heading + math.pi
            step = abs(primitive[1])
            if self._clearance(direction, step + self.SAFETY_MARGIN) + 1e-6 < step + self.SAFETY_MARGIN:
                risk, band = "high", "blocked"
        if self.agent_construct is not None:
            # The environment executes this on key F (free motion).
            self.agent_construct.planned_primitive = primitive
        if action in {"forward", "backward"}:
            direction = pose[2] if action == "forward" else pose[2] + math.pi
            step = self._step_length()
            clearance = self._clearance(direction, step + self.SAFETY_MARGIN)
            too_close_agent = any(
                float(item["distance"]) < self.TOO_CLOSE + 0.1 and abs(float(item["bearing"])) < math.radians(35)
                for item in self._detections()
            ) and action == "forward"
            if clearance + 1e-6 < step + self.SAFETY_MARGIN or too_close_agent:
                risk, band = "high", "blocked"
            elif clearance < step * 2:
                band = "tight"
        self.planned_action = action
        self.plan_reason = reason
        self._write_imaginal(
            "navigation_imaginal",
            f"""
                isa motor_plan
                action {action}
                reason {reason}
                heading_band {self._heading_band(heading_error)}
            """,
        )
        self._write_imaginal(
            "safety_imaginal",
            f"""
                isa safety_check
                risk {risk}
                clearance_band {band}
            """,
        )
        self._set_goal("MOVE", "check_safety", reason, "plan_ready")

    # ------------------------------------------------------------------
    # BLEND: approach friends and avoid threats in one free motion
    # ------------------------------------------------------------------
    APPROACH_WEIGHT = 1.2   # same ratio as the base utilities (approach > avoid)
    AVOID_WEIGHT = 1.0

    def _plan_blend(self) -> None:
        """Friend and threat are both perceived: one combined steering move.

        Attraction to visible friends (repulsion once closer than the comfort
        distance) plus repulsion from threats inside the flee radius gives a
        desired direction; the robot turns by exactly that angle and drives a
        distance that shrinks near friends. Large turns become reversing.
        """
        detections = self._detections()
        vx = vy = 0.0
        nearest_friend = None
        for item in detections:
            bearing, distance = float(item["bearing"]), float(item["distance"])
            if item["colour"] in self.friend_colours:
                pull = max(-1.0, min(1.0, (distance - self.COMFORT_DISTANCE) / 1.0))
                vx += self.APPROACH_WEIGHT * pull * math.cos(bearing)
                vy += self.APPROACH_WEIGHT * pull * math.sin(bearing)
                if nearest_friend is None or distance < nearest_friend[1]:
                    nearest_friend = (bearing, distance)
            elif item["colour"] in self.enemy_colours and distance < self.FLEE_RADIUS:
                push = (self.FLEE_RADIUS - distance) / self.FLEE_RADIUS + 0.2
                vx -= self.AVOID_WEIGHT * push * math.cos(bearing)
                vy -= self.AVOID_WEIGHT * push * math.sin(bearing)
        magnitude = math.hypot(vx, vy)
        if magnitude < 1e-3:
            self._commit_plan("turn_left", "contact", 0.0)
            return
        rotation = math.atan2(vy, vx)          # egocentric: + is left
        step = self._step_length() * min(1.0, 0.4 + magnitude)
        if abs(rotation) > math.radians(135):
            # Mostly backwards: reverse instead of turning around.
            rotation = rotation - math.copysign(math.pi, rotation)
            step = -step
        if nearest_friend is not None and step > 0:
            ahead = abs(nearest_friend[0] - rotation) < math.radians(35)
            if ahead:
                step = min(step, max(0.0, nearest_friend[1] - self.TOO_CLOSE))
        self.planned_primitive = (rotation, step)
        self._commit_plan("steer", "blend", rotation)

    # ------------------------------------------------------------------
    # OUTCOME: compare before/after (arithmetic + boolean feedback)
    # ------------------------------------------------------------------
    def _remember_pre_motion_state(self) -> None:
        self.pose_before = self._pose()
        detections = self._detections()
        self.ingroup_visible_before = any(item["colour"] in self.friend_colours for item in detections)
        enemies = [item["distance"] for item in detections if item["colour"] in self.enemy_colours]
        self.enemy_distance_before = min(enemies) if enemies else None
        self.bumped = False

    def _evaluate_motion(self) -> None:
        detections = self._detections()
        ingroup = [item for item in detections if item["colour"] in self.friend_colours]
        enemies = [item["distance"] for item in detections if item["colour"] in self.enemy_colours]
        enemy_now = min(enemies) if enemies else None
        if self.bumped:
            outcome = "collision"
            self._register_contact()
        elif self.plan_reason in {"escaped", "blend"} and (
            enemy_now is None
            or (self.enemy_distance_before is not None and enemy_now > self.enemy_distance_before)
        ):
            outcome = "escaped"
        elif ingroup and min(item["distance"] for item in ingroup) <= self.COMFORT_DISTANCE * 1.6:
            outcome = "cohesion"
        elif ingroup and not self.ingroup_visible_before:
            outcome = "contact"
        else:
            outcome = "progress"
        self.bumped = False
        self.episode_counter += 1
        episode_id = f"episode_{self.episode_counter % self.EPISODE_RING}"
        self._upsert_memory(
            "motion_episode",
            episode_id,
            actr.chunkstring(
                string=f"""
                    isa motion_episode
                    episode_id {episode_id}
                    action {self.planned_action}
                    reason {self.plan_reason}
                    outcome {outcome}
                """
            ),
        )
        self._set_goal("EVALUATE", "feedback", self.plan_reason, outcome)

    # ------------------------------------------------------------------
    # HAZARD: wall / contact awareness
    # ------------------------------------------------------------------
    def _sense_walls(self) -> None:
        """Software wall sensing → ``hazard_imaginal`` (near / clear).

        ``ahead blocked`` means a wall is sensed in front within
        WALL_SENSE_RANGE; the MOVE productions then veto a forward step.
        """
        environment = self._environment()
        sense = getattr(environment, "nearest_wall", None)
        near = sense(self.agent_construct, self.WALL_SENSE_RANGE) if callable(sense) else None
        if near is None:
            state = ("clear", "none", "none", "free")
        else:
            ahead = "blocked" if near["side"] == "front" else "free"
            state = ("near", str(near["wall"]), str(near["side"]), ahead)
        if state == self.hazard_state:
            return
        self.hazard_state = state
        status, wall, side, ahead = state
        self._write_imaginal(
            "hazard_imaginal",
            f"""
                isa hazard
                status {status}
                obstacle {"wall" if status == "near" else "none"}
                wall {wall}
                side {side}
                ahead {ahead}
                source software
            """,
        )

    def _register_contact(self) -> None:
        """Store the contact episodically and make it the current hazard."""
        contact = self.contact or {"obstacle": "unknown", "wall": "none", "side": "front", "source": "software"}
        self.contact_counter += 1
        contact_id = f"contact_{self.contact_counter % self.EPISODE_RING}"
        self._upsert_memory(
            "wall_contact",
            contact_id,
            actr.chunkstring(
                string=f"""
                    isa wall_contact
                    contact_id {contact_id}
                    obstacle {contact['obstacle']}
                    wall {contact['wall']}
                    side {contact['side']}
                    source {contact['source']}
                """
            ),
        )
        self.hazard_state = ("contact", contact["wall"], contact["side"], "blocked" if contact["side"] == "front" else "free")
        self._write_imaginal(
            "hazard_imaginal",
            f"""
                isa hazard
                status contact
                obstacle {contact['obstacle']}
                wall {contact['wall']}
                side {contact['side']}
                ahead {self.hazard_state[3]}
                source {contact['source']}
            """,
        )
        self.contact = None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _environment(self):
        middleman = getattr(self.agent_construct, "middleman", None)
        return getattr(middleman, "experiment_environment", None)

    def _pose(self) -> tuple[float, float, float]:
        environment = self._environment()
        pose_of = getattr(environment, "pose_of", None)
        pose = pose_of(self.agent_construct) if callable(pose_of) else None
        if pose is None:
            return (0.0, 0.0, 0.0)
        return (float(pose.x), float(pose.y), float(pose.heading))

    def _now(self) -> float:
        return float(getattr(self.agent_construct, "actr_time", 0.0) or 0.0)

    def _arena_size(self) -> tuple[float, float]:
        settings = getattr(self._environment(), "settings", None)
        return (float(getattr(settings, "width", 6.0)), float(getattr(settings, "depth", 6.0)))

    def _camera_limits(self) -> tuple[float, float]:
        settings = getattr(self._environment(), "settings", None)
        return (
            float(getattr(settings, "camera_fov", math.radians(100))),
            float(getattr(settings, "camera_range", 4.0)),
        )

    def _step_length(self) -> float:
        settings = getattr(self._environment(), "settings", None)
        return float(getattr(settings, "step_length", 0.3))

    def _clearance(self, heading: float, distance: float) -> float:
        environment = self._environment()
        clearance = getattr(environment, "clearance", None)
        if not callable(clearance):
            return distance
        return float(clearance(self.agent_construct, heading, distance))

    def _relation(self, colour: str) -> str:
        return space3d.relation(self.own_colour, colour)

    def _ingroup_centroid(self) -> tuple[float, float] | None:
        points = [
            (float(track["x"]), float(track["y"]), float(track["confidence"]))
            for track in self.tracks.values()
            if track["colour"] in self.friend_colours and float(track["confidence"]) > self.FORGET_CONFIDENCE
        ]
        total = sum(weight for _, _, weight in points)
        if total <= 0:
            return None
        return (
            sum(x * weight for x, _, weight in points) / total,
            sum(y * weight for _, y, weight in points) / total,
        )

    @staticmethod
    def _relative(pose, x: float, y: float) -> tuple[float, float]:
        bearing = math.atan2(y - pose[1], x - pose[0]) - pose[2]
        bearing = (bearing + math.pi) % (2 * math.pi) - math.pi
        return bearing, math.hypot(x - pose[0], y - pose[1])

    @staticmethod
    def _heading_error(pose, desired: float) -> float:
        return (desired - pose[2] + math.pi) % (2 * math.pi) - math.pi

    @staticmethod
    def _side(bearing: float) -> str:
        if abs(bearing) <= math.radians(20):
            return "ahead"
        if abs(bearing) >= math.radians(120):
            return "behind"
        return "left" if bearing > 0 else "right"

    @staticmethod
    def _proximity(distance: float) -> str:
        if distance < 0.8:
            return "near"
        if distance < 2.0:
            return "mid"
        return "far"

    def _confidence_band(self, confidence: float) -> str:
        return "high" if confidence >= self.HIGH_CONFIDENCE else "low"

    @staticmethod
    def _heading_band(error: float) -> str:
        if abs(error) <= math.radians(15):
            return "aligned"
        if abs(error) <= math.radians(60):
            return "slight"
        return "large"

    def _write_imaginal(self, buffer_name: str, chunk_string: str) -> None:
        chunk = actr.chunkstring(string=chunk_string)
        self._pending_imaginal_delay = max(
            self._pending_imaginal_delay, self.IMAGINAL_DELAYS.get(buffer_name, 0.1)
        )
        pyactr_extension.replace_buffer(self.agent_construct, buffer_name, chunk)

    def _upsert_memory(self, chunk_type: str, key: str, chunk) -> None:
        memory = pyactr_extension.get_declarative_memory(self.agent_construct)
        previous = self._memory_keys.get((chunk_type, key))
        if previous is not None:
            try:
                del memory[previous]
            except (KeyError, TypeError):
                pass
        pyactr_extension.add_to_declarative_memory(self.agent_construct, chunk)
        self._memory_keys[(chunk_type, key)] = chunk

    def _set_goal(self, phase: str, state: str, focus: str, outcome: str) -> None:
        chunk = actr.chunkstring(
            string=f"""
                isa arena_goal
                phase {phase}
                state {state}
                focus {focus}
                outcome {outcome}
            """
        )
        delay = max(self.MIN_ADAPTER_DELAY, self._pending_imaginal_delay)
        self._pending_imaginal_delay = 0.0
        pyactr_extension.set_goal(self.agent_construct, chunk, delay=delay)
