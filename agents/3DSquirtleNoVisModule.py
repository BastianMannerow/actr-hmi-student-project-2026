"""3D Squirtle variant WITHOUT the pyactr visual module (comparison agent).

Same task as ``3DSquirtle.py``, but perception does not run through
``visual_location``/``visual``: the adapter reads the camera detections
(colour, bearing, distance) directly from the environment and writes them
into ``perception_imaginal``. Useful to compare both modelling approaches.

The agent roams the object-free 3D arena. Every agent belongs to one of four
colour groups. Squirtle prefers to stay close to its in-group (same colour),
moves away from its out-group (the single hostile colour) and ignores the two
neutral colours. When it loses sight of other agents it keeps a dynamic
situational model of where they probably are and acts on that estimate.

Cognition is strictly sequential: one goal state at a time, no parallel
threads. The goal buffer carries the control flow (``phase``/``state``);
purpose-specific imaginal buffers hold the intermediate representations:

* ``self_model_imaginal``   – own colour, hostile colour, Pokémon identity
* ``perception_imaginal``   – the currently attended camera detection
* ``social_imaginal``       – in-/out-group appraisal of the attended agent
* ``awareness_imaginal``    – estimate of an agent that is out of sight
* ``navigation_imaginal``   – the motor plan (action, reason, heading error)
* ``safety_imaginal``       – collision assessment of the planned action
* ``hazard_imaginal``       – wall/contact awareness (bumper or software sensor)

Group membership is stored as ``group_membership`` chunks in declarative
memory and retrieved by productions. The adapter (``3DSquirtleNoVisModuleAdapter.py``)
performs the boolean and arithmetic work: colour comparisons, coordinate
transforms, track association, confidence decay, vector navigation and
collision prediction, after which it sets the next goal state.
"""

from __future__ import annotations

import pyactr as actr

from simulation.integrations import pyactr_extension


class Squirtle3DNoVisModule:
    """ACT-R controller for group-aware free navigation in the 3D arena."""

    uses_visual_module = False
    analysis_control_slots = ("phase", "state")

    PHASE_IDENTITY = "IDENTITY"
    PHASE_SENSE = "SENSE"
    PHASE_APPRAISE = "APPRAISE"
    PHASE_AWARE = "AWARE"
    PHASE_DECIDE = "DECIDE"
    PHASE_NAVIGATE = "NAVIGATE"
    PHASE_MOVE = "MOVE"
    PHASE_OUTCOME = "OUTCOME"
    PHASE_EVALUATE = "EVALUATE"
    PHASE_HAZARD = "HAZARD"

    UTILITY_NOISE = 0.15
    # The urge to approach friends is a bit stronger than to avoid enemies.
    APPROACH_UTILITY = 1.2
    AVOID_UTILITY = 1.0
    COLLISION_REWARD = -6.0
    COHESION_REWARD = 4.0
    ESCAPE_REWARD = 4.0
    CONTACT_REWARD = 2.0

    IMAGINAL_DELAYS = {
        "self_model_imaginal": 0.20,
        "perception_imaginal": 0.10,
        "social_imaginal": 0.15,
        "awareness_imaginal": 0.20,
        "navigation_imaginal": 0.15,
        "safety_imaginal": 0.10,
        "hazard_imaginal": 0.05,
    }

    def __init__(self, environ):
        self.environ = environ
        self.this_agent_key = None
        self.other_agents_key_list = None
        self.actr_agent = actr.ACTRModel(
            environment=None,
            motor_prepared=True,
            automatic_visual_search=False,
            subsymbolic=True,
        )
        self.initial_goal = None

    # ------------------------------------------------------------------
    # Model construction
    # ------------------------------------------------------------------
    def build_agent(self, agent_list):
        self.this_agent_key = agent_list[0]
        self.other_agents_key_list = agent_list[1:]
        model = self.actr_agent
        model.model_parameters.update(
            {
                "utility_learning": True,
                "utility_alpha": 0.2,
                "utility_noise": self.UTILITY_NOISE,
                # Approach vs. avoid is a disposition: fixed base utilities
                # (APPROACH_UTILITY > AVOID_UTILITY), not learned.
                "fixed_utility_rules": ("SENSE_scan_for_friends", "SENSE_scan_for_threats"),
                "baselevel_learning": False,
                "automatic_visual_search": False,
            }
        )
        pyactr_extension.fix_utility_learning()
        self._declare_chunk_types()
        self._seed_semantic_memory(model)

        self.initial_goal = actr.chunkstring(
            string=f"""
                isa arena_goal
                phase {self.PHASE_IDENTITY}
                state start
                focus none
                outcome none
            """
        )
        for buffer_name, delay in self.IMAGINAL_DELAYS.items():
            model.set_goal(name=buffer_name, delay=delay)

        self._add_identity_productions(model)
        self._add_sensing_productions(model)
        self._add_appraisal_productions(model)
        self._add_awareness_productions(model)
        self._add_decision_productions(model)
        self._add_movement_productions(model)
        self._add_evaluation_productions(model)
        self._add_hazard_productions(model)
        return model

    @staticmethod
    def _declare_chunk_types() -> None:
        actr.chunktype("arena_goal", "phase state focus outcome")
        actr.chunktype("group_membership", "colour relation valence tendency")
        actr.chunktype("colour_identity", "colour pokemon")
        actr.chunktype(
            "agent_track",
            "track_id colour relation est_x est_y confidence last_seen",
        )
        actr.chunktype(
            "motion_episode",
            "episode_id action reason outcome",
        )
        actr.chunktype("self_model", "colour enemy_colour enemy_scope friend_colour pokemon")
        actr.chunktype(
            "percept",
            "status focus_colour focus_side proximity visible_count counterpart",
        )
        actr.chunktype("social_appraisal", "colour relation tendency")
        actr.chunktype(
            "awareness",
            "status track_id colour est_side est_proximity confidence",
        )
        actr.chunktype("motor_plan", "action reason heading_band")
        actr.chunktype("safety_check", "risk clearance_band")
        # Wall/contact awareness: the current hazard situation (imaginal)
        # and every contact as an episodic chunk in declarative memory.
        actr.chunktype("hazard", "status obstacle wall side ahead source")
        actr.chunktype("wall_contact", "contact_id obstacle wall side source")

    @staticmethod
    def _seed_semantic_memory(model) -> None:
        """Invariant knowledge: which Pokémon represents which colour."""
        for colour, pokemon in (
            ("blue", "Schiggy"),
            ("red", "Glumanda"),
            ("green", "Bisasam"),
            ("yellow", "Pikachu"),
        ):
            model.dm.add(
                actr.chunkstring(
                    string=f"""
                        isa colour_identity
                        colour {colour}
                        pokemon {pokemon}
                    """
                )
            )

    # ------------------------------------------------------------------
    # IDENTITY: establish the own group and the group memberships
    # ------------------------------------------------------------------
    def _add_identity_productions(self, model) -> None:
        self._transition(
            model,
            f"{self.PHASE_IDENTITY}_establish_self",
            self.PHASE_IDENTITY,
            "start",
            self.PHASE_IDENTITY,
            "adapter_identity",
        )

    # ------------------------------------------------------------------
    # SENSE: read the camera through the adapter
    # ------------------------------------------------------------------
    def _add_sensing_productions(self, model) -> None:
        """Approach vs. avoid compete by base utility.

        Both productions hand the camera image to the adapter; ``focus``
        tells it which agents to attend first (friends or threats). The urge
        to approach is a bit stronger (APPROACH_UTILITY > AVOID_UTILITY).
        """
        for name, priority, utility in (
            ("scan_for_friends", "friends", self.APPROACH_UTILITY),
            ("scan_for_threats", "threats", self.AVOID_UTILITY),
        ):
            model.productionstring(
                name=f"{self.PHASE_SENSE}_{name}",
                string=f"""
                    =g>
                    isa arena_goal
                    phase {self.PHASE_SENSE}
                    state scan
                    focus =focus
                    outcome =outcome
                    =self_model_imaginal>
                    isa self_model
                    colour =own
                    ==>
                    =g>
                    isa arena_goal
                    phase {self.PHASE_SENSE}
                    state adapter_perceive
                    focus {priority}
                    outcome none
                """,
                utility=utility,
            )

    # ------------------------------------------------------------------
    # APPRAISE: classify the attended agent via declarative memory
    # ------------------------------------------------------------------
    def _add_appraisal_productions(self, model) -> None:
        model.productionstring(
            name=f"{self.PHASE_APPRAISE}_request_group",
            string=f"""
                =g>
                isa arena_goal
                phase {self.PHASE_APPRAISE}
                state request_group
                focus =focus
                outcome =outcome
                =perception_imaginal>
                isa percept
                status seen
                focus_colour =colour
                ==>
                =g>
                isa arena_goal
                phase {self.PHASE_APPRAISE}
                state await_group
                focus =colour
                outcome none
                +retrieval>
                isa group_membership
                colour =colour
            """,
        )
        for relation, tendency in (
            ("ingroup", "approach"),
            ("outgroup", "avoid"),
            ("neutral", "ignore"),
        ):
            model.productionstring(
                name=f"{self.PHASE_APPRAISE}_classify_{relation}",
                string=f"""
                    =g>
                    isa arena_goal
                    phase {self.PHASE_APPRAISE}
                    state await_group
                    focus =colour
                    outcome =outcome
                    =retrieval>
                    isa group_membership
                    colour =colour
                    relation {relation}
                    tendency {tendency}
                    ==>
                    +social_imaginal>
                    isa social_appraisal
                    colour =colour
                    relation {relation}
                    tendency {tendency}
                    =g>
                    isa arena_goal
                    phase {self.PHASE_DECIDE}
                    state social
                    focus {relation}
                    outcome none
                """,
            )
        model.productionstring(
            name=f"{self.PHASE_APPRAISE}_membership_unknown",
            string=f"""
                =g>
                isa arena_goal
                phase {self.PHASE_APPRAISE}
                state await_group
                focus =colour
                outcome =outcome
                ?retrieval>
                state error
                ==>
                =g>
                isa arena_goal
                phase {self.PHASE_DECIDE}
                state explore
                focus none
                outcome unknown_colour
            """,
        )

    # ------------------------------------------------------------------
    # AWARE: situational awareness for agents that are out of sight
    # ------------------------------------------------------------------
    def _add_awareness_productions(self, model) -> None:
        model.productionstring(
            name=f"{self.PHASE_AWARE}_recall_track",
            string=f"""
                =g>
                isa arena_goal
                phase {self.PHASE_AWARE}
                state recall_track
                focus =focus
                outcome =outcome
                =awareness_imaginal>
                isa awareness
                status lost
                track_id =track
                ==>
                =g>
                isa arena_goal
                phase {self.PHASE_AWARE}
                state await_track
                focus =track
                outcome none
                +retrieval>
                isa agent_track
                track_id =track
            """,
        )
        for relation, confidence, target_phase, target_state, name in (
            ("ingroup", "high", self.PHASE_NAVIGATE, "adapter_search", "search_lost_ingroup"),
            ("outgroup", "high", self.PHASE_NAVIGATE, "adapter_avoid_estimate", "avoid_lost_outgroup"),
            ("neutral", "high", self.PHASE_DECIDE, "explore", "ignore_lost_neutral"),
        ):
            model.productionstring(
                name=f"{self.PHASE_AWARE}_{name}",
                string=f"""
                    =g>
                    isa arena_goal
                    phase {self.PHASE_AWARE}
                    state await_track
                    focus =track
                    outcome =outcome
                    =retrieval>
                    isa agent_track
                    track_id =track
                    relation {relation}
                    confidence {confidence}
                    ==>
                    =g>
                    isa arena_goal
                    phase {target_phase}
                    state {target_state}
                    focus {relation}
                    outcome estimate_used
                """,
            )
        model.productionstring(
            name=f"{self.PHASE_AWARE}_estimate_too_vague",
            string=f"""
                =g>
                isa arena_goal
                phase {self.PHASE_AWARE}
                state await_track
                focus =track
                outcome =outcome
                =retrieval>
                isa agent_track
                track_id =track
                confidence low
                ==>
                =g>
                isa arena_goal
                phase {self.PHASE_DECIDE}
                state explore
                focus none
                outcome estimate_vague
            """,
        )
        model.productionstring(
            name=f"{self.PHASE_AWARE}_track_forgotten",
            string=f"""
                =g>
                isa arena_goal
                phase {self.PHASE_AWARE}
                state await_track
                focus =track
                outcome =outcome
                ?retrieval>
                state error
                ==>
                =g>
                isa arena_goal
                phase {self.PHASE_DECIDE}
                state explore
                focus none
                outcome track_forgotten
            """,
        )

    # ------------------------------------------------------------------
    # DECIDE: choose the social policy (one at a time)
    # ------------------------------------------------------------------
    def _add_decision_productions(self, model) -> None:
        for relation, tendency, target_state, name, utility in (
            ("ingroup", "approach", "adapter_approach", "approach_ingroup", 0.5),
            ("outgroup", "avoid", "adapter_flee", "flee_outgroup", 1.0),
            ("neutral", "ignore", "adapter_explore", "ignore_neutral", 0.0),
        ):
            model.productionstring(
                name=f"{self.PHASE_DECIDE}_{name}",
                string=f"""
                    =g>
                    isa arena_goal
                    phase {self.PHASE_DECIDE}
                    state social
                    focus {relation}
                    outcome =outcome
                    =social_imaginal>
                    isa social_appraisal
                    relation {relation}
                    tendency {tendency}
                    =perception_imaginal>
                    isa percept
                    counterpart ~yes
                    ==>
                    =g>
                    isa arena_goal
                    phase {self.PHASE_NAVIGATE}
                    state {target_state}
                    focus {relation}
                    outcome none
                """,
                utility=utility,
            )
        # Approach and avoid at the same time: a friend and a threat are both
        # perceived (percept counterpart yes) → one blended free motion.
        model.productionstring(
            name=f"{self.PHASE_DECIDE}_blend_approach_avoid",
            string=f"""
                =g>
                isa arena_goal
                phase {self.PHASE_DECIDE}
                state social
                focus =relation
                outcome =outcome
                =perception_imaginal>
                isa percept
                counterpart yes
                ==>
                =g>
                isa arena_goal
                phase {self.PHASE_NAVIGATE}
                state adapter_blend
                focus =relation
                outcome both
            """,
        )
        # Two exploration strategies compete; utility learning decides which
        # one tends to produce contact with the in-group.
        for name, target_state, utility in (
            ("explore_roam", "adapter_explore", 0.3),
            ("explore_look_around", "adapter_scan_turn", 0.2),
        ):
            model.productionstring(
                name=f"{self.PHASE_DECIDE}_{name}",
                string=f"""
                    =g>
                    isa arena_goal
                    phase {self.PHASE_DECIDE}
                    state explore
                    focus =focus
                    outcome =outcome
                    ==>
                    =g>
                    isa arena_goal
                    phase {self.PHASE_NAVIGATE}
                    state {target_state}
                    focus none
                    outcome none
                """,
                utility=utility,
            )

    # ------------------------------------------------------------------
    # MOVE: safety veto, then one manual action
    # ------------------------------------------------------------------
    def _add_movement_productions(self, model) -> None:
        # Wall awareness gates the step: hazard_imaginal says whether a wall
        # is sensed right ahead (software wall sensing, see the adapter).
        model.productionstring(
            name=f"{self.PHASE_MOVE}_safety_clear",
            string=f"""
                =g>
                isa arena_goal
                phase {self.PHASE_MOVE}
                state check_safety
                focus =focus
                outcome =outcome
                =safety_imaginal>
                isa safety_check
                risk low
                =hazard_imaginal>
                isa hazard
                ahead free
                ==>
                =g>
                isa arena_goal
                phase {self.PHASE_MOVE}
                state ready
                focus =focus
                outcome =outcome
            """,
        )
        model.productionstring(
            name=f"{self.PHASE_MOVE}_wall_ahead_turn_ok",
            string=f"""
                =g>
                isa arena_goal
                phase {self.PHASE_MOVE}
                state check_safety
                focus =focus
                outcome =outcome
                =safety_imaginal>
                isa safety_check
                risk low
                =hazard_imaginal>
                isa hazard
                ahead blocked
                =navigation_imaginal>
                isa motor_plan
                action ~forward
                ==>
                =g>
                isa arena_goal
                phase {self.PHASE_MOVE}
                state ready
                focus =focus
                outcome =outcome
            """,
        )
        model.productionstring(
            name=f"{self.PHASE_MOVE}_wall_ahead_veto",
            string=f"""
                =g>
                isa arena_goal
                phase {self.PHASE_MOVE}
                state check_safety
                focus =focus
                outcome =outcome
                =safety_imaginal>
                isa safety_check
                risk low
                =hazard_imaginal>
                isa hazard
                ahead blocked
                =navigation_imaginal>
                isa motor_plan
                action forward
                ==>
                =g>
                isa arena_goal
                phase {self.PHASE_NAVIGATE}
                state adapter_evade
                focus =focus
                outcome wall_ahead
            """,
        )
        model.productionstring(
            name=f"{self.PHASE_MOVE}_safety_veto",
            string=f"""
                =g>
                isa arena_goal
                phase {self.PHASE_MOVE}
                state check_safety
                focus =focus
                outcome =outcome
                =safety_imaginal>
                isa safety_check
                risk high
                ==>
                =g>
                isa arena_goal
                phase {self.PHASE_NAVIGATE}
                state adapter_evade
                focus =focus
                outcome collision_risk
            """,
        )
        for action, key in (
            ("forward", "W"),
            ("backward", "S"),
            ("turn_left", "A"),
            ("turn_right", "D"),
            ("steer", "F"),   # free motion: any angle and distance (3D)
        ):
            model.productionstring(
                name=f"{self.PHASE_MOVE}_execute_{action}",
                string=f"""
                    =g>
                    isa arena_goal
                    phase {self.PHASE_MOVE}
                    state ready
                    focus =focus
                    outcome =outcome
                    =navigation_imaginal>
                    isa motor_plan
                    action {action}
                    reason =reason
                    ?manual>
                    state free
                    ==>
                    +manual>
                    isa _manual
                    cmd 'press_key'
                    key '{key}'
                    =g>
                    isa arena_goal
                    phase {self.PHASE_OUTCOME}
                    state inspect
                    focus =focus
                    outcome =reason
                """,
            )
        model.productionstring(
            name=f"{self.PHASE_OUTCOME}_inspect_motion",
            string=f"""
                =g>
                isa arena_goal
                phase {self.PHASE_OUTCOME}
                state inspect
                focus =focus
                outcome =outcome
                ?manual>
                state free
                ==>
                =g>
                isa arena_goal
                phase {self.PHASE_OUTCOME}
                state adapter_check
                focus =focus
                outcome =outcome
            """,
        )

    # ------------------------------------------------------------------
    # EVALUATE: rewards drive utility learning, then sense again
    # ------------------------------------------------------------------
    def _add_evaluation_productions(self, model) -> None:
        for outcome, name, reward in (
            ("collision", "punish_collision", self.COLLISION_REWARD),
            ("cohesion", "reward_cohesion", self.COHESION_REWARD),
            ("escaped", "reward_escape", self.ESCAPE_REWARD),
            ("contact", "reward_contact", self.CONTACT_REWARD),
            ("progress", "record_progress", None),
        ):
            model.productionstring(
                name=f"{self.PHASE_EVALUATE}_{name}",
                string=f"""
                    =g>
                    isa arena_goal
                    phase {self.PHASE_EVALUATE}
                    state feedback
                    focus =focus
                    outcome {outcome}
                    ==>
                    =g>
                    isa arena_goal
                    phase {self.PHASE_HAZARD if outcome == "collision" else self.PHASE_SENSE}
                    state {"appraise" if outcome == "collision" else "scan"}
                    focus none
                    outcome {outcome}
                """,
                reward=reward,
            )

    # ------------------------------------------------------------------
    # HAZARD: situational awareness of contacts (bumper or software sensor)
    # ------------------------------------------------------------------
    def _add_hazard_productions(self, model) -> None:
        """React to a contact that the adapter wrote into ``hazard_imaginal``.

        On the TurtleBot the contact comes from the hardware bumper; in the
        simulation (and as a safeguard in real life) a software contact
        sensor reports it. ``obstacle`` is wall/agent/unknown, ``side`` is
        front (driving forward) or rear (reversing). Every contact is also
        stored as a ``wall_contact`` chunk in declarative memory.
        """
        recoveries = (
            # name, obstacle, side, action
            ("wall_front_back_off", "wall", "front", "backward"),
            ("wall_rear_drive_on", "wall", "rear", "forward"),
            ("agent_front_turn_left", "agent", "front", "turn_left"),
            ("agent_front_turn_right", "agent", "front", "turn_right"),
            ("agent_rear_drive_on", "agent", "rear", "forward"),
            ("unknown_front_back_off", "unknown", "front", "backward"),
            ("unknown_rear_drive_on", "unknown", "rear", "forward"),
        )
        for name, obstacle, side, action in recoveries:
            model.productionstring(
                name=f"{self.PHASE_HAZARD}_{name}",
                string=f"""
                    =g>
                    isa arena_goal
                    phase {self.PHASE_HAZARD}
                    state appraise
                    focus =focus
                    outcome =outcome
                    =hazard_imaginal>
                    isa hazard
                    status contact
                    obstacle {obstacle}
                    side {side}
                    ==>
                    =g>
                    isa arena_goal
                    phase {self.PHASE_NAVIGATE}
                    state adapter_safety
                    focus {action}
                    outcome hazard
                """,
            )
        # Contact already resolved (e.g. the robot drove back itself).
        model.productionstring(
            name=f"{self.PHASE_HAZARD}_no_contact",
            string=f"""
                =g>
                isa arena_goal
                phase {self.PHASE_HAZARD}
                state appraise
                focus =focus
                outcome =outcome
                =hazard_imaginal>
                isa hazard
                status ~contact
                ==>
                =g>
                isa arena_goal
                phase {self.PHASE_SENSE}
                state scan
                focus none
                outcome none
            """,
        )

    # ------------------------------------------------------------------
    @staticmethod
    def _transition(
        model,
        name: str,
        source_phase: str,
        source_state: str,
        target_phase: str,
        target_state: str,
    ) -> None:
        model.productionstring(
            name=name,
            string=f"""
                =g>
                isa arena_goal
                phase {source_phase}
                state {source_state}
                focus =focus
                outcome =outcome
                ==>
                =g>
                isa arena_goal
                phase {target_phase}
                state {target_state}
                focus =focus
                outcome none
            """,
        )
