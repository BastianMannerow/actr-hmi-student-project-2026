"""Production system for the free-roaming 3D Squirtle (group-aware TurtleBot).

The agent roams the object-free 3D arena. Every agent belongs to one of four
colour groups. Squirtle prefers to stay close to its in-group (same colour),
moves away from its out-group (the single hostile colour) and ignores the two
neutral colours. When it loses sight of other agents it keeps a dynamic
situational model of where they probably are and acts on that estimate.

Orientation uses the pyactr **vision module**. The arena publishes every
agent in the camera image as a visual object: ``value`` is its colour,
``screen_x`` its bearing (320 = straight ahead, smaller = left) and
``screen_y`` its distance in cm. The productions below search for colours
(``+visual_location> value =enemy screen_y <220``), shift attention to read
the colour (``+visual> cmd move_attention``), classify it with a retrieval
of ``group_membership`` chunks and locate it with relative visual searches
(``screen_x <192`` = left, ``screen_y <80`` = within comfort distance). The
motor decision is a plain production as well.

Cognition is strictly sequential: one goal state at a time, no parallel
threads. The goal buffer carries the control flow (``phase``/``state``);
purpose-specific imaginal buffers hold the intermediate representations:

* ``self_model_imaginal``   – own colour, hostile colour, Pokémon identity
* ``perception_imaginal``   – colour, side and proximity of the attended agent
* ``social_imaginal``       – in-/out-group appraisal of the attended agent
* ``awareness_imaginal``    – estimate of an agent that is out of sight
* ``navigation_imaginal``   – the motor plan (action, reason, heading band)
* ``safety_imaginal``       – collision assessment of the planned action
* ``hazard_imaginal``       – wall/contact awareness (bumper or software sensor)

The adapter (``3DSquirtleAdapter.py``) only does what ACT-R cannot do
symbolically: the group table at start-up, the arithmetic of the track
memory for agents out of sight (dead reckoning, confidence decay), random
roaming headings and the clearance check before a step.
"""

from __future__ import annotations

import pyactr as actr

from simulation.integrations import pyactr_extension


class Squirtle3D:
    """ACT-R controller for group-aware free navigation in the 3D arena."""

    uses_visual_module = True
    analysis_control_slots = ("phase", "state")

    PHASE_IDENTITY = "IDENTITY"
    PHASE_SENSE = "SENSE"
    PHASE_APPRAISE = "APPRAISE"
    PHASE_LOCATE = "LOCATE"
    PHASE_AWARE = "AWARE"
    PHASE_DECIDE = "DECIDE"
    PHASE_NAVIGATE = "NAVIGATE"
    PHASE_MOVE = "MOVE"
    PHASE_OUTCOME = "OUTCOME"
    PHASE_EVALUATE = "EVALUATE"
    PHASE_HAZARD = "HAZARD"

    # Visual geometry of the camera frame (see Environment3D.visual_frame):
    # screen_x = 320 - 6.4 px per degree of bearing, screen_y = distance in cm.
    LEFT_PX = 192        # more than 20° to the left
    RIGHT_PX = 448       # more than 20° to the right
    CLOSE_PX = 45        # closer than 0.45 m
    COMFORT_PX = 80      # closer than 0.80 m
    FLEE_PX = 220        # hostile agent closer than 2.2 m is a threat

    # The urge to approach friends is a bit stronger than to avoid enemies.
    APPROACH_UTILITY = 1.2
    AVOID_UTILITY = 1.0

    UTILITY_NOISE = 0.15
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
            environment=environ,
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
                "fixed_utility_rules": ("SENSE_prioritise_friends", "SENSE_prioritise_threats"),
                "baselevel_learning": False,
                "automatic_visual_search": False,
                # Keep an encoded object until the next deliberate shift;
                # robots move, so the focus is often empty a moment later.
                "automatic_visual_buffering": False,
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
        self._add_locate_productions(model)
        self._add_awareness_productions(model)
        self._add_counterpart_productions(model)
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
            "status focus_colour focus_side proximity visible_count",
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
        """Visual search with the pyactr vision module (no adapter).

        The arena publishes every camera detection as a visual object whose
        ``value`` is its colour; ``screen_x`` encodes the bearing (320 =
        straight ahead, smaller = left) and ``screen_y`` the distance in cm.
        Two competing search orders: approach first (own colour → Pikachu →
        threat, slightly higher utility) or avoid first (threat → own colour
        → Pikachu); then anybody.
        """
        # The adapter only refreshes the track memory, then returns here.
        self._transition(
            model,
            f"{self.PHASE_SENSE}_scan_surroundings",
            self.PHASE_SENSE,
            "scan",
            self.PHASE_SENSE,
            "adapter_perceive",
        )
        # Approach vs. avoid: two competing ways to start the search. The urge
        # to approach friends is a bit stronger (APPROACH_UTILITY >
        # AVOID_UTILITY); utility noise keeps both strategies alive and
        # utility learning adapts them to their outcomes.
        for name, target, utility in (
            ("prioritise_friends", "search_ingroup_first", self.APPROACH_UTILITY),
            ("prioritise_threats", "search_threat", self.AVOID_UTILITY),
        ):
            model.productionstring(
                name=f"{self.PHASE_SENSE}_{name}",
                string=f"""
                    =g>
                    isa arena_goal
                    phase {self.PHASE_SENSE}
                    state prioritise
                    focus =focus
                    outcome =outcome
                    ==>
                    =g>
                    isa arena_goal
                    phase {self.PHASE_SENSE}
                    state {target}
                    focus none
                    outcome none
                """,
                utility=utility,
            )
        threat_single = ("enemy_colour =wanted\n                    enemy_scope single",
                         f"value =wanted\n                screen_y <{self.FLEE_PX}")
        # Pikachu hates every colour but its own:
        threat_all = ("colour =own\n                    enemy_scope all",
                      f"value ~=own\n                screen_y <{self.FLEE_PX}")
        own = ("colour =wanted", "value =wanted\n                screen_y lowest")
        # Everybody also likes Pikachu (yellow).
        friend = ("friend_colour =wanted", "value =wanted\n                screen_y lowest")
        searches = (
            # (production, from state, (self-model binding, request), await state)
            # Avoid first: threat → own colour → Pikachu.
            ("search_threat", "search_threat", threat_single, "await_threat"),
            ("search_any_threat", "search_threat", threat_all, "await_threat"),
            ("search_ingroup", "search_ingroup", own, "await_ingroup"),
            ("search_friend", "search_friend", friend, "await_friend"),
            # Approach first: own colour → Pikachu → threat.
            ("search_ingroup_first", "search_ingroup_first", own, "await_ingroup_first"),
            ("search_friend_first", "search_friend_first", friend, "await_friend_first"),
            ("search_threat_last", "search_threat_last", threat_single, "await_threat_last"),
            ("search_any_threat_last", "search_threat_last", threat_all, "await_threat_last"),
        )
        searches = tuple(
            (name, state, binding, request, await_state)
            for name, state, (binding, request), await_state in searches
        )
        for name, state, binding, request, await_state in searches:
            model.productionstring(
                name=f"{self.PHASE_SENSE}_{name}",
                string=f"""
                    =g>
                    isa arena_goal
                    phase {self.PHASE_SENSE}
                    state {state}
                    focus =focus
                    outcome =outcome
                    =self_model_imaginal>
                    isa self_model
                    {binding}
                    ==>
                    =g>
                    isa arena_goal
                    phase {self.PHASE_SENSE}
                    state {await_state}
                    focus none
                    outcome none
                    +visual_location>
                    isa _visuallocation
                    {request}
                """,
            )
        model.productionstring(
            name=f"{self.PHASE_SENSE}_search_anybody",
            string=f"""
                =g>
                isa arena_goal
                phase {self.PHASE_SENSE}
                state search_any
                focus =focus
                outcome =outcome
                ==>
                =g>
                isa arena_goal
                phase {self.PHASE_SENSE}
                state await_any
                focus none
                outcome none
                +visual_location>
                isa _visuallocation
                screen_y lowest
            """,
        )
        # Found something: shift attention to it to read its colour.
        for await_state, name in (
            ("await_threat", "threat_seen"),
            ("await_ingroup", "ingroup_seen"),
            ("await_friend", "friend_seen"),
            ("await_ingroup_first", "ingroup_seen_first"),
            ("await_friend_first", "friend_seen_first"),
            ("await_threat_last", "threat_seen_last"),
            ("await_any", "agent_seen"),
        ):
            model.productionstring(
                name=f"{self.PHASE_SENSE}_{name}",
                string=f"""
                    =g>
                    isa arena_goal
                    phase {self.PHASE_SENSE}
                    state {await_state}
                    focus =focus
                    outcome =outcome
                    =visual_location>
                    isa _visuallocation
                    ?visual_location>
                    state free
                    ?visual>
                    state free
                    ==>
                    =g>
                    isa arena_goal
                    phase {self.PHASE_APPRAISE}
                    state attend
                    focus none
                    outcome {name}
                    +visual>
                    isa _visual
                    cmd move_attention
                    screen_pos =visual_location
                """,
            )
        # Nothing found: fall through to the next search.
        for await_state, name, target_phase, target_state in (
            ("await_threat", "no_threat", self.PHASE_SENSE, "search_ingroup"),
            ("await_ingroup", "own_colour_not_visible", self.PHASE_SENSE, "search_friend"),
            ("await_friend", "ingroup_not_visible", self.PHASE_AWARE, "adapter_recall"),
            ("await_ingroup_first", "own_colour_not_visible_first", self.PHASE_SENSE, "search_friend_first"),
            ("await_friend_first", "friends_not_visible", self.PHASE_SENSE, "search_threat_last"),
            ("await_threat_last", "no_threat_last", self.PHASE_AWARE, "adapter_recall"),
            ("await_any", "nobody_visible", self.PHASE_DECIDE, "explore"),
        ):
            model.productionstring(
                name=f"{self.PHASE_SENSE}_{name}",
                string=f"""
                    =g>
                    isa arena_goal
                    phase {self.PHASE_SENSE}
                    state {await_state}
                    focus =focus
                    outcome =outcome
                    ?visual_location>
                    state error
                    ==>
                    =g>
                    isa arena_goal
                    phase {target_phase}
                    state {target_state}
                    focus none
                    outcome {name}
                """,
            )

    # ------------------------------------------------------------------
    # APPRAISE: classify the attended agent via declarative memory
    # ------------------------------------------------------------------
    def _add_appraisal_productions(self, model) -> None:
        """Read the attended colour and classify it via declarative memory."""
        model.productionstring(
            name=f"{self.PHASE_APPRAISE}_identify_colour",
            string=f"""
                =g>
                isa arena_goal
                phase {self.PHASE_APPRAISE}
                state attend
                focus =focus
                outcome =outcome
                =visual>
                isa _visual
                value =colour
                value ~None
                ?visual>
                state free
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
        # The object moved out of the attended spot before it was encoded
        # (continuous world): look again.
        model.productionstring(
            name=f"{self.PHASE_APPRAISE}_object_lost",
            string=f"""
                =g>
                isa arena_goal
                phase {self.PHASE_APPRAISE}
                state attend
                focus =focus
                outcome =outcome
                =visual>
                isa _visual
                value None
                ?visual>
                state free
                ==>
                =g>
                isa arena_goal
                phase {self.PHASE_SENSE}
                state search_threat
                focus none
                outcome object_lost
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
                    phase {self.PHASE_LOCATE}
                    state side
                    focus =colour
                    outcome {relation}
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
    # LOCATE: where is the attended colour? (relative visual searches)
    # ------------------------------------------------------------------
    def _add_locate_productions(self, model) -> None:
        """Side and distance from ``screen_x`` / ``screen_y`` constraints.

        ACT-R itself has no arithmetic, so the location is read with
        relative visual-location requests (``screen_x <192`` = left of the
        heading corridor, ``screen_y <45`` = closer than 45 cm, ...). The
        result is kept in the goal (``focus`` = side, ``outcome`` =
        proximity) together with the relation in ``social_imaginal``.
        """
        for state, request, await_state in (
            ("side", f"screen_x <{self.LEFT_PX}", "await_left"),
        ):
            model.productionstring(
                name=f"{self.PHASE_LOCATE}_check_left",
                string=f"""
                    =g>
                    isa arena_goal
                    phase {self.PHASE_LOCATE}
                    state {state}
                    focus =colour
                    outcome =relation
                    ==>
                    =g>
                    isa arena_goal
                    phase {self.PHASE_LOCATE}
                    state {await_state}
                    focus =colour
                    outcome =relation
                    +visual_location>
                    isa _visuallocation
                    value =colour
                    {request}
                    screen_y lowest
                """,
            )
        model.productionstring(
            name=f"{self.PHASE_LOCATE}_not_left",
            string=f"""
                =g>
                isa arena_goal
                phase {self.PHASE_LOCATE}
                state await_left
                focus =colour
                outcome =relation
                ?visual_location>
                state error
                ==>
                =g>
                isa arena_goal
                phase {self.PHASE_LOCATE}
                state await_right
                focus =colour
                outcome =relation
                +visual_location>
                isa _visuallocation
                value =colour
                screen_x >{self.RIGHT_PX}
                screen_y lowest
            """,
        )
        for await_state, name, side, condition in (
            ("await_left", "on_left", "left", "=visual_location>\n                    isa _visuallocation\n                    ?visual_location>\n                    state free"),
            ("await_right", "on_right", "right", "=visual_location>\n                    isa _visuallocation\n                    ?visual_location>\n                    state free"),
            ("await_right", "ahead", "ahead", "?visual_location>\n                    state error"),
        ):
            model.productionstring(
                name=f"{self.PHASE_LOCATE}_{name}",
                string=f"""
                    =g>
                    isa arena_goal
                    phase {self.PHASE_LOCATE}
                    state {await_state}
                    focus =colour
                    outcome =relation
                    {condition}
                    ==>
                    =g>
                    isa arena_goal
                    phase {self.PHASE_LOCATE}
                    state distance_{side}
                    focus =colour
                    outcome =relation
                    +visual_location>
                    isa _visuallocation
                    value =colour
                    screen_y <{self.CLOSE_PX}
                """,
            )
        for side in ("left", "right", "ahead"):
            model.productionstring(
                name=f"{self.PHASE_LOCATE}_{side}_close",
                string=f"""
                    =g>
                    isa arena_goal
                    phase {self.PHASE_LOCATE}
                    state distance_{side}
                    focus =colour
                    outcome =relation
                    =visual_location>
                    isa _visuallocation
                    ?visual_location>
                    state free
                    ==>
                    +perception_imaginal>
                    isa percept
                    status seen
                    focus_colour =colour
                    focus_side {side}
                    proximity close
                    visible_count some
                    =g>
                    isa arena_goal
                    phase {self.PHASE_DECIDE}
                    state check_counterpart
                    focus {side}
                    outcome close
                """,
            )
            model.productionstring(
                name=f"{self.PHASE_LOCATE}_{side}_not_close",
                string=f"""
                    =g>
                    isa arena_goal
                    phase {self.PHASE_LOCATE}
                    state distance_{side}
                    focus =colour
                    outcome =relation
                    ?visual_location>
                    state error
                    ==>
                    =g>
                    isa arena_goal
                    phase {self.PHASE_LOCATE}
                    state comfort_{side}
                    focus =colour
                    outcome =relation
                    +visual_location>
                    isa _visuallocation
                    value =colour
                    screen_y <{self.COMFORT_PX}
                """,
            )
            for name, proximity, condition in (
                ("comfortable", "comfort", "=visual_location>\n                        isa _visuallocation\n                        ?visual_location>\n                        state free"),
                ("far", "far", "?visual_location>\n                        state error"),
            ):
                model.productionstring(
                    name=f"{self.PHASE_LOCATE}_{side}_{name}",
                    string=f"""
                        =g>
                        isa arena_goal
                        phase {self.PHASE_LOCATE}
                        state comfort_{side}
                        focus =colour
                        outcome =relation
                        {condition}
                        ==>
                        +perception_imaginal>
                        isa percept
                        status seen
                        focus_colour =colour
                        focus_side {side}
                        proximity {proximity}
                        visible_count some
                        =g>
                        isa arena_goal
                        phase {self.PHASE_DECIDE}
                        state check_counterpart
                        focus {side}
                        outcome {proximity}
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
    def _add_counterpart_productions(self, model) -> None:
        """Approach and avoid at the same time.

        After locating the attended agent, the model asks the vision module
        whether the opposite urge is also present: a threat near the friend
        it attends, or a friend while it attends a threat. If so, it blends
        both into one free motion (``DECIDE_blend_approach_avoid``);
        otherwise the single-relation policies below decide.
        """
        checks = (
            # name, relation, self-model binding, request
            ("look_for_threat_too", "ingroup",
             "enemy_colour =other\n                    enemy_scope single",
             f"value =other\n                    screen_y <{self.FLEE_PX}"),
            ("look_for_any_threat_too", "ingroup",
             "colour =own\n                    enemy_scope all",
             f"value ~=own\n                    screen_y <{self.FLEE_PX}"),
            ("look_for_friend_too", "outgroup",
             "colour =other",
             "value =other\n                    screen_y lowest"),
        )
        for name, relation, binding, request in checks:
            model.productionstring(
                name=f"{self.PHASE_DECIDE}_{name}",
                string=f"""
                    =g>
                    isa arena_goal
                    phase {self.PHASE_DECIDE}
                    state check_counterpart
                    focus =side
                    outcome =proximity
                    =social_imaginal>
                    isa social_appraisal
                    relation {relation}
                    =self_model_imaginal>
                    isa self_model
                    {binding}
                    ==>
                    =g>
                    isa arena_goal
                    phase {self.PHASE_DECIDE}
                    state await_counterpart
                    focus =side
                    outcome =proximity
                    +visual_location>
                    isa _visuallocation
                    {request}
                """,
            )
        model.productionstring(
            name=f"{self.PHASE_DECIDE}_no_counterpart_for_neutral",
            string=f"""
                =g>
                isa arena_goal
                phase {self.PHASE_DECIDE}
                state check_counterpart
                focus =side
                outcome =proximity
                =social_imaginal>
                isa social_appraisal
                relation neutral
                ==>
                =g>
                isa arena_goal
                phase {self.PHASE_DECIDE}
                state social
                focus =side
                outcome =proximity
            """,
        )
        model.productionstring(
            name=f"{self.PHASE_DECIDE}_blend_approach_avoid",
            string=f"""
                =g>
                isa arena_goal
                phase {self.PHASE_DECIDE}
                state await_counterpart
                focus =side
                outcome =proximity
                =visual_location>
                isa _visuallocation
                ?visual_location>
                state free
                ==>
                =g>
                isa arena_goal
                phase {self.PHASE_NAVIGATE}
                state adapter_blend
                focus =side
                outcome both
            """,
        )
        model.productionstring(
            name=f"{self.PHASE_DECIDE}_counterpart_absent",
            string=f"""
                =g>
                isa arena_goal
                phase {self.PHASE_DECIDE}
                state await_counterpart
                focus =side
                outcome =proximity
                ?visual_location>
                state error
                ==>
                =g>
                isa arena_goal
                phase {self.PHASE_DECIDE}
                state social
                focus =side
                outcome =proximity
            """,
        )

    def _add_decision_productions(self, model) -> None:
        """Social policy as plain ACT-R productions.

        relation (social_imaginal) × side (goal focus) × proximity (goal
        outcome) → one motor action. The adapter only checks whether the
        chosen step is safe (clearance arithmetic) before it is executed.
        """
        policies = (
            # name, relation, side test, proximity test, action, reason, utility
            ("ingroup_back_off", "ingroup", "=side", "close", "backward", "cohesion", 0.6),
            ("ingroup_turn_left", "ingroup", "left", "~close", "turn_left", "cohesion", 0.5),
            ("ingroup_turn_right", "ingroup", "right", "~close", "turn_right", "cohesion", 0.5),
            ("ingroup_approach", "ingroup", "ahead", "far", "forward", "cohesion", 0.5),
            ("outgroup_turn_away_right", "outgroup", "left", "=proximity", "turn_right", "escaped", 1.0),
            ("outgroup_turn_away_left", "outgroup", "right", "=proximity", "turn_left", "escaped", 1.0),
            ("outgroup_back_off", "outgroup", "ahead", "close", "backward", "escaped", 1.2),
            ("outgroup_dodge_left", "outgroup", "ahead", "~close", "turn_left", "escaped", 1.0),
            ("outgroup_dodge_right", "outgroup", "ahead", "~close", "turn_right", "escaped", 1.0),
        )
        for name, relation, side, proximity, action, reason, utility in policies:
            model.productionstring(
                name=f"{self.PHASE_DECIDE}_{name}",
                string=f"""
                    =g>
                    isa arena_goal
                    phase {self.PHASE_DECIDE}
                    state social
                    focus {side}
                    outcome {proximity}
                    =social_imaginal>
                    isa social_appraisal
                    relation {relation}
                    ==>
                    =g>
                    isa arena_goal
                    phase {self.PHASE_NAVIGATE}
                    state adapter_safety
                    focus {action}
                    outcome {reason}
                """,
                utility=utility,
            )
        # In-group within a comfortable distance (any side): roam on together.
        model.productionstring(
            name=f"{self.PHASE_DECIDE}_ingroup_roam_together",
            string=f"""
                =g>
                isa arena_goal
                phase {self.PHASE_DECIDE}
                state social
                focus =side
                outcome comfort
                =social_imaginal>
                isa social_appraisal
                relation ingroup
                ==>
                =g>
                isa arena_goal
                phase {self.PHASE_NAVIGATE}
                state adapter_roam
                focus ingroup
                outcome none
            """,
            utility=0.5,
        )
        model.productionstring(
            name=f"{self.PHASE_DECIDE}_ignore_neutral",
            string=f"""
                =g>
                isa arena_goal
                phase {self.PHASE_DECIDE}
                state social
                focus =side
                outcome =proximity
                =social_imaginal>
                isa social_appraisal
                relation neutral
                ==>
                =g>
                isa arena_goal
                phase {self.PHASE_NAVIGATE}
                state adapter_explore
                focus neutral
                outcome none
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
