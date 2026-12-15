"""Regression tests for the 2027 update: 3D arena, colour groups, 3DSquirtle."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import collections
import importlib
import math
import random
import unittest
from types import SimpleNamespace

import numpy as np

from simulation.config.models import AgentTypeConfig, SimulationConfig
from simulation.integrations.camera_color_detection import CameraModel, detect_colour_markers
from simulation.runtime.simulation import Simulation
from simulation.runtime.tracer import Tracer
from simulation.world.space3d import (
    COLOUR_POKEMON,
    ArenaSettings,
    Environment3D,
    Pose3D,
    colour_for_index,
    enemy_colour,
)


def _agents(count):
    return [SimpleNamespace(name=f"A{i}") for i in range(1, count + 1)]


class ArenaTest(unittest.TestCase):
    def setUp(self):
        self.agents = _agents(4)
        self.env = Environment3D(self.agents, rng=random.Random(3))

    def test_colours_round_robin_and_group_rules(self):
        from simulation.world.space3d import relation

        colours = [colour_for_index(i) for i in range(8)]
        self.assertEqual(colours, ["green", "blue", "red", "yellow"] * 2)
        # Directed hostility: green → red → blue → green.
        self.assertEqual(enemy_colour("green"), "red")
        self.assertEqual(enemy_colour("red"), "blue")
        self.assertEqual(enemy_colour("blue"), "green")
        self.assertEqual(enemy_colour("yellow"), "others")
        self.assertEqual(relation("green", "red"), "outgroup")
        self.assertEqual(relation("red", "green"), "neutral")
        # Everybody likes its own colour and Pikachu.
        for colour in ("green", "blue", "red"):
            self.assertEqual(relation(colour, colour), "ingroup")
            self.assertEqual(relation(colour, "yellow"), "ingroup")
        # Pikachu likes only itself and hates all others.
        self.assertEqual(relation("yellow", "yellow"), "ingroup")
        for colour in ("green", "blue", "red"):
            self.assertEqual(relation("yellow", colour), "outgroup")
        self.assertEqual(set(COLOUR_POKEMON.values()), {"Schiggy", "Glumanda", "Bisasam", "Pikachu"})

    def test_arena_contains_only_agents(self):
        self.assertEqual(self.env.level_matrix, [])
        self.assertFalse(self.env.supports_level_editor)
        for agent in self.agents:
            pose = self.env.pose_of(agent)
            self.assertTrue(0 < pose.x < self.env.settings.width)
            self.assertTrue(0 < pose.y < self.env.settings.depth)

    def test_drive_into_wall_is_a_bump_without_movement(self):
        agent = self.agents[0]
        self.env.poses[id(agent)] = Pose3D(0.25, 3.0, math.pi)  # facing the west wall
        moved = self.env.apply_primitive(agent, 0.0, 0.3)
        self.assertFalse(moved)
        self.assertAlmostEqual(self.env.pose_of(agent).x, 0.25)

    def test_contact_sensor_reports_wall_and_side(self):
        agent = self.agents[0]
        received = []
        agent.middleman = SimpleNamespace(detect_bump=lambda _a, **kw: received.append(kw))
        self.env.poses[id(agent)] = Pose3D(0.25, 3.0, math.pi)  # facing the west wall
        self.assertFalse(self.env.apply_primitive(agent, 0.0, 0.3))
        self.assertEqual(received[-1]["obstacle"], "wall")
        self.assertEqual(received[-1]["wall"], "west")
        self.assertEqual(received[-1]["side"], "front")
        self.assertEqual(received[-1]["source"], "software")
        # Reversing into the wall is a rear contact.
        self.env.poses[id(agent)] = Pose3D(0.25, 3.0, 0.0)
        self.env.apply_primitive(agent, 0.0, -0.3)
        self.assertEqual(received[-1]["side"], "rear")
        near = self.env.nearest_wall(agent, 0.35)
        self.assertEqual((near["wall"], near["side"]), ("west", "rear"))
        self.env.poses[id(agent)] = Pose3D(3.0, 3.0, 0.0)
        self.assertIsNone(self.env.nearest_wall(agent, 0.35))

    def test_free_motion_any_angle_and_distance(self):
        agent = self.agents[0]
        self.env.poses[id(agent)] = Pose3D(3.0, 3.0, 0.0)
        agent.planned_primitive = (math.radians(23.0), 0.17)
        self.assertTrue(self.env.move_agent_free(agent))
        pose = self.env.pose_of(agent)
        self.assertAlmostEqual(pose.heading, math.radians(23.0))
        self.assertAlmostEqual(pose.x, 3.0 + 0.17 * math.cos(math.radians(23.0)))
        self.assertIsNone(agent.planned_primitive)
        self.assertFalse(self.env.move_agent_free(agent))  # nothing planned

    def test_contact_sensor_reports_agent(self):
        a, b = self.agents[0], self.agents[1]
        received = []
        a.middleman = SimpleNamespace(detect_bump=lambda _a, **kw: received.append(kw))
        self.env.poses[id(a)] = Pose3D(2.0, 3.0, 0.0)
        self.env.poses[id(b)] = Pose3D(2.45, 3.0, 0.0)
        self.assertFalse(self.env.apply_primitive(a, 0.0, 0.3))
        self.assertEqual(received[-1]["obstacle"], "agent")

    def test_robot_bumper_becomes_contact(self):
        from simulation.world.space3d import RosEnvironment3D

        received = []
        agents = _agents(2)
        agents[0].middleman = SimpleNamespace(detect_bump=lambda _a, **kw: received.append(kw))
        simulation = SimpleNamespace(agent_list=agents)
        env = RosEnvironment3D(agents, simulation=simulation, ros_config=SimpleNamespace(dry_run=True))
        try:
            env.poses[id(agents[0])] = Pose3D(5.6, 3.0, 0.0)  # east wall right ahead
            env._pending["A1"] = (agents[0], 0.0, 0.3)
            env._finished("A1", False, True)
            self.assertEqual(received[-1]["source"], "bumper")
            self.assertEqual(received[-1]["obstacle"], "wall")
            self.assertEqual(received[-1]["wall"], "east")
        finally:
            env.close()

    def test_detection_respects_field_of_view(self):
        env = Environment3D(_agents(2), settings=ArenaSettings(distance_noise=0.0, bearing_noise=0.0))
        a, b = env.agents()
        env.poses[id(a)] = Pose3D(1.0, 3.0, 0.0)
        env.poses[id(b)] = Pose3D(2.5, 3.0, 0.0)
        seen = env.simulated_detections(a)
        self.assertEqual(len(seen), 1)
        self.assertAlmostEqual(seen[0].distance, 1.5, places=2)
        env.poses[id(a)] = Pose3D(1.0, 3.0, math.pi)  # looking away
        self.assertEqual(env.simulated_detections(a), [])


class VisualModuleTest(unittest.TestCase):
    def test_detections_become_pyactr_visual_objects(self):
        from simulation.world.space3d import ColourDetection

        frame = Environment3D.visual_frame(
            [
                ColourDetection("blue", math.radians(30.0), 0.6),
                ColourDetection("red", math.radians(-10.0), 2.0),
            ]
        )
        objects = {item["text"]: item["position"] for item in frame.values()}
        self.assertEqual(objects["blue"], (128, 60))   # left of centre, 60 cm
        self.assertEqual(objects["red"], (384, 200))   # slightly right, 2 m

    def test_relative_visual_search_by_colour(self):
        import pyactr as actr
        from simulation.integrations import pyactr_extension

        pyactr_extension.fix_pyactr()
        environment = actr.Environment(focus_position=(320, 0))
        model = actr.ACTRModel(environment=environment, automatic_visual_search=False)
        actr.chunktype("probe", "state wanted")
        model.goal.add(actr.chunkstring(string="isa probe state find wanted blue"))
        model.productionstring(name="find_left_blue", string="""
            =g>
            isa probe
            state find
            wanted =c
            ==>
            =g>
            isa probe
            state done
            +visual_location>
            isa _visuallocation
            value =c
            screen_x <192
            screen_y lowest
        """)
        stimuli = [{
            "a": {"text": "blue", "position": (400, 50)},    # blue but right
            "b": {"text": "blue", "position": (100, 300)},   # blue, left, far
            "c": {"text": "blue", "position": (150, 120)},   # blue, left, nearer
            "d": {"text": "red", "position": (50, 20)},
        }]
        simulation = model.simulation(
            environment_process=environment.environment_process,
            stimuli=stimuli, triggers=[set()], times=5, gui=False, trace=False,
        )
        simulation.run(0.2)
        found = next(iter(simulation._Simulation__buffers["visual_location"]))
        self.assertEqual((int(found.screen_x.values), int(found.screen_y.values)), (150, 120))


class SettingsPersistenceTest(unittest.TestCase):
    def test_last_settings_survive_restart_including_disabled_agents(self):
        import tempfile
        from PyQt6.QtCore import QCoreApplication, QSettings
        from simulation.config.settings_store import SimulationSettingsStore

        QCoreApplication.setOrganizationName("actr-test")
        QCoreApplication.setApplicationName("persistence-test")
        QSettings.setDefaultFormat(QSettings.Format.IniFormat)
        QSettings.setPath(QSettings.Format.IniFormat, QSettings.Scope.UserScope, tempfile.mkdtemp())
        config = SimulationConfig(
            virtual_level="space3d",
            human_agent_enabled=False,
            speed_factor=50.0,
            execution_mode="automatic",
            agent_type_config={
                "3DSquirtle": AgentTypeConfig(count=0),
                "3DSquirtleNoVisModule": AgentTypeConfig(count=8, print_agent_actions=False),
            },
        )
        SimulationSettingsStore().save(config)
        restored = SimulationSettingsStore().load()
        self.assertEqual(restored.virtual_level, "space3d")
        self.assertEqual(restored.speed_factor, 50.0)
        self.assertEqual(restored.execution_mode, "automatic")
        self.assertEqual(restored.agent_type_config["3DSquirtle"].count, 0)
        self.assertEqual(restored.agent_type_config["3DSquirtleNoVisModule"].count, 8)


class CameraDetectionTest(unittest.TestCase):
    def test_marker_bearing_and_distance(self):
        image = np.zeros((240, 320, 3), dtype=np.uint8)
        image[100:150, 220:240] = (230, 30, 30)   # red marker right of centre
        camera = CameraModel(horizontal_fov_deg=69.0, marker_height_m=0.10)
        detections = detect_colour_markers(image, camera)
        self.assertEqual([d.colour for d in detections], ["red"])
        red = detections[0]
        self.assertLess(red.bearing, 0)  # right of centre = negative (left positive)
        focal = 160 / math.tan(math.radians(34.5))
        self.assertAlmostEqual(red.distance, 0.10 * focal / 50, delta=0.08)


class NegatedVisualSearchTest(unittest.TestCase):
    def test_pikachu_searches_every_other_colour(self):
        import pyactr as actr
        from simulation.integrations import pyactr_extension

        pyactr_extension.fix_pyactr()
        environment = actr.Environment(focus_position=(320, 0))
        model = actr.ACTRModel(environment=environment, automatic_visual_search=False)
        actr.chunktype("probe_self", "state own")
        model.goal.add(actr.chunkstring(string="isa probe_self state find own yellow"))
        model.productionstring(name="find_threat", string="""
            =g>
            isa probe_self
            state find
            own =own
            ==>
            =g>
            isa probe_self
            state done
            +visual_location>
            isa _visuallocation
            value ~=own
            screen_y <220
        """)
        stimuli = [{
            "a": {"text": "yellow", "position": (300, 30)},  # own colour, nearest
            "b": {"text": "red", "position": (100, 90)},     # hostile, near
            "c": {"text": "blue", "position": (500, 400)},   # hostile, too far
        }]
        simulation = model.simulation(
            environment_process=environment.environment_process,
            stimuli=stimuli, triggers=[set()], times=5, gui=False, trace=False,
        )
        simulation.run(0.2)
        found = next(iter(simulation._Simulation__buffers["visual_location"]))
        self.assertEqual((int(found.screen_x.values), int(found.screen_y.values)), (100, 90))


class Squirtle3DTest(unittest.TestCase):
    def test_adapter_relation_logic(self):
        module = importlib.import_module("agents.3DSquirtleAdapter")
        adapter_cls = next(
            value for value in vars(module).values()
            if isinstance(value, type) and value.__module__ == module.__name__
        )
        adapter = adapter_cls()
        adapter.own_colour = "green"
        self.assertEqual(adapter._relation("green"), "ingroup")
        self.assertEqual(adapter._relation("yellow"), "ingroup")
        self.assertEqual(adapter._relation("red"), "outgroup")
        self.assertEqual(adapter._relation("blue"), "neutral")
        adapter.own_colour = "yellow"
        self.assertEqual(adapter._relation("blue"), "outgroup")

    def test_run_groups_form_and_stay_coherent(self):
        simulation = Simulation(Tracer())
        simulation.start_simulation(
            SimulationConfig(
                virtual_level="space3d",
                human_agent_enabled=False,
                agent_type_config={"3DSquirtle": AgentTypeConfig(count=4, print_agent_actions=False)},
            )
        )
        for _ in range(12000):
            simulation._execute_next_event(notify=False)
        fired = collections.Counter()
        for record in simulation.interceptor.iter_all_records():
            self.assertNotEqual(record.get("type"), "RUNTIME_ERROR", record.get("event"))
            event = str(record.get("event", ""))
            if "RULE FIRED" in event:
                fired[event.split(":", 1)[1].strip().split("_")[0]] += 1
        for phase in ("IDENTITY", "SENSE", "DECIDE", "MOVE", "OUTCOME", "EVALUATE"):
            self.assertGreater(fired[phase], 0, phase)
        # Orientation runs through the pyactr vision module.
        visual_events = [
            record for record in simulation.interceptor.iter_all_records()
            if record.get("type") in {"visual", "visual_location"}
        ]
        self.assertTrue(any("ENCODED VIS OBJECT" in str(r.get("event")) for r in visual_events))
        self.assertIsNone(simulation.last_error)
        # Approach beats avoid by a fixed base utility (not learned away).
        rules = simulation.spatial_agents[0].actr_agent.productions
        self.assertEqual(rules["SENSE_prioritise_friends"]["utility"], 1.2)
        self.assertEqual(rules["SENSE_prioritise_threats"]["utility"], 1.0)
        self.assertGreater(fired["SENSE"], 0)

    def test_novis_variant_runs_without_visual_module(self):
        simulation = Simulation(Tracer())
        simulation.start_simulation(
            SimulationConfig(
                virtual_level="space3d",
                human_agent_enabled=False,
                agent_type_config={"3DSquirtleNoVisModule": AgentTypeConfig(count=4, print_agent_actions=False)},
            )
        )
        for _ in range(8000):
            simulation._execute_next_event(notify=False)
        fired = collections.Counter()
        for record in simulation.interceptor.iter_all_records():
            self.assertNotEqual(record.get("type"), "RUNTIME_ERROR", record.get("event"))
            event = str(record.get("event", ""))
            self.assertNotIn("ENCODED VIS OBJECT", event)
            if "RULE FIRED" in event:
                fired[event.split(":", 1)[1].strip().split("_")[0]] += 1
        for phase in ("IDENTITY", "SENSE", "DECIDE", "MOVE"):
            self.assertGreater(fired[phase], 0, phase)
        self.assertIsNone(simulation.last_error)

    def test_contacts_drive_hazard_productions(self):
        for kind in ("3DSquirtle", "3DSquirtleNoVisModule"):
            simulation = Simulation(Tracer())
            simulation.start_simulation(
                SimulationConfig(
                    virtual_level="space3d",
                    human_agent_enabled=False,
                    agent_type_config={kind: AgentTypeConfig(count=2, print_agent_actions=False)},
                )
            )
            # Blind the predictive safety check so the agents really bump.
            for agent in simulation.spatial_agents:
                agent.actr_adapter._clearance = lambda *args, **kwargs: 99.0
            environment = simulation.middleman.experiment_environment
            environment.nearest_wall = lambda *args, **kwargs: None
            first = simulation.spatial_agents[0]
            environment.poses[id(first)] = Pose3D(0.3, 3.0, math.pi)  # facing the west wall
            hazard = []
            for step in range(80000):
                simulation._execute_next_event(notify=False)
                if step % 2000 == 1999:
                    hazard = [
                        record for record in simulation.interceptor.iter_all_records()
                        if "RULE FIRED: HAZARD_" in str(record.get("event", ""))
                    ]
                    if hazard:
                        break
            self.assertTrue(hazard, kind)
            self.assertIsNone(simulation.last_error)

    def test_approach_and_avoid_blend_into_free_motion(self):
        for kind in ("3DSquirtleNoVisModule", "3DSquirtle"):
            simulation = Simulation(Tracer())
            simulation.start_simulation(
                SimulationConfig(
                    virtual_level="space3d",
                    human_agent_enabled=False,
                    agent_type_config={kind: AgentTypeConfig(count=8, print_agent_actions=False)},
                )
            )
            fired = collections.Counter()
            for step in range(60000):
                simulation._execute_next_event(notify=False)
                if step % 3000 == 2999:
                    fired = collections.Counter(
                        str(r.get("event", "")).split(":", 1)[1].strip()
                        for r in simulation.interceptor.iter_all_records()
                        if "RULE FIRED: DECIDE_blend" in str(r.get("event", ""))
                        or "RULE FIRED: MOVE_execute_steer" in str(r.get("event", ""))
                    )
                    if fired["MOVE_execute_steer"]:
                        break
            self.assertGreater(fired["DECIDE_blend_approach_avoid"], 0, kind)
            self.assertGreater(fired["MOVE_execute_steer"], 0, kind)
            self.assertIsNone(simulation.last_error)

    def test_human_agent_rejected_in_3d(self):
        config = SimulationConfig(virtual_level="space3d", human_agent_enabled=True)
        with self.assertRaises(ValueError):
            config.validate()

    def test_goal_state_graph_has_no_dead_ends(self):
        from simulation.discovery.agent_discovery import AgentDiscovery
        from simulation.inspection.source_analysis import AgentSourceAnalyzer

        for name in ("3DSquirtle", "3DSquirtleNoVisModule"):
            info = next(i for i in AgentDiscovery().discover() if i.name == name)
            analysis = AgentSourceAnalyzer().analyze(info)
            self.assertEqual(analysis.unreachable_productions, [], name)
            self.assertEqual(list(analysis.dead_end_states), [], name)
            self.assertGreater(len(analysis.transitions), 20, name)


if __name__ == "__main__":
    unittest.main()
