"""Regression tests for the 2026 update: real-life pacing, fires, editor, robustness."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import random
import time
import unittest

from simulation.config.models import (
    AgentTypeConfig,
    RosConfig,
    SimulationConfig,
    default_custom_level,
    normalize_custom_level,
)
from simulation.runtime.simulation import Simulation
from simulation.runtime.tracer import Tracer
from simulation.world.entities import BurningBush, BurningTree, FireTarget, SpatialAgent
from simulation.world.environment import Environment
from simulation.world.level_builder import build_level, random_custom_layout


def _wait_for(predicate, simulation, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        simulation.pump_external_events()
        if predicate():
            return True
        time.sleep(0.01)
    return False


class FireStampingTests(unittest.TestCase):
    def test_fire_goes_out_after_two_passes(self):
        agent = SpatialAgent("A")
        bush = BurningBush()
        environment = Environment([[[agent], [bush], []]])
        self.assertTrue(environment.move_agent(agent, 0, 1))
        self.assertTrue(environment.move_agent(agent, 0, 1))  # first pass
        self.assertIn(bush, environment.objects_at(0, 1))
        self.assertTrue(environment.move_agent(agent, 0, -1))
        self.assertTrue(environment.move_agent(agent, 0, -1))  # second pass
        self.assertNotIn(bush, environment.objects_at(0, 1))
        self.assertEqual(environment.extinguished_fires[0]["position"], [0, 1])

    def test_passes_of_different_agents_add_up(self):
        first, second = SpatialAgent("A"), SpatialAgent("B")
        bush = BurningBush()
        environment = Environment([[[first], [bush], [second]]])
        environment.move_agent(first, 0, 1)
        environment.move_agent(first, 0, -1)
        environment.move_agent(second, 0, -1)
        environment.move_agent(second, 0, 1)
        self.assertEqual(environment.objects_at(0, 1), [])

    def test_random_level_bushes_are_always_passable(self):
        agents = [SpatialAgent(f"agent {index}") for index in range(3)]
        for seed in range(5):
            matrix = build_level("turtle_simulation", agents, random.Random(seed))
            bushes = [item for row in matrix for item in row if isinstance(item, BurningBush)]
            self.assertTrue(bushes)
            self.assertTrue(all(bush.passable and not bush.blocks_movement for bush in bushes))


class CustomGridTests(unittest.TestCase):
    def test_custom_grid_uses_drawn_layout_and_starts(self):
        layout = {"width": 4, "height": 3, "rows": ["XXXX", "XAFX", "XBXX"]}
        agent = SpatialAgent("S")
        matrix = build_level("custom_grid", [agent], custom_level=layout)
        self.assertIsInstance(matrix[0][0], BurningTree)
        self.assertIs(matrix[1][1], agent)
        self.assertIsInstance(matrix[1][2], FireTarget)
        self.assertIsInstance(matrix[2][1], BurningBush)

    def test_custom_grid_rejects_too_many_agents(self):
        layout = {"width": 3, "height": 3, "rows": ["XXX", "X.X", "XXX"]}
        with self.assertRaises(ValueError):
            build_level("custom_grid", [SpatialAgent("a"), SpatialAgent("b")], custom_level=layout)

    def test_normalization_and_random_layout(self):
        normalized = normalize_custom_level({"width": 5, "height": 3, "rows": ["X?", ""]})
        self.assertEqual(normalized["rows"], ["X....", ".....", "....."])
        layout = random_custom_layout(10, 8, random.Random(1))
        self.assertEqual(len(layout["rows"]), 8)
        self.assertEqual("".join(layout["rows"]).count("F"), 3)
        config = SimulationConfig(virtual_level="custom_grid", custom_level=default_custom_level(9, 7))
        self.assertEqual((config.width, config.height), (9, 7))


class ConfigDefaultsTests(unittest.TestCase):
    def test_performance_boost_default_and_migration(self):
        self.assertTrue(SimulationConfig().experimental_pyactr_performance_boost)
        legacy = SimulationConfig.from_dict({"experimental_pyactr_performance_boost": False})
        self.assertTrue(legacy.experimental_pyactr_performance_boost)
        current = SimulationConfig.from_dict(
            {"experimental_pyactr_performance_boost": False, "settings_schema_version": 2}
        )
        self.assertFalse(current.experimental_pyactr_performance_boost)

    def test_real_life_speed_is_capped(self):
        config = SimulationConfig(environment_mode="ros", speed_factor=-1.0)
        self.assertEqual(config.effective_speed_factor, 100.0)
        config.speed_factor = 50.0
        self.assertEqual(config.effective_speed_factor, 50.0)
        self.assertEqual(SimulationConfig(speed_factor=-1.0).effective_speed_factor, -1.0)


class RealLifeDryRunTests(unittest.TestCase):
    def _simulation(self, **ros):
        simulation = Simulation(Tracer())
        ros_config = RosConfig(dry_run=True, linear_speed=3.0, angular_speed=40.0, settle_time_s=0.0, **ros)
        config = SimulationConfig(
            environment_mode="ros",
            ros=ros_config,
            agent_type_config={"Squirtle": AgentTypeConfig(count=1, print_agent_actions=False)},
        )
        simulation.start_simulation(config)
        self.addCleanup(simulation.stop_execution)
        return simulation

    def test_agent_is_held_until_robot_arrives(self):
        simulation = self._simulation()
        agent = simulation.agent_list[0]
        environment = simulation.game_environment
        start = environment.find_agent(agent)
        for _ in range(5000):
            simulation._execute_next_event(notify=False)
            if simulation.waiting_for_robots:
                break
        self.assertTrue(simulation.waiting_for_robots, "Squirtle never issued a move")
        # While held, the digital twin has not moved and no event executes.
        self.assertEqual(environment.find_agent(agent), start)
        records = len(simulation.interceptor.records)
        self.assertIsNone(simulation._execute_next_event(notify=False))
        self.assertEqual(len(simulation.interceptor.records), records)
        self.assertNotEqual(simulation.run_state, "finished")
        self.assertTrue(_wait_for(lambda: not simulation.waiting_for_robots, simulation))
        self.assertNotEqual(environment.find_agent(agent), start)

    def test_pause_is_not_overridden_by_arrival(self):
        simulation = self._simulation()
        for _ in range(5000):
            simulation._execute_next_event(notify=False)
            if simulation.waiting_for_robots:
                break
        simulation.pause()
        self.assertTrue(_wait_for(lambda: not simulation.waiting_for_robots, simulation))
        self.assertEqual(simulation.run_state, "paused")


class RosBridgeCommandTests(unittest.TestCase):
    """Command sequence of the real bridge without a ROS installation."""

    def _bridge(self, **ros):
        from simulation.integrations.ros_turtle_bridge import RosTurtleBridge, _RobotChannel

        finished = []
        bridge = RosTurtleBridge(
            agents=[SpatialAgent("S")],
            config=RosConfig(settle_time_s=0.0, **ros),
            on_motion_finished=lambda *args: finished.append(args),
        )
        commands = []

        def rotate(channel, angle):
            commands.append(("rotate", round(angle, 2)))
            return True

        def drive(channel, distance):
            commands.append(("drive", round(distance, 2)))
            if distance > 0 and getattr(bridge, "_bump_next", False):
                channel.odom_xy = (0.0, -0.12)  # stopped 12 cm into the cell
                channel.bumped = True
                return False
            return True

        bridge._rotate = rotate
        bridge._drive = drive
        channel = _RobotChannel(agent=bridge.agents[0], namespace="/tb1", busy=True)
        self.addCleanup(bridge.close)
        return bridge, channel, commands, finished

    def test_johannes_turn_drive_turn_back(self):
        bridge, channel, commands, finished = self._bridge()
        bridge._execute_grid_move(channel, 0, -1)  # left
        self.assertEqual(commands, [("rotate", 1.57), ("drive", 0.3), ("rotate", -1.57)])
        self.assertEqual(finished, [("S", True, False)])
        self.assertAlmostEqual(channel.heading, 0.0)

    def test_keep_heading_and_bump_recovery(self):
        bridge, channel, commands, finished = self._bridge(turn_strategy="keep_heading")
        bridge._execute_grid_move(channel, 1, 0)  # down
        self.assertEqual(commands[0][0], "rotate")
        self.assertAlmostEqual(abs(commands[0][1]), 3.14, places=2)
        commands.clear()
        bridge._bump_next = True
        channel.busy = True
        channel.odom_xy = (0.0, 0.0)
        bridge._execute_grid_move(channel, 1, 0)  # down again, bumps
        self.assertEqual(commands[0], ("drive", 0.3))
        self.assertEqual(commands[1][0], "drive")
        self.assertEqual(commands[1], ("drive", -0.12))  # reversed to the start cell
        self.assertEqual(finished[-1], ("S", False, True))


class RobustnessTests(unittest.TestCase):
    def test_unexpected_exception_resets_then_removes_agent(self):
        simulation = Simulation(Tracer())
        simulation.start_simulation(
            SimulationConfig(agent_type_config={"CountingAgent": AgentTypeConfig(count=1, print_agent_actions=False)})
        )
        agent = simulation.agent_list[0]

        class Broken:
            current_event = None

            def step(self):
                raise KeyError("boom")

            def show_time(self):
                return 0.0

        agent.handle_empty_schedule = lambda: setattr(agent, "simulation", Broken())
        agent.simulation = Broken()
        for _ in range(100):
            simulation._execute_next_event(notify=False)
            if not simulation.agent_list:
                break
        self.assertEqual(simulation.agent_list, [])
        self.assertIn("consecutive failures", simulation.last_error)
        self.assertTrue(
            any(record["type"] == "RUNTIME_ERROR" for record in simulation.interceptor.records)
        )


class HeatTests(unittest.TestCase):
    def test_heat_rises_monotonically_and_saturates(self):
        from gui.environment_canvas import heat_level_for_time

        values = [heat_level_for_time(t) for t in (0, 30, 120, 300, 3000)]
        self.assertEqual(values[0], 0.0)
        self.assertEqual(values, sorted(values))
        self.assertLessEqual(values[-1], 1.0)
        self.assertGreater(values[-1], 0.99)


if __name__ == "__main__":
    unittest.main()
