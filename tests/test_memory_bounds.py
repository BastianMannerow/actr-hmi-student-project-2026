"""Long runs must keep RAM bounded without losing exported history."""

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import json
import tempfile
import unittest
import zipfile

from simulation.config.models import AgentTypeConfig, SimulationConfig
from simulation.inspection.buffer_history import BufferHistoryRecorder
from simulation.runtime.simulation import Simulation
from simulation.runtime.tracer import Tracer


class TracerCompactionTest(unittest.TestCase):
    def test_compact_spools_oldest_and_keeps_complete_history(self):
        tracer = Tracer()
        tracer.memory_limit, tracer.memory_keep = 100, 40
        for index in range(250):
            tracer.trace_external(
                timestamp=float(index),
                agent_name="A" if index % 2 else "B",
                event_type="TEST",
                event=f"event {index}",
            )
        self.assertEqual(len(tracer.records), 252)  # + two agent_added
        moved = tracer.compact()
        self.assertEqual(moved, 212)
        self.assertEqual(len(tracer.records), 40)
        self.assertEqual(tracer.archived_count, 212)
        self.assertEqual(tracer.total_count, 252)
        # Per-agent views only hold records that are still in memory.
        in_memory = {id(r) for r in tracer.records}
        for name in ("A", "B"):
            view = tracer.records_for_agent(name)
            self.assertTrue(all(id(r) in in_memory for r in view))
            self.assertEqual(len(view), 20)
        sequences = [r["sequence"] for r in tracer.iter_all_records()]
        self.assertEqual(sequences, list(range(1, 253)))
        tracer.clear()
        self.assertEqual(tracer.total_count, 0)

    def test_compact_below_limit_is_noop(self):
        tracer = Tracer()
        tracer.trace_external(timestamp=0.0, agent_name="A", event_type="TEST", event="x")
        self.assertEqual(tracer.compact(), 0)


class BufferHistoryCompactionTest(unittest.TestCase):
    def test_compact_keeps_recent_window_and_exports_all(self):
        recorder = BufferHistoryRecorder()
        recorder.memory_limit, recorder.memory_keep = 10, 4
        entries = recorder._history["A"]["goal"]
        for index in range(25):
            entries.append(
                {"sequence": index + 1, "agent_name": "A", "buffer_name": "goal"}
            )
        self.assertEqual(recorder.compact(), 21)
        self.assertEqual(recorder.history_count("A", "goal"), 4)
        complete = recorder.all_histories()["A"]["goal"]
        self.assertEqual([e["sequence"] for e in complete], list(range(1, 26)))
        recorder.clear()
        self.assertEqual(recorder.archived_count, 0)


class SimulationMemoryTest(unittest.TestCase):
    def test_long_run_stays_bounded_and_export_is_complete(self):
        tracer = Tracer()
        tracer.memory_limit, tracer.memory_keep = 600, 300
        simulation = Simulation(tracer)
        simulation.buffer_history.memory_limit = 60
        simulation.buffer_history.memory_keep = 30
        simulation.start_simulation(
            SimulationConfig(
                agent_type_config={
                    "Squirtle": AgentTypeConfig(count=2, print_agent_actions=False)
                }
            )
        )
        try:
            for index in range(3000):
                simulation._execute_next_event(notify=False)
                if index % 200 == 0:
                    simulation.maintain_memory()
            simulation.maintain_memory()
            self.assertLessEqual(len(tracer.records), 600)
            self.assertGreater(tracer.archived_count, 0)
            for buffers in simulation.buffer_history._history.values():
                for entries in buffers.values():
                    self.assertLessEqual(len(entries), 60)

            from simulation.export.history_export import SimulationHistoryExporter

            with tempfile.TemporaryDirectory() as folder:
                path = SimulationHistoryExporter().export(
                    os.path.join(folder, "run.zip"), simulation
                )
                with zipfile.ZipFile(path) as archive:
                    names = archive.namelist()
                    self.assertIn("events/all_events.jsonl", names)
                    lines = archive.read("events/all_events.jsonl").decode().splitlines()
                    self.assertEqual(len(lines), tracer.total_count)
                    sequences = [json.loads(line)["sequence"] for line in lines]
                    self.assertEqual(sequences, sorted(sequences))
        finally:
            tracer.clear()
            simulation.buffer_history.clear()


class RosNetworkConfigTest(unittest.TestCase):
    def test_network_environment_for_discovery_server(self):
        from simulation.config.models import RosConfig

        self.assertEqual(RosConfig().network_environment(), {})
        env = RosConfig(domain_id=7, discovery_server="192.168.0.42").network_environment()
        self.assertEqual(env["ROS_DOMAIN_ID"], "7")
        self.assertEqual(env["ROS_DISCOVERY_SERVER"], "192.168.0.42:11811")
        self.assertEqual(env["RMW_IMPLEMENTATION"], "rmw_fastrtps_cpp")
        self.assertEqual(env["ROS_SUPER_CLIENT"], "True")
        restored = RosConfig.from_dict(RosConfig(domain_id=3, discovery_server="10.0.0.1:11888").to_dict())
        self.assertEqual(restored.domain_id, 3)
        self.assertEqual(restored.network_environment()["ROS_DISCOVERY_SERVER"], "10.0.0.1:11888")
        with self.assertRaises(ValueError):
            RosConfig(domain_id=500).validate()


if __name__ == "__main__":
    unittest.main()
