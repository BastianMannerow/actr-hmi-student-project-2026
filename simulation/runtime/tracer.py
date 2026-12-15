"""Append-only simulation event tracer."""

from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from collections.abc import Iterator, Sequence
from typing import Any

from simulation.runtime.history_spool import HistorySpool


class Tracer:
    """Record global and per-agent ACT-R events in execution order.

    RAM stays bounded in long runs: :meth:`compact` moves the oldest records
    to a compressed disk spool once ``memory_limit`` is exceeded. The GUI
    works on the recent in-memory window; :meth:`all_records` returns the
    complete history (spool + memory) for exports.
    """

    memory_limit = 120_000
    memory_keep = 80_000

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []
        self._records_by_agent: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.known_agents: set[str] = set()
        self._sequence = 0
        self._spool = HistorySpool("timeline")

    def clear(self) -> None:
        self.records.clear()
        self._records_by_agent.clear()
        self.known_agents.clear()
        self._sequence = 0
        self._spool.clear()

    @property
    def archived_count(self) -> int:
        return self._spool.count

    @property
    def total_count(self) -> int:
        return self._spool.count + len(self.records)

    def compact(self) -> int:
        """Spool the oldest records to disk; return how many were moved.

        Call only between simulation steps (the runtime does), never while a
        caller holds indices into ``records``.
        """
        if len(self.records) <= self.memory_limit:
            return 0
        cut = len(self.records) - self.memory_keep
        old = self.records[:cut]
        self._spool.append(old)
        cutoff = int(old[-1]["sequence"])
        del self.records[:cut]
        for name, history in list(self._records_by_agent.items()):
            index = bisect_right(_SequenceView(history), cutoff)
            if index:
                # Replace (not mutate) so views detect the trimmed history.
                self._records_by_agent[name] = history[index:]
        return cut

    def all_records(self) -> list[dict[str, Any]]:
        return list(self.iter_all_records())

    def iter_all_records(self) -> Iterator[dict[str, Any]]:
        yield from self._spool
        yield from self.records

    def trace(self, agent: Any, event: Any) -> list[dict[str, Any]]:
        timestamp = float(getattr(agent, "actr_time", 0.0))
        name = str(getattr(agent, "name", "Unknown agent"))
        appended: list[dict[str, Any]] = []

        if name not in self.known_agents:
            self.known_agents.add(name)
            appended.append(
                self._append(
                    timestamp=timestamp,
                    event_type="agent_added",
                    event=None,
                    agent_name=name,
                )
            )

        try:
            event_type = str(event[1])
            description = event[2]
        except (IndexError, TypeError):
            event_type = type(event).__name__
            description = str(event)
        appended.append(
            self._append(
                timestamp=timestamp,
                event_type=event_type,
                event=description,
                agent_name=name,
            )
        )
        return appended

    def trace_external(
        self,
        *,
        timestamp: float,
        agent_name: str,
        event_type: str,
        event: Any,
    ) -> dict[str, Any]:
        """Record non-ACT-R activity such as human keyboard movement."""
        if agent_name not in self.known_agents:
            self.known_agents.add(agent_name)
            self._append(
                timestamp=timestamp,
                event_type="agent_added",
                event=None,
                agent_name=agent_name,
            )
        return self._append(
            timestamp=timestamp,
            event_type=event_type,
            event=event,
            agent_name=agent_name,
        )

    def _append(
        self,
        *,
        timestamp: float,
        event_type: str,
        event: Any,
        agent_name: str,
    ) -> dict[str, Any]:
        self._sequence += 1
        record = {
            "sequence": self._sequence,
            "timestamp": timestamp,
            "type": event_type,
            "event": event,
            "agent_name": agent_name,
        }
        self.records.append(record)
        self._records_by_agent[agent_name].append(record)
        return record

    def records_for_agent(self, agent_name: str | None) -> Sequence[dict[str, Any]]:
        """Return the append-only per-agent history without copying it."""
        if agent_name is None:
            return ()
        return self._records_by_agent.get(agent_name, ())

    def get_logs(self) -> list[dict[str, Any]]:
        return list(self.records)


class _SequenceView(Sequence):
    """Sequence numbers of a record list without copying it (for bisect)."""

    def __init__(self, records: list[dict[str, Any]]) -> None:
        self._records = records

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index):  # type: ignore[override]
        return int(self._records[index]["sequence"])
