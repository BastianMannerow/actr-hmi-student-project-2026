"""Runtime orchestration for the PyQt6 ACT-R simulation."""

from __future__ import annotations

import contextlib
import gc
import heapq
import os
import queue
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any

import pyactr as actr
import simpy
from PyQt6.QtCore import QTimer

from gui.application import create_application
from gui.main_window import SimulationMainWindow
from simulation.integrations import pyactr_extension
from simulation.runtime.agent_construct import AgentConstruct
from simulation.runtime.agent_type_factory import AgentTypeReturner
from simulation.world.environment import Environment
from simulation.world.factory import create_environment
from simulation.world.human_agent import HumanAgent
from simulation.runtime.middleman import Middleman
from simulation.inspection.buffer_history import BufferHistoryRecorder
from simulation.config.models import (
    REAL_LIFE_MAX_SPEED_FACTOR,
    SPEED_PRESETS,
    SimulationConfig,
)
from simulation.config.settings_store import SimulationSettingsStore
from simulation.export.history_export import SimulationHistoryExporter
from pyactr_overrides import manager as pyactr_performance


_TIME_EPSILON = 1e-9
_MAX_CONSECUTIVE_ZERO_TIME_EVENTS = 1000
# An agent whose pyactr simulation fails this many times in a row without a
# single successful event in between is removed instead of looping forever.
_MAX_CONSECUTIVE_AGENT_FAILURES = 25
# Long-running GUI sessions periodically run a full garbage collection while
# the simulation is otherwise idle (seconds of wall-clock time).
_GC_INTERVAL_SECONDS = 120.0


class Simulation:
    """Build agents and coordinate pausable Step, Automatic, and Jump modes."""

    def __init__(self, interceptor: Any) -> None:
        self.interceptor = interceptor
        self.config = SimulationConfig()
        self.agent_type_returner = AgentTypeReturner()
        self.buffer_history = BufferHistoryRecorder()
        self.history_exporter = SimulationHistoryExporter()
        self.settings_store: SimulationSettingsStore | None = None
        pyactr_extension.fix_pyactr()
        pyactr_extension.fix_utility_learning()
        self._devnull = open(os.devnull, "w", encoding="utf-8")

        # pyactr Event.time values are absolute model times.  Keep the
        # wrapper clock on exactly the same absolute time base.
        self.global_sim_time = 0.0
        self._last_global_time_delta = 0.0
        self.agent_list: list[AgentConstruct] = []
        self._agents_by_name: dict[str, AgentConstruct] = {}
        self._active_agent_ids: set[int] = set()
        self._schedule_heap: list[tuple[float, int, int, AgentConstruct]] = []
        self._schedule_versions: dict[int, int] = {}
        self._schedule_serial = 0
        self.human_agent: HumanAgent | None = None
        # Real-life synchronisation: per-agent holds while a robot moves.
        self._motion_holds: dict[str, dict[str, Any]] = {}
        self._external_events: "queue.SimpleQueue[tuple[Any, tuple[Any, ...]]]" = queue.SimpleQueue()
        self._main_thread = threading.get_ident()
        self._external_pump_timer: QTimer | None = None
        self._last_gc = time.monotonic()
        self.real_life_wall_started: float | None = None
        self.actr_environment: Any | None = None
        self.middleman: Middleman | None = None
        self.game_environment: Environment | None = None

        self.qt_app = None
        self.main_window: SimulationMainWindow | None = None
        self._auto_timer: QTimer | None = None
        self._jump_timer: QTimer | None = None
        self._gui_notify_timer: QTimer | None = None
        self._gui_notify_pending = False

        self.initialized = False
        self.run_state = "not_started"
        self.execution_mode = self.config.execution_mode
        self.jumping = False
        self.jump_target: str | None = None
        self.jump_agent_name: str | None = None
        self.last_error: str | None = None
        self._mirror_config_attributes()

    def __del__(self) -> None:
        handle = getattr(self, "_devnull", None)
        if handle is not None:
            try:
                handle.close()
            except Exception:
                pass

    def run_simulation(self) -> int:
        """Open the maximized GUI; the model is started from the GUI."""
        self.qt_app = create_application(sys.argv)
        self.settings_store = SimulationSettingsStore()
        self.config = self.settings_store.load()
        self.execution_mode = self.config.execution_mode
        self._mirror_config_attributes()
        self._auto_timer = QTimer()
        self._auto_timer.setSingleShot(True)
        self._auto_timer.timeout.connect(self._automatic_tick)
        self._jump_timer = QTimer()
        self._jump_timer.setSingleShot(True)
        self._jump_timer.timeout.connect(self._jump_tick)
        self._gui_notify_timer = QTimer()
        self._gui_notify_timer.setSingleShot(True)
        self._gui_notify_timer.timeout.connect(self._flush_gui_notification)
        # ROS callbacks are queued from worker threads and applied here, in
        # the Qt thread, so robot feedback never touches Qt or pyactr state
        # concurrently with an ACT-R step.
        self._external_pump_timer = QTimer()
        self._external_pump_timer.setInterval(25)
        self._external_pump_timer.timeout.connect(self._external_pump_tick)
        self._external_pump_timer.start()
        self._install_exception_guard()

        self.main_window = SimulationMainWindow(
            tracer=self.interceptor,
            simulation=self,
        )
        self.main_window.showMaximized()
        return self.qt_app.exec()

    def start_simulation(self, config: SimulationConfig) -> None:
        """Build or rebuild a simulation from the complete GUI configuration."""
        config.validate()
        self.stop_execution()
        if self.game_environment is not None:
            try:
                self.game_environment.close()
            except Exception:
                pass
        self.config = config
        try:
            pyactr_performance.configure(
                config.experimental_pyactr_performance_boost
            )
        except Exception as exc:
            # Never block a run because the optional overrides do not fit the
            # bundled pyactr; fall back to the reference implementation.
            pyactr_performance.configure(False)
            config.experimental_pyactr_performance_boost = False
            self.last_error = (
                "pyactr performance overrides disabled: "
                f"{type(exc).__name__}: {exc}"
            )
        if self.settings_store is not None:
            self.settings_store.save(config)
        self._mirror_config_attributes()
        self.execution_mode = config.execution_mode
        self.global_sim_time = 0.0
        self._last_global_time_delta = 0.0
        self.agent_list.clear()
        self._agents_by_name.clear()
        self._active_agent_ids.clear()
        self._schedule_heap.clear()
        self._schedule_versions.clear()
        self._schedule_serial = 0
        self.human_agent = None
        self._motion_holds.clear()
        self._drain_external_events(discard=True)
        self.real_life_wall_started = (
            time.monotonic() if config.environment_mode == "ros" else None
        )
        self.interceptor.clear()
        self.buffer_history.clear()
        self.agent_type_returner.clear_cache()
        if not str(self.last_error or "").startswith("pyactr performance"):
            self.last_error = None
        self.jump_target = None
        self.jump_agent_name = None

        self.actr_environment = actr.Environment(
            focus_position=config.focus_position
        )
        self.middleman = Middleman(self, config.print_middleman)
        self.agent_builder()
        self.game_environment = create_environment(
            config,
            self.spatial_agents,
            self,
        )
        self.middleman.set_game_environment(self.game_environment)

        # Build each pyactr simulation with the real initial level frame rather
        # than a dummy stimulus. This prevents the first environment event from
        # overwriting current world data and makes later EmptySchedule resets
        # reuse a valid, up-to-date frame.
        for agent in self.agent_list:
            agent.update_stimulus(publish=False, force=True)
            agent.set_simulation()
            agent.update_stimulus(publish=True)
            self._schedule_agent(agent)
            self.buffer_history.capture_agent(
                agent, force=True, reason="initialization"
            )

        self.initialized = True
        self.run_state = "running"
        if self.main_window is not None:
            self.main_window.set_environment(self.game_environment)
        self.notify_gui()
        if self.execution_mode == "automatic":
            self._schedule_automatic_step()

    @property
    def spatial_agents(self) -> list[Any]:
        """Return all entities that occupy grid cells in normal simulations."""
        entities: list[Any] = list(self.agent_list)
        if self.human_agent is not None:
            entities.append(self.human_agent)
        return entities

    def agent_builder(self) -> None:
        """Build ACT-R agents and the optional human-controlled grid entity."""
        if self.actr_environment is None or self.middleman is None:
            raise RuntimeError("The ACT-R environment has not been initialized.")

        for agent_type, type_config in sorted(
            self.config.agent_type_config.items()
        ):
            print_actions = type_config.print_agent_actions
            for index in range(type_config.count):
                name = f"{agent_type} {index + 1}"
                agent = AgentConstruct(
                    agent_type,
                    self.actr_environment,
                    None,
                    self.middleman,
                    name,
                    name,
                    self.config.los,
                )
                agent.actr_time = 0.0
                agent.print_agent_actions = print_actions
                self.agent_list.append(agent)
                self._agents_by_name[name] = agent
                self._active_agent_ids.add(id(agent))

        if self.config.human_agent_enabled:
            human_name = self.config.human_agent_name.strip()
            occupied_names = {agent.name.casefold() for agent in self.agent_list}
            if human_name.casefold() in occupied_names:
                raise ValueError(
                    "The human agent name must differ from every ACT-R agent name."
                )
            self.human_agent = HumanAgent(human_name)

        all_spatial_agents = self.spatial_agents
        for agent in self.agent_list:
            agent.set_agent_dictionary(all_spatial_agents)
            identifiers = list(agent.get_agent_dictionary())
            artifacts = self.agent_type_returner.return_agent_type(
                agent.actr_agent_type_name,
                self.actr_environment,
                identifiers,
            )
            if artifacts is None:
                raise ValueError(
                    f"Agent type '{agent.actr_agent_type_name}' is not an executable "
                    "ACT-R model."
                )
            actr_construct, actr_agent, actr_adapter = artifacts
            agent.set_actr_agent(actr_agent)
            agent.set_actr_adapter(actr_adapter)
            agent.set_actr_construct(actr_construct)

    def move_human_agent(self, direction: str) -> bool:
        """Move the optional human agent independently of ACT-R timing."""
        if (
            not self.initialized
            or self.human_agent is None
            or self.game_environment is None
        ):
            return False
        movements = {
            "up": (-1, 0),
            "down": (1, 0),
            "left": (0, -1),
            "right": (0, 1),
        }
        delta = movements.get(direction)
        if delta is None:
            return False
        moved = self.game_environment.move_agent(
            self.human_agent, delta[0], delta[1]
        )
        if moved:
            self.interceptor.trace_external(
                timestamp=self.global_sim_time,
                agent_name=self.human_agent.name,
                event_type="HUMAN",
                event=f"MOVE {direction.upper()}",
            )
            self.notify_gui()
        return moved

    # ------------------------------------------------------------------
    # Real-life (ROS) synchronisation
    # ------------------------------------------------------------------
    def post_external_event(self, callback: Any, *args: Any) -> None:
        """Thread-safe entry point for robot callbacks.

        Calls from the simulation thread run immediately; calls from ROS
        worker threads are queued and applied by :meth:`pump_external_events`.
        """
        if threading.get_ident() == self._main_thread:
            callback(*args)
            return
        self._external_events.put((callback, args))

    def pump_external_events(self) -> int:
        """Apply queued robot feedback in the simulation thread."""
        processed = 0
        while True:
            try:
                callback, args = self._external_events.get_nowait()
            except queue.Empty:
                break
            processed += 1
            try:
                callback(*args)
            except Exception as exc:
                self.last_error = (
                    f"Robot feedback could not be applied: {type(exc).__name__}: {exc}"
                )
        return processed

    def _drain_external_events(self, *, discard: bool) -> None:
        if discard:
            while True:
                try:
                    self._external_events.get_nowait()
                except queue.Empty:
                    return
        self.pump_external_events()

    def _external_pump_tick(self) -> None:
        try:
            if self.pump_external_events():
                self.notify_gui()
            self._maybe_collect_garbage()
        except Exception as exc:  # pragma: no cover - defensive
            self.last_error = f"{type(exc).__name__}: {exc}"

    @property
    def waiting_for_robots(self) -> bool:
        """True when every remaining ACT-R agent waits for its robot."""
        if not self._motion_holds or not self.agent_list:
            return False
        return all(agent.name in self._motion_holds for agent in self.agent_list)

    def motion_holds(self) -> dict[str, dict[str, Any]]:
        now = time.monotonic()
        return {
            name: {**hold, "elapsed": now - float(hold.get("started", now))}
            for name, hold in self._motion_holds.items()
        }

    def is_agent_held(self, agent: Any) -> bool:
        return str(getattr(agent, "name", "")) in self._motion_holds

    def external_motion_started(
        self, agent_name: str, target_cell: tuple[int, int] | None = None
    ) -> None:
        """Hold one agent while its physical robot turns and drives.

        Only this agent stops executing ACT-R events; other agents continue.
        Pause/Resume stays fully under user control and is not overwritten
        when the robot arrives.
        """
        if self.config.environment_mode != "ros":
            return
        self._motion_holds[str(agent_name)] = {
            "started": time.monotonic(),
            "actr_time": float(self.global_sim_time),
            "target_cell": target_cell,
        }
        self.interceptor.trace_external(
            timestamp=self.global_sim_time,
            agent_name=agent_name,
            event_type="ROS",
            event=(
                f"MOTION STARTED -> {target_cell}"
                if target_cell is not None
                else "MOTION STARTED"
            ),
        )
        self.notify_gui()

    def external_motion_finished(self, agent_name: str, success: bool) -> None:
        """Release the agent once the robot has arrived (or failed)."""
        if self.config.environment_mode != "ros":
            return
        hold = self._motion_holds.pop(str(agent_name), None)
        duration = (
            time.monotonic() - float(hold.get("started", time.monotonic()))
            if hold
            else 0.0
        )
        self.interceptor.trace_external(
            timestamp=self.global_sim_time,
            agent_name=agent_name,
            event_type="ROS",
            event=(
                f"MOTION FINISHED after {duration:.2f}s"
                if success
                else f"MOTION FAILED after {duration:.2f}s"
            ),
        )
        agent = self._agents_by_name.get(str(agent_name))
        if agent is not None:
            agent.mark_perception_dirty()
            self._schedule_agent(agent)
        if self.jumping and self._jump_timer is not None and not self._jump_timer.isActive():
            self._jump_timer.start(0)
        elif (
            self.run_state == "running"
            and self.execution_mode == "automatic"
            and self._auto_timer is not None
            and not self._auto_timer.isActive()
        ):
            self._schedule_automatic_step()
        self.notify_gui()

    def external_motion_error(self, agent_name: str, message: str) -> None:
        """Expose asynchronous ROS failures in the GUI and exported timeline."""
        self.last_error = f"ROS movement for {agent_name} failed: {message}"
        self.interceptor.trace_external(
            timestamp=self.global_sim_time,
            agent_name=agent_name,
            event_type="ROS_ERROR",
            event=message,
        )
        self.notify_gui()

    def emergency_stop_robots(self) -> None:
        """Pause cognition and cancel every running robot goal."""
        self.pause()
        stop = getattr(self.game_environment, "emergency_stop", None)
        if callable(stop):
            stop()

    def _effective_speed_factor(self) -> float:
        speed = float(self.speed_factor)
        if self.config.environment_mode == "ros" and (
            speed < 0 or speed > REAL_LIFE_MAX_SPEED_FACTOR
        ):
            return REAL_LIFE_MAX_SPEED_FACTOR
        return speed

    # ------------------------------------------------------------------
    # Robustness helpers
    # ------------------------------------------------------------------
    def _install_exception_guard(self) -> None:
        """Keep the GUI alive if an exception escapes a Qt slot.

        PyQt6 aborts the whole process on unhandled exceptions in slots.
        Long simulations must survive single faulty events, so the error is
        logged, the run is paused and the user can inspect and resume it.
        """
        previous = sys.excepthook

        def hook(exc_type, exc, tb):
            if issubclass(exc_type, (KeyboardInterrupt, SystemExit)):
                previous(exc_type, exc, tb)
                return
            traceback.print_exception(exc_type, exc, tb)
            self.last_error = f"Unexpected {exc_type.__name__}: {exc} (simulation paused)"
            try:
                if self.initialized and self.run_state in {"running", "jumping"}:
                    self.pause()
                else:
                    self.notify_gui(force=True)
            except Exception:
                pass

        sys.excepthook = hook

    def _maybe_collect_garbage(self) -> None:
        if self.jumping:
            return  # a jump scans the record list by index; keep it stable
        self.maintain_memory()
        now = time.monotonic()
        if now - self._last_gc < _GC_INTERVAL_SECONDS:
            return
        self._last_gc = now
        gc.collect()

    def maintain_memory(self, *, force_gc: bool = False) -> int:
        """Bound RAM for long runs.

        Older trace records and buffer-history entries are moved to a
        compressed temporary spool on disk (still included in exports). Call
        only between events, never while a caller holds list indices into
        ``interceptor.records``. Returns the number of entries moved.
        """
        moved = 0
        compact = getattr(self.interceptor, "compact", None)
        if callable(compact):
            moved += int(compact() or 0)
        moved += int(self.buffer_history.compact() or 0)
        if force_gc or moved:
            gc.collect()
        return moved

    def set_execution_mode(self, mode: str) -> None:
        """Switch live between Step and Automatic execution."""
        if mode not in {"single", "automatic"}:
            raise ValueError(f"Unknown execution mode: {mode}")
        self.execution_mode = mode
        self.config.execution_mode = mode
        if self._auto_timer is not None:
            self._auto_timer.stop()
        if (
            self.initialized
            and self.run_state == "running"
            and mode == "automatic"
        ):
            self._schedule_automatic_step()
        self.notify_gui()

    def set_speed_factor(self, speed_factor: float) -> None:
        allowed = {value for _, value in SPEED_PRESETS}
        if float(speed_factor) not in allowed:
            raise ValueError("Unknown speed preset.")
        self.speed_factor = float(speed_factor)
        self.config.speed_factor = float(speed_factor)
        if (
            self.initialized
            and self.run_state == "running"
            and self.execution_mode == "automatic"
        ):
            if self._auto_timer is not None:
                self._auto_timer.stop()
            self._schedule_automatic_step()

    def pause(self) -> None:
        """Pause Automatic execution or cancel an active production jump."""
        if not self.initialized:
            return
        if self._auto_timer is not None:
            self._auto_timer.stop()
        if self._jump_timer is not None:
            self._jump_timer.stop()
        self.jumping = False
        self.run_state = "paused"
        self.notify_gui()

    def resume(self) -> None:
        """Resume using the currently selected execution mode."""
        if not self.initialized or not self.agent_list:
            return
        self.run_state = "running"
        self.jumping = False
        if self.execution_mode == "automatic":
            self._schedule_automatic_step()
        self.notify_gui()

    def stop_execution(self) -> None:
        self._motion_holds.clear()
        if self._auto_timer is not None:
            self._auto_timer.stop()
        if self._jump_timer is not None:
            self._jump_timer.stop()
        self.jumping = False
        if self.initialized:
            self.run_state = "stopped"
        if self.game_environment is not None:
            try:
                self.game_environment.close()
            except Exception:
                pass

    def step_once(self, *, force: bool = False) -> bool:
        """Execute one visible cognitive event."""
        if not self.initialized or not self.agent_list:
            return False
        if not force and (
            self.run_state != "running" or self.execution_mode != "single"
        ):
            return False
        if self.waiting_for_robots:
            self.last_error = "All agents wait for their TurtleBots to arrive."
            self.notify_gui()
            return False
        return self._execute_next_event() is not None

    def _schedule_automatic_step(self) -> None:
        if (
            not self.initialized
            or self.run_state != "running"
            or self.execution_mode != "automatic"
            or self.jumping
            or not self.agent_list
            or self._auto_timer is None
        ):
            return

        if self.waiting_for_robots:
            # Nothing may run until a robot arrives; external_motion_finished
            # restarts the timer.
            return
        speed = self._effective_speed_factor()
        if speed == -1.0:
            self._auto_timer.start(0)
            return
        # The previous visible event already established how far the shared
        # model clock advanced.  Delaying by that delta avoids treating an
        # absolute timestamp as a duration and lets lagging agents catch up
        # without adding artificial wall-clock time.
        delay = max(0.0, float(self._last_global_time_delta))
        factor = 100.0 / speed
        milliseconds = max(1, round(delay * factor * 1000))
        self._auto_timer.start(milliseconds)

    def _automatic_tick(self) -> None:
        try:
            self._automatic_tick_inner()
        except Exception as exc:
            traceback.print_exc()
            self.last_error = (
                f"Automatic execution paused after {type(exc).__name__}: {exc}"
            )
            self.pause()

    def _automatic_tick_inner(self) -> None:
        if self.run_state != "running" or self.execution_mode != "automatic":
            return
        if self.waiting_for_robots:
            return
        if self._effective_speed_factor() == -1.0:
            deadline = time.perf_counter() + 0.010
            processed = 0
            while (
                self.agent_list
                and self.run_state == "running"
                and time.perf_counter() < deadline
                and processed < 128
            ):
                if self._execute_next_event(notify=False) is None and (
                    not self.agent_list or self.waiting_for_robots
                ):
                    break
                processed += 1
            self.notify_gui()
        else:
            self._execute_next_event()
        if not self.agent_list:
            self.run_state = "finished"
            self.notify_gui(force=True)
            return
        self._schedule_automatic_step()

    def _execute_next_event(
        self, *, notify: bool = True
    ) -> tuple[AgentConstruct, Any] | None:
        if not self.agent_list:
            self.run_state = "finished"
            self.notify_gui()
            return None

        assert self.middleman is not None
        # Schedule by the next event already queued inside each independent
        # pyactr/SimPy environment. A versioned heap avoids sorting every agent
        # before every visible event.
        agent = self._pop_scheduled_agent()
        if agent is None:
            self._rebuild_schedule()
            agent = self._pop_scheduled_agent()
        if agent is None:
            if self._motion_holds:
                # Every remaining agent waits for its robot: not finished.
                if notify:
                    self.notify_gui()
                return None
            self.run_state = "finished"
            if notify:
                self.notify_gui(force=True)
            return None
        previous_agent_time = float(agent.actr_time)
        previous_global_time = float(self.global_sim_time)
        # The pyactr Environment is shared. Publish only the frame of the agent
        # that is about to step, so its visual requests and automatic buffers
        # cannot accidentally consume another agent's point of view.
        agent.update_stimulus(publish=True)

        try:
            with self.suppress_stdout():
                agent.simulation.step()
            event = agent.simulation.current_event
            if event is None:
                raise RuntimeError(
                    f"{agent.name} did not produce an ACT-R event."
                )

            # ``Event.time`` and ``Simulation.show_time()`` are absolute
            # pyactr/SimPy timestamps.  The old runtime added that absolute
            # value to ``actr_time`` on every event, producing quadratic time
            # inflation.  show_time() is authoritative; Event.time is retained
            # as a compatibility fallback.
            try:
                event_time = float(agent.simulation.show_time())
            except (AttributeError, TypeError, ValueError):
                event_time = float(getattr(event, "time", previous_agent_time))

            if event_time < previous_agent_time - _TIME_EPSILON:
                raise RuntimeError(
                    f"{agent.name} ACT-R time moved backwards from "
                    f"{previous_agent_time:g} to {event_time:g}."
                )

            agent_delta = max(0.0, event_time - previous_agent_time)
            if agent_delta > _TIME_EPSILON:
                agent.no_increase_count = 0
            else:
                agent.no_increase_count = (
                    getattr(agent, "no_increase_count", 0) + 1
                )

            # Several normal pyactr events may occur at the same timestamp.
            # Keep a high guard against a genuinely non-advancing event loop
            # without terminating valid conflict-resolution/buffer clusters.
            if agent.no_increase_count >= _MAX_CONSECUTIVE_ZERO_TIME_EVENTS:
                self.last_error = (
                    f"{agent.name} produced "
                    f"{_MAX_CONSECUTIVE_ZERO_TIME_EVENTS} consecutive "
                    "events without advancing ACT-R time."
                )
                self._remove_agent(agent)
                if not self.agent_list:
                    self.run_state = "finished"
                if notify:
                    self.notify_gui(force=True)
                return None

            agent.actr_time = event_time
            agent.consecutive_failures = 0
            # Agents run on independent absolute pyactr clocks.  The shared
            # elapsed model time is the furthest local clock reached, not the
            # sum of event timestamps.
            self.global_sim_time = max(self.global_sim_time, event_time)
            self._last_global_time_delta = max(
                0.0, self.global_sim_time - previous_global_time
            )
            agent.actr_extension()
            if agent.print_agent_actions:
                print(f"{agent.name}, {agent.actr_time}, {event}")
            key = pyactr_extension.key_pressed(agent)
            if key:
                self.middleman.motor_input(key, agent)

            self.interceptor.trace(agent, event)
            self.buffer_history.capture_agent(
                agent, event=event, reason="event"
            )
            self._schedule_agent(agent)
            if notify:
                self.notify_gui()
            return agent, event

        except Exception as exc:
            # EmptySchedule is the normal signal for a model without a
            # matching production; every other exception is unexpected but
            # must not end a long run. The agent is rebuilt on its absolute
            # timeline. Agents that fail persistently are removed.
            if isinstance(exc, simpy.core.EmptySchedule):
                self.last_error = (
                    f"{agent.name}: no production matched (EmptySchedule); "
                    "restarted from its initial goal."
                )
            else:
                self.last_error = f"{agent.name}: {type(exc).__name__}: {exc}"
            failures = int(getattr(agent, "consecutive_failures", 0)) + 1
            agent.consecutive_failures = failures
            if not isinstance(exc, simpy.core.EmptySchedule):
                self.interceptor.trace_external(
                    timestamp=self.global_sim_time,
                    agent_name=agent.name,
                    event_type="RUNTIME_ERROR",
                    event=f"{type(exc).__name__}: {exc}",
                )
            if failures >= _MAX_CONSECUTIVE_AGENT_FAILURES:
                self.last_error = (
                    f"{agent.name} was removed after {failures} consecutive "
                    f"failures. Last error: {type(exc).__name__}: {exc}"
                )
                self._remove_agent(agent)
                if not self.agent_list:
                    self.run_state = "finished"
                if notify:
                    self.notify_gui(force=True)
                return None
            try:
                agent.handle_empty_schedule()
                self.buffer_history.capture_agent(
                    agent,
                    force=True,
                    reason="schedule_reset",
                )
            except Exception as reset_exc:
                self.last_error = (
                    f"{self.last_error}; reset failed: "
                    f"{type(reset_exc).__name__}: {reset_exc}"
                )
                if agent in self.agent_list:
                    self._remove_agent(agent)
                if not self.agent_list:
                    self.run_state = "finished"
            else:
                self._schedule_agent(agent)
            if notify:
                self.notify_gui(force=True)
            return None

    @staticmethod
    def _next_scheduled_time(agent: AgentConstruct) -> float:
        simulation = getattr(agent, "simulation", None)
        if simulation is None:
            return float("inf")
        peek = getattr(simulation, "peek_next_event_time", None)
        if callable(peek):
            try:
                return float(peek())
            except Exception:
                pass
        environment = getattr(simulation, "_Simulation__simulation", None)
        try:
            return float(environment.peek())
        except Exception:
            return float("inf")

    def _schedule_agent(self, agent: AgentConstruct) -> None:
        if id(agent) not in self._active_agent_ids:
            return
        identifier = id(agent)
        version = self._schedule_versions.get(identifier, 0) + 1
        self._schedule_versions[identifier] = version
        self._schedule_serial += 1
        heapq.heappush(
            self._schedule_heap,
            (
                self._next_scheduled_time(agent),
                self._schedule_serial,
                version,
                agent,
            ),
        )

    def _pop_scheduled_agent(self) -> AgentConstruct | None:
        deferred: list[tuple[float, int, int, AgentConstruct]] = []
        chosen: AgentConstruct | None = None
        while self._schedule_heap:
            entry = heapq.heappop(self._schedule_heap)
            _time, _serial, version, agent = entry
            identifier = id(agent)
            if identifier not in self._active_agent_ids:
                continue
            if self._schedule_versions.get(identifier) != version:
                continue
            if self._motion_holds and agent.name in self._motion_holds:
                # The robot of this agent is still moving: keep the entry
                # but let other agents continue.
                deferred.append(entry)
                continue
            chosen = agent
            break
        for entry in deferred:
            heapq.heappush(self._schedule_heap, entry)
        return chosen

    def _rebuild_schedule(self) -> None:
        self._schedule_heap.clear()
        for agent in self.agent_list:
            self._schedule_agent(agent)

    def _remove_agent(self, agent: AgentConstruct) -> None:
        self._motion_holds.pop(str(getattr(agent, "name", "")), None)
        if agent in self.agent_list:
            self.agent_list.remove(agent)
        identifier = id(agent)
        self._active_agent_ids.discard(identifier)
        self._schedule_versions.pop(identifier, None)
        name = str(getattr(agent, "name", ""))
        if self._agents_by_name.get(name) is agent:
            self._agents_by_name.pop(name, None)
        if self.game_environment is not None:
            self.game_environment.remove_agent_from_game(agent)

    def start_jump(
        self, production_name: str, agent_name: str | None = None
    ) -> None:
        """Run UI-friendly microsteps until the requested production fires."""
        target = production_name.strip()
        if not self.initialized or not target or not self.agent_list:
            return
        if self._auto_timer is not None:
            self._auto_timer.stop()
        self.jumping = True
        self.jump_target = target
        self.jump_agent_name = agent_name
        self.run_state = "jumping"
        self.last_error = None
        if self._jump_timer is not None:
            self._jump_timer.start(0)
        self.notify_gui()

    def _jump_tick(self) -> None:
        try:
            self._jump_tick_inner()
        except Exception as exc:
            traceback.print_exc()
            self.last_error = f"Production jump stopped after {type(exc).__name__}: {exc}"
            self._finish_jump(found=False)

    def _jump_tick_inner(self) -> None:
        if not self.jumping:
            return
        if self.waiting_for_robots:
            return  # resumed by external_motion_finished
        if not self.agent_list:
            self._finish_jump(found=False, finished=True)
            return

        before = len(self.interceptor.records)
        self._execute_next_event()
        new_records = self.interceptor.records[before:]
        for record in new_records:
            if (
                self.jump_agent_name
                and record.get("agent_name") != self.jump_agent_name
            ):
                continue
            if self._record_matches_production(
                record, self.jump_target or ""
            ):
                self._finish_jump(found=True)
                return
        if not self.agent_list:
            self._finish_jump(found=False, finished=True)
            return
        if self.jumping and self._jump_timer is not None:
            self._jump_timer.start(0)

    def _finish_jump(
        self, *, found: bool, finished: bool = False
    ) -> None:
        self.jumping = False
        self.run_state = "finished" if finished else "paused"
        if found:
            self.last_error = None
        elif finished:
            self.last_error = (
                "The simulation ended before the requested production fired."
            )
        else:
            self.last_error = (
                "The production jump stopped before the target was reached."
            )
        self.notify_gui()

    @staticmethod
    def _record_matches_production(
        record: dict[str, Any], target: str
    ) -> bool:
        if str(record.get("type", "")).upper() != "PROCEDURAL":
            return False
        event = str(record.get("event", "")).strip()
        prefix = "RULE FIRED:"
        fired = (
            event[len(prefix) :].strip()
            if event.upper().startswith(prefix)
            else event
        )
        return fired.casefold() == target.strip().casefold()

    def get_production_names(self, agent_name: str | None = None) -> list[str]:
        """Return production names globally or for one selected runtime agent."""
        names: set[str] = set()
        for agent in self.agent_list:
            if agent_name and str(getattr(agent, "name", "")) != agent_name:
                continue
            productions = getattr(
                getattr(agent, "actr_agent", None), "productions", None
            )
            try:
                names.update(str(name) for name in productions.keys())
            except AttributeError:
                continue
        return sorted(names, key=str.lower)

    def save_settings(self, config: SimulationConfig | None = None) -> None:
        """Persist controls without rewriting a running simulation's build state."""
        payload = config or self.config
        if not self.initialized and config is not None:
            self.config = config
            self.execution_mode = config.execution_mode
            self._mirror_config_attributes()
        if self.settings_store is not None:
            self.settings_store.save(payload)

    def reset_settings(self) -> SimulationConfig:
        config = (
            self.settings_store.reset()
            if self.settings_store is not None
            else SimulationConfig()
        )
        if not self.initialized:
            self.config = config
            self.execution_mode = config.execution_mode
            self._mirror_config_attributes()
        return config

    def get_agent_by_name(self, agent_name: str) -> AgentConstruct | None:
        return self._agents_by_name.get(str(agent_name))

    def replace_agent_buffer_from_string(
        self, agent_name: str, buffer_name: str, chunk_string: str
    ) -> None:
        agent = self.get_agent_by_name(agent_name)
        if agent is None:
            raise KeyError(f"Unknown agent: {agent_name}")
        chunk = pyactr_extension.chunk_from_string(chunk_string)
        pyactr_extension.replace_buffer(agent, buffer_name, chunk)
        self.buffer_history.capture_agent(
            agent, reason="manual_buffer_update"
        )
        self.last_error = None
        self.notify_gui()

    def export_history(self, path: str | Path) -> Path:
        if not self.initialized:
            raise RuntimeError("No simulation has been started yet.")
        for agent in self.agent_list:
            self.buffer_history.capture_agent(agent, reason="export")
        return self.history_exporter.export(path, self)

    def notify_gui(self, *, force: bool = False) -> None:
        if self.main_window is None:
            return
        automatic = (
            not force
            and self.execution_mode == "automatic"
            and self.run_state == "running"
            and self._gui_notify_timer is not None
        )
        if automatic:
            self._gui_notify_pending = True
            if not self._gui_notify_timer.isActive():
                self._gui_notify_timer.start(33)
            return
        self._emit_gui_refresh()

    def _flush_gui_notification(self) -> None:
        if not self._gui_notify_pending:
            return
        self._gui_notify_pending = False
        self._emit_gui_refresh()

    def _emit_gui_refresh(self) -> None:
        if self.main_window is None:
            return
        signal = getattr(self.main_window, "refresh_requested", None)
        if signal is not None:
            signal.emit()
        else:
            self.main_window.refresh()

    def _mirror_config_attributes(self) -> None:
        """Keep the public settings from the original Simulation API available."""
        self.focus_position = self.config.focus_position
        self.print_middleman = self.config.print_middleman
        self.width = self.config.width
        self.height = self.config.height
        self.speed_factor = self.config.speed_factor
        self.print_agent_actions = self.config.print_agent_actions
        self.experimental_pyactr_performance_boost = (
            self.config.experimental_pyactr_performance_boost
        )
        self.los = self.config.los
        self.stepper = self.config.stepper
        self.human_agent_enabled = self.config.human_agent_enabled
        self.human_agent_name = self.config.human_agent_name
        self.environment_mode = self.config.environment_mode
        self.virtual_level = self.config.virtual_level
        self.agent_type_config = {
            name: value.to_dict()
            for name, value in self.config.agent_type_config.items()
        }

    @contextlib.contextmanager
    def suppress_stdout(self):
        """Suppress optional pyactr prints without reopening os.devnull per event."""
        old_stdout = sys.stdout
        sys.stdout = self._devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout
