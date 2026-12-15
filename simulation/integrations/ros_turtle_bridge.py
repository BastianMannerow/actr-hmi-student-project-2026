"""Optional ROS 2 bridge for physical TurtleBot/iRobot Create robots."""

from __future__ import annotations

import math
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Callable


class RosUnavailableError(RuntimeError):
    pass


# Grid directions expressed as robot yaw in the lab frame (counter-clockwise
# positive, as in ROS): "up" on the GUI grid is 0 rad when the robot starts
# facing up, like the TurtleBots in Johannes' lab setup.
_GRID_YAW: dict[tuple[int, int], float] = {
    (-1, 0): 0.0,
    (0, -1): math.pi / 2,
    (1, 0): math.pi,
    (0, 1): -math.pi / 2,
}
_HEADING_YAW: dict[str, float] = {
    "up": 0.0,
    "left": math.pi / 2,
    "down": math.pi,
    "right": -math.pi / 2,
}


@dataclass(slots=True)
class _RobotChannel:
    agent: Any
    namespace: str
    publisher: Any | None = None
    drive_client: Any | None = None
    rotate_client: Any | None = None
    heading: float = 0.0
    busy: bool = False
    bumped: bool = False
    current_goal: Any | None = None
    phase: str = "idle"
    phase_started: float = 0.0
    last_command: str = ""
    moves_completed: int = 0
    moves_failed: int = 0
    bumps: int = 0
    last_error: str = ""
    odom_xy: tuple[float, float] | None = None
    odom_yaw: float | None = None
    odom_yaw_origin: float | None = None
    last_odom_time: float = 0.0
    last_motion_seconds: float = 0.0
    last_drive_sign: float = 1.0


def robot_status_from_channel(name: str, channel: _RobotChannel) -> dict[str, Any]:
    """Serializable status used by the Real Life panel and history export."""
    now = time.monotonic()
    return {
        "agent": name,
        "namespace": channel.namespace,
        "phase": channel.phase,
        "phase_seconds": max(0.0, now - channel.phase_started) if channel.phase_started else 0.0,
        "busy": channel.busy,
        "last_command": channel.last_command,
        "heading_deg": math.degrees(channel.heading),
        "odom_xy": channel.odom_xy,
        "moves_completed": channel.moves_completed,
        "moves_failed": channel.moves_failed,
        "bumps": channel.bumps,
        "last_error": channel.last_error,
        "last_motion_seconds": channel.last_motion_seconds,
        "odom_age_s": (now - channel.last_odom_time) if channel.last_odom_time else None,
    }


class RosTurtleBridge:
    """Map ACT-R grid commands to the repository's ROS action interface.

    ``irobot_actions`` uses ``DriveDistance`` and ``RotateAngle`` plus
    ``HazardDetectionVector`` and odometry. ``cmd_vel`` is retained as a
    portable alternative for other TurtleBot ROS 2 setups.
    """

    def __init__(
        self,
        *,
        agents: list[Any],
        config: Any,
        on_motion_finished: Callable[[str, bool, bool], None],
        on_bump: Callable[[str], None] | None = None,
        on_error: Callable[[str, str], None] | None = None,
        enable_camera: bool = False,
    ) -> None:
        self.agents = agents
        self.enable_camera = bool(enable_camera)
        self._camera_frames: dict[str, tuple[float, list[Any]]] = {}
        self.config = config
        # Callbacks are invoked from worker threads. The environment forwards
        # them to the GUI/simulation thread; never touch Qt objects here.
        self.on_motion_finished = on_motion_finished
        self.on_bump = on_bump or (lambda _agent_name: None)
        self.on_error = on_error or (lambda _agent_name, _message: None)
        self._channels: dict[str, _RobotChannel] = {}
        self._node = None
        self._executor = None
        self._spin_thread: threading.Thread | None = None
        self._owns_context = False
        self._lock = threading.RLock()
        self._rclpy = None
        self._Twist = None
        self._DriveDistance = None
        self._RotateAngle = None
        self._GoalStatus = None
        self._motion_executor = ThreadPoolExecutor(
            max_workers=max(1, len(agents)),
            thread_name_prefix="actr-ros-move",
        )
        self._last_odom_update: dict[str, float] = {}

    def start(self) -> None:
        """Initialize ROS 2 resources and clean up partial startup on failure."""
        try:
            try:
                import rclpy
                from nav_msgs.msg import Odometry
            except ImportError as exc:
                raise RosUnavailableError(
                    "ROS Real-life requires ROS 2 with rclpy and nav_msgs in the active Python environment."
                ) from exc

            self._rclpy = rclpy
            network = self.config.network_environment() if hasattr(self.config, "network_environment") else {}
            if not rclpy.ok():
                # Same ROS_DOMAIN_ID / discovery server as the TurtleBots;
                # must be in place before the DDS participant is created.
                os.environ.update(network)
                rclpy.init(args=None)
                self._owns_context = True
            self._node = rclpy.create_node(self._sanitize(self.config.node_name_prefix))

            if self.config.interface_mode == "irobot_actions":
                self._prepare_action_interface()
            else:
                self._prepare_cmd_vel_interface()

            for index, agent in enumerate(self.agents, start=1):
                name = str(getattr(agent, "name", f"agent_{index}"))
                namespace = self._namespace_for(index, name)
                channel = _RobotChannel(
                    agent=agent,
                    namespace=namespace,
                    heading=_HEADING_YAW.get(str(getattr(self.config, "initial_heading", "up")), 0.0),
                )
                self._channels[name] = channel
                if self.config.interface_mode == "irobot_actions":
                    self._configure_action_channel(channel)
                else:
                    self._configure_cmd_vel_channel(channel)
                self._node.create_subscription(
                    Odometry,
                    self._join_topic(namespace, self.config.odom_topic),
                    self._odom_callback(name),
                    10,
                )
                if self.enable_camera:
                    self._subscribe_camera(name, namespace)

            from rclpy.executors import MultiThreadedExecutor

            self._executor = MultiThreadedExecutor(
                num_threads=min(8, max(2, len(self.agents) + 1))
            )
            self._executor.add_node(self._node)
            self._spin_thread = threading.Thread(
                target=self._executor.spin,
                name="actr-ros-spin",
                daemon=True,
            )
            self._spin_thread.start()
        except BaseException:
            self.close()
            raise

    def _prepare_action_interface(self) -> None:
        try:
            from action_msgs.msg import GoalStatus
            from irobot_create_msgs.action import DriveDistance, RotateAngle
            from irobot_create_msgs.msg import HazardDetectionVector
            from rclpy.action import ActionClient
            from rclpy.qos import qos_profile_sensor_data
        except ImportError as exc:
            raise RosUnavailableError(
                "The repository-compatible ROS mode requires irobot_create_msgs and action_msgs."
            ) from exc
        self._DriveDistance = DriveDistance
        self._RotateAngle = RotateAngle
        self._GoalStatus = GoalStatus
        self._ActionClient = ActionClient
        self._HazardDetectionVector = HazardDetectionVector
        self._sensor_qos = qos_profile_sensor_data

    def _prepare_cmd_vel_interface(self) -> None:
        try:
            from geometry_msgs.msg import Twist
        except ImportError as exc:
            raise RosUnavailableError("Generic cmd_vel mode requires geometry_msgs.") from exc
        self._Twist = Twist

    def _configure_action_channel(self, channel: _RobotChannel) -> None:
        assert self._node is not None
        channel.drive_client = self._ActionClient(
            self._node,
            self._DriveDistance,
            self._join_topic(channel.namespace, self.config.drive_action_topic),
        )
        channel.rotate_client = self._ActionClient(
            self._node,
            self._RotateAngle,
            self._join_topic(channel.namespace, self.config.rotate_action_topic),
        )
        self._node.create_subscription(
            self._HazardDetectionVector,
            self._join_topic(channel.namespace, self.config.bumper_topic),
            self._hazard_callback(str(getattr(channel.agent, "name", ""))),
            self._sensor_qos,
        )

    def _configure_cmd_vel_channel(self, channel: _RobotChannel) -> None:
        assert self._node is not None and self._Twist is not None
        channel.publisher = self._node.create_publisher(
            self._Twist,
            self._join_topic(channel.namespace, self.config.cmd_vel_topic),
            10,
        )
        self._create_generic_bumper_subscription(
            str(getattr(channel.agent, "name", "")), channel.namespace
        )

    # ------------------------------------------------------------------
    # Camera colour detection (3D arena)
    # ------------------------------------------------------------------
    def _subscribe_camera(self, agent_name: str, namespace: str) -> None:
        """Subscribe to the robot camera and run colour-marker detection.

        Uses ``sensor_msgs/Image`` (rgb8/bgr8/rgba8/bgra8) with a best-effort
        sensor QoS. Detection runs in the ROS callback thread; only the
        resulting detections are shared, guarded by the bridge lock.
        """
        try:
            from rclpy.qos import qos_profile_sensor_data
            from sensor_msgs.msg import Image
        except ImportError as exc:
            self.on_error(agent_name, f"Camera disabled: {exc}")
            return
        from simulation.integrations.camera_color_detection import (
            CameraModel,
            detect_colour_markers,
            image_message_to_rgb,
        )

        camera = CameraModel(
            horizontal_fov_deg=float(getattr(self.config, "camera_hfov_deg", 69.0)),
            marker_height_m=float(getattr(self.config, "marker_height_m", 0.10)),
        )
        last_processed = {"time": 0.0}

        def callback(message: Any) -> None:
            now = time.monotonic()
            if now - last_processed["time"] < 0.1:  # at most 10 Hz
                return
            last_processed["time"] = now
            rgb = image_message_to_rgb(message)
            if rgb is None:
                return
            if rgb.shape[1] > 640:  # keep detection cheap on large frames
                factor = int(math.ceil(rgb.shape[1] / 640))
                rgb = rgb[::factor, ::factor]
            detections = detect_colour_markers(rgb, camera)
            with self._lock:
                self._camera_frames[agent_name] = (now, detections)

        self._node.create_subscription(
            Image,
            self._join_topic(namespace, str(getattr(self.config, "camera_topic", "oakd/rgb/preview/image_raw"))),
            callback,
            qos_profile_sensor_data,
        )

    def camera_detections(self, agent: Any) -> list[Any] | None:
        """Latest detections, or ``None`` if no fresh frame is available."""
        if not self.enable_camera:
            return None
        with self._lock:
            frame = self._camera_frames.get(str(getattr(agent, "name", "")))
        if frame is None:
            return None
        stamp, detections = frame
        if time.monotonic() - stamp > float(getattr(self.config, "camera_max_age_s", 1.0)):
            return None
        return list(detections)

    def move_primitive(self, agent: Any, rotation: float, distance: float) -> bool:
        """Rotate by ``rotation`` rad, then drive ``distance`` m (3D arena)."""
        name = str(getattr(agent, "name", ""))
        with self._lock:
            channel = self._channels.get(name)
            if channel is None or channel.busy:
                return False
            channel.busy = True
            channel.bumped = False
        try:
            self._motion_executor.submit(self._execute_primitive, channel, rotation, distance)
        except RuntimeError:
            with self._lock:
                channel.busy = False
            return False
        return True

    def _execute_primitive(self, channel: _RobotChannel, rotation: float, distance: float) -> None:
        success = False
        bumped = False
        started = time.monotonic()
        name = str(getattr(channel.agent, "name", ""))
        start_xy = channel.odom_xy
        try:
            success = True
            if abs(rotation) > 0.01:
                self._set_phase(channel, "rotating", f"rotate {math.degrees(rotation):+.0f}°")
                success = self._rotate(channel, rotation)
                channel.heading = self._normalize_angle(channel.heading + rotation)
            if success and abs(distance) > 1e-3:
                self._set_phase(channel, "driving", f"drive {distance:+.2f} m")
                drive_started = time.monotonic()
                success = self._drive(channel, distance)
                bumped = channel.bumped
                if bumped and getattr(self.config, "return_on_bump", True):
                    success = False
                    self._return_after_bump(channel, start_xy, time.monotonic() - drive_started)
            settle = float(getattr(self.config, "settle_time_s", 0.0) or 0.0)
            if success and settle > 0:
                self._set_phase(channel, "settling")
                time.sleep(settle)
        except Exception as exc:
            success = False
            with self._lock:
                channel.last_error = f"{type(exc).__name__}: {exc}"
            self.on_error(name, f"{type(exc).__name__}: {exc}")
        finally:
            try:
                self._publish_stop(channel)
            except Exception:
                pass
            with self._lock:
                channel.busy = False
                channel.current_goal = None
                channel.bumped = False
                channel.last_motion_seconds = time.monotonic() - started
                channel.moves_completed += 1 if success else 0
                channel.moves_failed += 0 if success else 1
                channel.bumps += 1 if bumped else 0
                channel.phase = "idle" if not channel.last_error else "error"
                channel.phase_started = time.monotonic()
            self.on_motion_finished(name, success, bumped)

    def move_grid(self, agent: Any, dr: int, dc: int) -> bool:
        name = str(getattr(agent, "name", ""))
        with self._lock:
            channel = self._channels.get(name)
            if channel is None or channel.busy:
                return False
            channel.busy = True
            channel.bumped = False
        try:
            self._motion_executor.submit(self._execute_grid_move, channel, dr, dc)
        except RuntimeError:
            with self._lock:
                channel.busy = False
            return False
        return True

    def _set_phase(self, channel: _RobotChannel, phase: str, command: str = "") -> None:
        with self._lock:
            channel.phase = phase
            channel.phase_started = time.monotonic()
            if command:
                channel.last_command = command

    def status_snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                robot_status_from_channel(name, channel)
                for name, channel in self._channels.items()
            ]

    def _current_heading(self, channel: _RobotChannel) -> float:
        """Heading in the grid frame, corrected by odometry when available."""
        with self._lock:
            if channel.odom_yaw is not None and channel.odom_yaw_origin is not None:
                initial = _HEADING_YAW.get(str(getattr(self.config, "initial_heading", "up")), 0.0)
                return self._normalize_angle(initial + channel.odom_yaw - channel.odom_yaw_origin)
            return channel.heading

    def _execute_grid_move(self, channel: _RobotChannel, dr: int, dc: int) -> None:
        """Rotate, drive one cell and (optionally) rotate back.

        With ``turn_strategy == "face_forward"`` the robot always returns to
        its start heading after a sideways move, exactly like Johannes'
        controller (left = rotate +90°, drive, rotate -90°). On a bumper hit
        the robot reverses to the cell it started from before the failure is
        reported, so the shadow grid and the physical robot stay aligned.
        """
        success = False
        bumped = False
        started = time.monotonic()
        name = str(getattr(channel.agent, "name", ""))
        start_xy = channel.odom_xy
        try:
            target_heading = _GRID_YAW[(dr, dc)]
            start_heading = self._current_heading(channel)
            angle = self._normalize_angle(target_heading - start_heading)
            if abs(angle) > 0.02:
                self._set_phase(channel, "rotating", f"rotate {math.degrees(angle):+.0f}°")
                if not self._rotate(channel, angle):
                    bumped = channel.bumped
                    return
                channel.heading = target_heading
            self._set_phase(channel, "driving", f"drive {self.config.cell_size_m:.2f} m")
            drive_started = time.monotonic()
            success = self._drive(channel, self.config.cell_size_m)
            bumped = channel.bumped
            if bumped and getattr(self.config, "return_on_bump", True):
                success = False
                self._return_after_bump(channel, start_xy, time.monotonic() - drive_started)
            if (
                getattr(self.config, "turn_strategy", "face_forward") == "face_forward"
                and abs(angle) > 0.02
            ):
                channel.bumped = False
                self._set_phase(channel, "rotating back", f"rotate {math.degrees(-angle):+.0f}°")
                if self._rotate(channel, -angle):
                    channel.heading = self._normalize_angle(target_heading - angle)
            settle = float(getattr(self.config, "settle_time_s", 0.0) or 0.0)
            if settle > 0:
                self._set_phase(channel, "settling")
                time.sleep(settle)
        except Exception as exc:
            success = False
            with self._lock:
                channel.last_error = f"{type(exc).__name__}: {exc}"
            self.on_error(name, f"{type(exc).__name__}: {exc}")
        finally:
            try:
                self._publish_stop(channel)
            except Exception:
                pass
            with self._lock:
                channel.busy = False
                channel.current_goal = None
                channel.bumped = False
                channel.last_motion_seconds = time.monotonic() - started
                if success:
                    channel.moves_completed += 1
                else:
                    channel.moves_failed += 1
                if bumped:
                    channel.bumps += 1
                channel.phase = "idle" if not channel.last_error else "error"
                channel.phase_started = time.monotonic()
            self.on_motion_finished(name, success, bumped)

    def _return_after_bump(
        self,
        channel: _RobotChannel,
        start_xy: tuple[float, float] | None,
        drive_seconds: float,
    ) -> None:
        """Reverse to the start cell after a bumper hit (Johannes' recovery)."""
        travelled = None
        current = channel.odom_xy
        if start_xy is not None and current is not None:
            travelled = math.hypot(current[0] - start_xy[0], current[1] - start_xy[1])
        if travelled is None:
            travelled = min(
                self.config.cell_size_m,
                max(0.0, drive_seconds) * self.config.linear_speed,
            )
        if travelled < 0.01:
            return
        channel.bumped = False
        direction = -1.0 if channel.last_drive_sign >= 0 else 1.0
        self._set_phase(channel, "returning", f"reverse {travelled:.2f} m")
        self._drive(channel, direction * travelled)

    def _rotate(self, channel: _RobotChannel, angle: float) -> bool:
        if self.config.interface_mode == "irobot_actions":
            return self._action_rotate(channel, angle)
        self._publish_for(
            channel,
            linear=0.0,
            angular=math.copysign(self.config.angular_speed, angle),
            duration=min(self.config.command_timeout_s, abs(angle) / self.config.angular_speed),
        )
        return not channel.bumped

    def _drive(self, channel: _RobotChannel, distance: float) -> bool:
        if channel.phase != "returning":
            channel.last_drive_sign = 1.0 if distance >= 0 else -1.0
        if self.config.interface_mode == "irobot_actions":
            return self._action_drive(channel, distance)
        self._publish_for(
            channel,
            linear=math.copysign(self.config.linear_speed, distance),
            angular=0.0,
            duration=min(self.config.command_timeout_s, abs(distance) / self.config.linear_speed),
        )
        return not channel.bumped

    def _action_rotate(self, channel: _RobotChannel, angle: float) -> bool:
        goal = self._RotateAngle.Goal()
        goal.angle = float(angle)
        goal.max_rotation_speed = float(self.config.angular_speed)
        return self._execute_action(channel, channel.rotate_client, goal)

    def _action_drive(self, channel: _RobotChannel, distance: float) -> bool:
        goal = self._DriveDistance.Goal()
        goal.distance = float(distance)
        goal.max_translation_speed = float(self.config.linear_speed)
        return self._execute_action(channel, channel.drive_client, goal)

    def _execute_action(self, channel: _RobotChannel, client: Any, goal: Any) -> bool:
        if client is None or not client.wait_for_server(timeout_sec=self.config.command_timeout_s):
            raise TimeoutError(f"ROS action server unavailable in namespace {channel.namespace}.")
        accepted_event = threading.Event()
        result_event = threading.Event()
        outcome: dict[str, Any] = {"accepted": False, "status": None}

        def goal_response(future: Any) -> None:
            try:
                handle = future.result()
                outcome["accepted"] = bool(handle.accepted)
                channel.current_goal = handle
                accepted_event.set()
                if not handle.accepted:
                    result_event.set()
                    return
                handle.get_result_async().add_done_callback(result_callback)
            except Exception as exc:
                outcome["error"] = exc
                accepted_event.set()
                result_event.set()

        def result_callback(future: Any) -> None:
            try:
                outcome["status"] = future.result().status
            except Exception as exc:
                outcome["error"] = exc
            finally:
                result_event.set()

        client.send_goal_async(goal).add_done_callback(goal_response)
        if not accepted_event.wait(self.config.command_timeout_s):
            raise TimeoutError("ROS action goal was not accepted before the timeout.")
        if not outcome.get("accepted"):
            return False
        if not result_event.wait(self.config.command_timeout_s):
            handle = channel.current_goal
            if handle is not None:
                try:
                    handle.cancel_goal_async()
                except Exception:
                    pass
            raise TimeoutError("ROS action did not finish before the timeout.")
        if channel.bumped:
            return False
        if outcome.get("error") is not None:
            raise outcome["error"]
        return outcome.get("status") == self._GoalStatus.STATUS_SUCCEEDED

    def cancel_all(self) -> None:
        """Emergency stop: cancel running goals and publish zero velocity."""
        with self._lock:
            channels = list(self._channels.values())
        for channel in channels:
            handle = channel.current_goal
            if handle is not None:
                try:
                    handle.cancel_goal_async()
                except Exception:
                    pass
            try:
                self._publish_stop(channel)
            except Exception:
                pass

    def _hazard_callback(self, agent_name: str):
        def callback(message: Any) -> None:
            for detection in getattr(message, "detections", []):
                frame_id = str(getattr(getattr(detection, "header", None), "frame_id", ""))
                hazard_type = getattr(detection, "type", None)
                if hazard_type == 1 or "bump" in frame_id.casefold():
                    self._mark_bump(agent_name)
                    break

        return callback

    def _create_generic_bumper_subscription(self, agent_name: str, namespace: str) -> None:
        if self._node is None:
            return
        message_type = None
        for module_name, class_name in (
            ("kobuki_ros_interfaces.msg", "BumperEvent"),
            ("kobuki_msgs.msg", "BumperEvent"),
            ("std_msgs.msg", "Bool"),
        ):
            try:
                module = __import__(module_name, fromlist=[class_name])
                message_type = getattr(module, class_name)
                break
            except (ImportError, AttributeError):
                continue
        if message_type is None:
            return

        def callback(message: Any) -> None:
            pressed = getattr(message, "state", getattr(message, "data", True))
            if bool(pressed):
                self._mark_bump(agent_name)

        self._node.create_subscription(
            message_type,
            self._join_topic(namespace, self.config.bumper_topic),
            callback,
            10,
        )

    def _mark_bump(self, agent_name: str) -> None:
        """Abort the running goal; the move thread reports the bump when done."""
        with self._lock:
            channel = self._channels.get(agent_name)
            if channel is None or not channel.busy or channel.phase == "returning":
                return
            channel.bumped = True
            handle = channel.current_goal
            if handle is not None:
                try:
                    handle.cancel_goal_async()
                except Exception:
                    pass

    def _odom_callback(self, agent_name: str):
        def callback(message: Any) -> None:
            now = time.monotonic()
            previous = self._last_odom_update.get(agent_name, 0.0)
            if now - previous < 0.05:
                return
            self._last_odom_update[agent_name] = now
            orientation = message.pose.pose.orientation
            position = message.pose.pose.position
            siny = 2.0 * (orientation.w * orientation.z + orientation.x * orientation.y)
            cosy = 1.0 - 2.0 * (orientation.y * orientation.y + orientation.z * orientation.z)
            yaw = math.atan2(siny, cosy)
            with self._lock:
                channel = self._channels.get(agent_name)
                if channel is not None:
                    if channel.odom_yaw_origin is None:
                        channel.odom_yaw_origin = yaw
                    channel.odom_yaw = yaw
                    channel.odom_xy = (float(position.x), float(position.y))
                    channel.last_odom_time = now

        return callback

    def _publish_for(
        self,
        channel: _RobotChannel,
        *,
        linear: float,
        angular: float,
        duration: float,
    ) -> None:
        if self._Twist is None or channel.publisher is None:
            raise RosUnavailableError("The cmd_vel interface has not been initialized.")
        deadline = time.monotonic() + max(0.0, duration)
        while time.monotonic() < deadline and not channel.bumped:
            message = self._Twist()
            message.linear.x = float(linear)
            message.angular.z = float(angular)
            channel.publisher.publish(message)
            time.sleep(0.05)
        self._publish_stop(channel)

    def _publish_stop(self, channel: _RobotChannel) -> None:
        if self._Twist is not None and channel.publisher is not None:
            channel.publisher.publish(self._Twist())

    def close(self) -> None:
        self._motion_executor.shutdown(wait=False, cancel_futures=True)
        with self._lock:
            channels = list(self._channels.values())
        for channel in channels:
            try:
                self._publish_stop(channel)
            except Exception:
                pass
            if channel.current_goal is not None:
                try:
                    channel.current_goal.cancel_goal_async()
                except Exception:
                    pass
        if self._executor is not None:
            try:
                self._executor.shutdown(timeout_sec=1.0)
            except Exception:
                pass
        if self._node is not None:
            try:
                self._node.destroy_node()
            except Exception:
                pass
        if self._owns_context and self._rclpy is not None:
            try:
                self._rclpy.shutdown()
            except Exception:
                pass
        self._channels.clear()

    def _namespace_for(self, index: int, agent_name: str) -> str:
        template = str(self.config.namespace)
        try:
            rendered = template.format(index=index, agent=self._sanitize(agent_name))
        except (KeyError, ValueError):
            rendered = template
        if len(self.agents) > 1 and "{" not in template and rendered.rstrip("/").split("/")[-1] not in {f"tb{index}", self._sanitize(agent_name)}:
            rendered = self._join_topic(rendered, f"tb{index}")
        return self._normalize_namespace(rendered)

    @staticmethod
    def _normalize_namespace(value: str) -> str:
        normalized = "/" + value.strip().strip("/")
        return "" if normalized == "/" else normalized

    @staticmethod
    def _join_topic(namespace: str, topic: str) -> str:
        return "/" + "/".join(part for part in (namespace.strip("/"), topic.strip("/")) if part)

    @staticmethod
    def _sanitize(value: str) -> str:
        normalized = re.sub(r"[^A-Za-z0-9_]", "_", value.strip())
        if not normalized:
            return "agent"
        if normalized[0].isdigit():
            normalized = "n_" + normalized
        return normalized.lower()

    @staticmethod
    def _normalize_angle(value: float) -> float:
        return (value + math.pi) % (2 * math.pi) - math.pi


class SimulatedTurtleBridge:
    """Dry-run stand-in for :class:`RosTurtleBridge` without ROS.

    It reproduces the timing of the real robots (rotation at the configured
    angular speed, driving at the configured linear speed, optional turn-back
    and settle time) in worker threads. This makes the Real Life Simulation
    pacing, pause/resume and the robot panel testable on any computer.
    """

    def __init__(
        self,
        *,
        agents: list[Any],
        config: Any,
        on_motion_finished: Callable[[str, bool, bool], None],
        on_bump: Callable[[str], None] | None = None,
        on_error: Callable[[str, str], None] | None = None,
        time_scale: float = 1.0,
        enable_camera: bool = False,
    ) -> None:
        self.agents = agents
        self.config = config
        self.on_motion_finished = on_motion_finished
        self.on_error = on_error or (lambda _agent_name, _message: None)
        self.time_scale = max(0.0, float(time_scale))
        self._lock = threading.RLock()
        self._closed = threading.Event()
        self._channels: dict[str, _RobotChannel] = {}
        for index, agent in enumerate(agents, start=1):
            name = str(getattr(agent, "name", f"agent_{index}"))
            self._channels[name] = _RobotChannel(
                agent=agent,
                namespace=f"(dry run) tb{index}",
                heading=_HEADING_YAW.get(str(getattr(config, "initial_heading", "up")), 0.0),
            )
        self._executor = ThreadPoolExecutor(
            max_workers=max(1, len(agents)), thread_name_prefix="actr-dryrun-move"
        )

    def start(self) -> None:
        return None

    def status_snapshot(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                robot_status_from_channel(name, channel)
                for name, channel in self._channels.items()
            ]

    def move_grid(self, agent: Any, dr: int, dc: int) -> bool:
        name = str(getattr(agent, "name", ""))
        with self._lock:
            channel = self._channels.get(name)
            if channel is None or channel.busy or self._closed.is_set():
                return False
            channel.busy = True
        try:
            self._executor.submit(self._run, channel, dr, dc)
        except RuntimeError:
            with self._lock:
                channel.busy = False
            return False
        return True

    def _phase(self, channel: _RobotChannel, phase: str, command: str, seconds: float) -> bool:
        with self._lock:
            channel.phase = phase
            channel.phase_started = time.monotonic()
            channel.last_command = command
        return not self._closed.wait(max(0.0, seconds) * self.time_scale)

    def _run(self, channel: _RobotChannel, dr: int, dc: int) -> None:
        name = str(getattr(channel.agent, "name", ""))
        started = time.monotonic()
        success = False
        try:
            target = _GRID_YAW[(dr, dc)]
            angle = RosTurtleBridge._normalize_angle(target - channel.heading)
            ok = True
            if abs(angle) > 0.02:
                ok = self._phase(
                    channel, "rotating", f"rotate {math.degrees(angle):+.0f}°",
                    abs(angle) / self.config.angular_speed,
                )
                channel.heading = target
            ok = ok and self._phase(
                channel, "driving", f"drive {self.config.cell_size_m:.2f} m",
                self.config.cell_size_m / self.config.linear_speed,
            )
            if ok and abs(angle) > 0.02 and getattr(self.config, "turn_strategy", "face_forward") == "face_forward":
                ok = self._phase(
                    channel, "rotating back", f"rotate {math.degrees(-angle):+.0f}°",
                    abs(angle) / self.config.angular_speed,
                )
                channel.heading = RosTurtleBridge._normalize_angle(target - angle)
            settle = float(getattr(self.config, "settle_time_s", 0.0) or 0.0)
            if ok and settle > 0:
                ok = self._phase(channel, "settling", "", settle)
            success = ok
        except Exception as exc:  # pragma: no cover - defensive
            self.on_error(name, f"{type(exc).__name__}: {exc}")
        finally:
            with self._lock:
                channel.busy = False
                channel.phase = "idle"
                channel.phase_started = time.monotonic()
                channel.last_motion_seconds = time.monotonic() - started
                if success:
                    channel.moves_completed += 1
                else:
                    channel.moves_failed += 1
            if not self._closed.is_set():
                self.on_motion_finished(name, success, False)

    def move_primitive(self, agent: Any, rotation: float, distance: float) -> bool:
        name = str(getattr(agent, "name", ""))
        with self._lock:
            channel = self._channels.get(name)
            if channel is None or channel.busy or self._closed.is_set():
                return False
            channel.busy = True
        try:
            self._executor.submit(self._run_primitive, channel, rotation, distance)
        except RuntimeError:
            with self._lock:
                channel.busy = False
            return False
        return True

    def _run_primitive(self, channel: _RobotChannel, rotation: float, distance: float) -> None:
        name = str(getattr(channel.agent, "name", ""))
        started = time.monotonic()
        ok = True
        try:
            if abs(rotation) > 0.01:
                ok = self._phase(channel, "rotating", f"rotate {math.degrees(rotation):+.0f}°",
                                 abs(rotation) / self.config.angular_speed)
                channel.heading = RosTurtleBridge._normalize_angle(channel.heading + rotation)
            if ok and abs(distance) > 1e-3:
                ok = self._phase(channel, "driving", f"drive {distance:+.2f} m",
                                 abs(distance) / self.config.linear_speed)
            settle = float(getattr(self.config, "settle_time_s", 0.0) or 0.0)
            if ok and settle > 0:
                ok = self._phase(channel, "settling", "", settle)
        finally:
            with self._lock:
                channel.busy = False
                channel.phase = "idle"
                channel.phase_started = time.monotonic()
                channel.last_motion_seconds = time.monotonic() - started
                channel.moves_completed += 1 if ok else 0
                channel.moves_failed += 0 if ok else 1
            if not self._closed.is_set():
                self.on_motion_finished(name, ok, False)

    def camera_detections(self, _agent: Any) -> None:
        return None  # dry run: the twin geometry provides perception

    def cancel_all(self) -> None:
        return None

    def close(self) -> None:
        self._closed.set()
        self._executor.shutdown(wait=False, cancel_futures=True)
