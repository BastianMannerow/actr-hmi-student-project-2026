"""Typed configuration for interactive and multi-run ACT-R simulations."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


SPEED_PRESETS: tuple[tuple[str, float], ...] = (
    ("1/4 Realtime", 25.0),
    ("1/2 Realtime", 50.0),
    ("Realtime", 100.0),
    ("2x Realtime", 200.0),
    ("ASAP", -1.0),
)

ENVIRONMENT_MODES: tuple[tuple[str, str], ...] = (
    ("Digital Simulation", "virtual"),
    ("Real Life Simulation (ROS 2 TurtleBots)", "ros"),
)

VIRTUAL_LEVELS: tuple[tuple[str, str], ...] = (
    ("Turtle Simulation (random)", "turtle_simulation"),
    ("Custom Grid (Level Editor)", "custom_grid"),
    ("3D Arena (agents only, free navigation)", "space3d"),
)

#: Levels without a cell grid; the Level Editor is disabled for them.
GRIDLESS_LEVELS = frozenset({"space3d"})

# Real-life runs must never let cognition outpace the physical robots.  Faster
# presets are clamped to this value while the ROS backend is active.
REAL_LIFE_MAX_SPEED_FACTOR = 100.0

# Increment when defaults change in a way that must override persisted values.
SETTINGS_SCHEMA_VERSION = 2

ROBOT_HEADINGS: tuple[tuple[str, str], ...] = (
    ("Up / north (Johannes lab setup)", "up"),
    ("Right / east", "right"),
    ("Down / south", "down"),
    ("Left / west", "left"),
)

TURN_STRATEGIES: tuple[tuple[str, str], ...] = (
    ("Turn, drive, turn back to start heading (Johannes)", "face_forward"),
    ("Keep the new heading (fewer rotations)", "keep_heading"),
)



@dataclass(slots=True)
class AgentTypeConfig:
    count: int = 1
    print_agent_actions: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "AgentTypeConfig":
        payload = payload or {}
        return cls(
            count=max(0, int(payload.get("count", 1))),
            print_agent_actions=bool(payload.get("print_agent_actions", True)),
        )


@dataclass(slots=True)
class RosConfig:
    """ROS 2 connection and discrete TurtleBot movement parameters."""

    interface_mode: str = "irobot_actions"
    namespace: str = "/tb{index}"
    cmd_vel_topic: str = "cmd_vel"
    drive_action_topic: str = "drive_distance"
    rotate_action_topic: str = "rotate_angle"
    odom_topic: str = "odom"
    bumper_topic: str = "hazard_detection"
    node_name_prefix: str = "actr_turtle_bridge"
    linear_speed: float = 0.20
    angular_speed: float = 0.65
    cell_size_m: float = 0.30
    command_timeout_s: float = 12.0
    initial_heading: str = "up"
    turn_strategy: str = "face_forward"
    return_on_bump: bool = True
    dry_run: bool = False
    settle_time_s: float = 0.25
    camera_topic: str = "oakd/rgb/preview/image_raw"
    camera_hfov_deg: float = 69.0
    marker_height_m: float = 0.10
    camera_max_age_s: float = 1.0
    # Network (Johannes' TurtleBot 4 setup: ROS 2 Jazzy, Fast DDS discovery
    # server on the robot's RPi4, same ROS_DOMAIN_ID on PC and robot).
    # Empty / -1 means "keep what the sourced shell already exported".
    domain_id: int = -1
    discovery_server: str = ""
    super_client: bool = True
    rmw_implementation: str = ""

    def validate(self) -> None:
        if not -1 <= int(self.domain_id) <= 232:
            raise ValueError("ROS_DOMAIN_ID must be between 0 and 232 (or -1 to keep the shell value).")
        if self.discovery_server.strip() and " " in self.discovery_server.strip():
            raise ValueError("Discovery server must look like 192.168.0.10:11811 (no spaces).")
        if self.interface_mode not in {"irobot_actions", "cmd_vel"}:
            raise ValueError("Unknown ROS control interface.")
        if self.initial_heading not in {value for _, value in ROBOT_HEADINGS}:
            raise ValueError("Unknown initial robot heading.")
        if self.turn_strategy not in {value for _, value in TURN_STRATEGIES}:
            raise ValueError("Unknown robot turn strategy.")
        if self.settle_time_s < 0:
            raise ValueError("Robot settle time cannot be negative.")
        if self.linear_speed <= 0 or self.angular_speed <= 0:
            raise ValueError("ROS linear and angular speed must be greater than zero.")
        if self.cell_size_m <= 0:
            raise ValueError("ROS grid cell size must be greater than zero.")
        if self.command_timeout_s <= 0:
            raise ValueError("ROS command timeout must be greater than zero.")
        if not self.node_name_prefix.strip():
            raise ValueError("ROS node name prefix cannot be empty.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "RosConfig":
        payload = payload or {}
        interface_mode = str(payload.get("interface_mode", "irobot_actions"))
        if interface_mode not in {"irobot_actions", "cmd_vel"}:
            interface_mode = "irobot_actions"
        return cls(
            interface_mode=interface_mode,
            namespace=str(payload.get("namespace", "/tb{index}")).strip() or "/tb{index}",
            cmd_vel_topic=str(payload.get("cmd_vel_topic", "cmd_vel")).strip() or "cmd_vel",
            drive_action_topic=str(payload.get("drive_action_topic", "drive_distance")).strip() or "drive_distance",
            rotate_action_topic=str(payload.get("rotate_action_topic", "rotate_angle")).strip() or "rotate_angle",
            odom_topic=str(payload.get("odom_topic", "odom")).strip() or "odom",
            bumper_topic=str(payload.get("bumper_topic", "hazard_detection")).strip() or "hazard_detection",
            node_name_prefix=str(payload.get("node_name_prefix", "actr_turtle_bridge")).strip() or "actr_turtle_bridge",
            linear_speed=max(0.001, float(payload.get("linear_speed", 0.20))),
            angular_speed=max(0.001, float(payload.get("angular_speed", 0.65))),
            cell_size_m=max(0.001, float(payload.get("cell_size_m", 0.30))),
            command_timeout_s=max(0.1, float(payload.get("command_timeout_s", 12.0))),
            initial_heading=_choice(payload.get("initial_heading"), ROBOT_HEADINGS, "up"),
            turn_strategy=_choice(payload.get("turn_strategy"), TURN_STRATEGIES, "face_forward"),
            return_on_bump=bool(payload.get("return_on_bump", True)),
            dry_run=bool(payload.get("dry_run", False)),
            settle_time_s=max(0.0, float(payload.get("settle_time_s", 0.25))),
            camera_topic=str(payload.get("camera_topic", "oakd/rgb/preview/image_raw")).strip()
            or "oakd/rgb/preview/image_raw",
            camera_hfov_deg=min(170.0, max(10.0, float(payload.get("camera_hfov_deg", 69.0)))),
            marker_height_m=max(0.01, float(payload.get("marker_height_m", 0.10))),
            camera_max_age_s=max(0.05, float(payload.get("camera_max_age_s", 1.0))),
            domain_id=min(232, max(-1, int(payload.get("domain_id", -1)))),
            discovery_server=str(payload.get("discovery_server", "")).strip(),
            super_client=bool(payload.get("super_client", True)),
            rmw_implementation=str(payload.get("rmw_implementation", "")).strip(),
        )

    def network_environment(self) -> dict[str, str]:
        """Environment variables that must be set before ``rclpy.init``."""
        env: dict[str, str] = {}
        if int(self.domain_id) >= 0:
            env["ROS_DOMAIN_ID"] = str(int(self.domain_id))
        server = self.discovery_server.strip()
        if server:
            if ":" not in server.split(";")[-1]:
                server = f"{server}:11811"  # TurtleBot 4 default port
            env["ROS_DISCOVERY_SERVER"] = server
            # Discovery server mode is a Fast DDS feature.
            env["RMW_IMPLEMENTATION"] = self.rmw_implementation.strip() or "rmw_fastrtps_cpp"
            if self.super_client:
                env["ROS_SUPER_CLIENT"] = "True"
        elif self.rmw_implementation.strip():
            env["RMW_IMPLEMENTATION"] = self.rmw_implementation.strip()
        return env


def _choice(value: Any, options: tuple[tuple[str, str], ...], default: str) -> str:
    text = str(value) if value is not None else default
    return text if text in {item for _, item in options} else default


@dataclass(slots=True)
class SimulationConfig:
    focus_position: tuple[int, int] = (0, 2)
    print_middleman: bool = False
    speed_factor: float = 100.0
    print_agent_actions: bool = True
    experimental_pyactr_performance_boost: bool = True
    los: int = 3
    execution_mode: str = "single"
    environment_mode: str = "virtual"
    virtual_level: str = "turtle_simulation"
    ros: RosConfig = field(default_factory=RosConfig)
    human_agent_enabled: bool = False
    human_agent_name: str = "Human Player"
    custom_level: dict[str, Any] = field(default_factory=lambda: default_custom_level())
    agent_type_config: dict[str, AgentTypeConfig] = field(
        default_factory=lambda: {
            "CountingAgent": AgentTypeConfig(count=1, print_agent_actions=True),
            "Squirtle": AgentTypeConfig(count=1, print_agent_actions=True),
        }
    )

    @property
    def height(self) -> int:
        """Matrix height defined by the selected level builder or editor."""
        from simulation.world.level_builder import level_dimensions

        return level_dimensions(self.virtual_level, self.custom_level)[0]

    @property
    def width(self) -> int:
        """Matrix width defined by the selected level builder or editor."""
        from simulation.world.level_builder import level_dimensions

        return level_dimensions(self.virtual_level, self.custom_level)[1]

    @property
    def effective_speed_factor(self) -> float:
        """Speed actually used by the runtime (clamped for real robots)."""
        speed = float(self.speed_factor)
        if self.environment_mode == "ros" and (
            speed < 0 or speed > REAL_LIFE_MAX_SPEED_FACTOR
        ):
            return REAL_LIFE_MAX_SPEED_FACTOR
        return speed

    @property
    def stepper(self) -> bool:
        return self.execution_mode == "single"

    @property
    def speed_label(self) -> str:
        for label, value in SPEED_PRESETS:
            if float(self.speed_factor) == float(value):
                return label
        return f"{self.speed_factor:g}%"

    @property
    def environment_label(self) -> str:
        labels = dict((value, label) for label, value in ENVIRONMENT_MODES)
        return labels.get(self.environment_mode, self.environment_mode)

    def validate(self) -> None:
        if float(self.speed_factor) not in {value for _, value in SPEED_PRESETS}:
            raise ValueError("The speed must use one of the predefined presets.")
        if self.los < 0:
            raise ValueError("Line of sight cannot be negative.")
        if self.execution_mode not in {"single", "automatic"}:
            raise ValueError("Unknown execution mode.")
        if self.environment_mode not in {value for _, value in ENVIRONMENT_MODES}:
            raise ValueError("Unknown environment mode.")
        if self.virtual_level not in {value for _, value in VIRTUAL_LEVELS}:
            raise ValueError("Unknown virtual level.")
        if self.virtual_level == "custom_grid":
            from simulation.world.level_builder import validate_custom_level

            validate_custom_level(self.custom_level)
        self.ros.validate()
        if self.human_agent_enabled and not self.human_agent_name.strip():
            raise ValueError("The human agent needs a name.")
        if self.virtual_level in GRIDLESS_LEVELS and self.human_agent_enabled:
            raise ValueError("The human-controlled agent is available only in grid levels.")
        if self.environment_mode == "ros" and self.human_agent_enabled:
            raise ValueError("The GUI-controlled human agent is available only in the virtual environment.")
        if sum(max(0, item.count) for item in self.agent_type_config.values()) < 1:
            raise ValueError("At least one ACT-R agent must be enabled.")

    def without_human_agent(self) -> "SimulationConfig":
        payload = self.to_dict()
        payload["human_agent_enabled"] = False
        payload["human_agent_name"] = "Human Player"
        return type(self).from_dict(payload)

    def to_dict(self) -> dict[str, Any]:
        return {
            "focus_position": list(self.focus_position),
            "print_middleman": self.print_middleman,
            "width": self.width,
            "height": self.height,
            "speed_factor": self.speed_factor,
            "speed_label": self.speed_label,
            "print_agent_actions": self.print_agent_actions,
            "experimental_pyactr_performance_boost": self.experimental_pyactr_performance_boost,
            "los": self.los,
            "execution_mode": self.execution_mode,
            "stepper": self.stepper,
            "environment_mode": self.environment_mode,
            "environment_label": self.environment_label,
            "virtual_level": self.virtual_level,
            "custom_level": normalize_custom_level(self.custom_level),
            "settings_schema_version": SETTINGS_SCHEMA_VERSION,
            "ros": self.ros.to_dict(),
            "human_agent_enabled": self.human_agent_enabled,
            "human_agent_name": self.human_agent_name,
            "agent_type_config": {
                name: config.to_dict()
                for name, config in self.agent_type_config.items()
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any] | None) -> "SimulationConfig":
        payload = payload or {}
        focus = payload.get("focus_position", [0, 2])
        try:
            focus_position = (int(focus[0]), int(focus[1]))
        except Exception:
            focus_position = (0, 2)

        raw_agents = payload.get("agent_type_config", {})
        legacy_agent_names = {"Example", "Runner", "JohannesAgent"}
        agent_types = {
            str(name): AgentTypeConfig.from_dict(value)
            for name, value in raw_agents.items()
            if isinstance(value, dict) and str(name) not in legacy_agent_names
        }
        if not agent_types:
            agent_types = {
                "CountingAgent": AgentTypeConfig(count=1),
                "Squirtle": AgentTypeConfig(count=1),
            }

        speed = float(payload.get("speed_factor", 100.0))
        if speed not in {value for _, value in SPEED_PRESETS}:
            speed = 100.0
        mode = str(payload.get("environment_mode", "virtual"))
        if mode not in {value for _, value in ENVIRONMENT_MODES}:
            mode = "virtual"
        level = str(payload.get("virtual_level", "turtle_simulation"))
        if level not in {value for _, value in VIRTUAL_LEVELS}:
            level = "turtle_simulation"

        schema_version = int(payload.get("settings_schema_version", 1) or 1)
        boost = bool(payload.get("experimental_pyactr_performance_boost", True))
        if schema_version < 2:
            # Version 2 turned the pyactr performance overrides on by default.
            boost = True
        config = cls(
            focus_position=focus_position,
            print_middleman=bool(payload.get("print_middleman", False)),
            speed_factor=speed,
            print_agent_actions=bool(payload.get("print_agent_actions", True)),
            experimental_pyactr_performance_boost=boost,
            los=max(0, int(payload.get("los", 3))),
            execution_mode=str(payload.get("execution_mode", "single")),
            environment_mode=mode,
            virtual_level=level,
            ros=RosConfig.from_dict(payload.get("ros")),
            human_agent_enabled=bool(payload.get("human_agent_enabled", False)),
            human_agent_name=str(payload.get("human_agent_name", "Human Player")).strip() or "Human Player",
            custom_level=normalize_custom_level(payload.get("custom_level")),
            agent_type_config=agent_types,
        )
        if config.execution_mode not in {"single", "automatic"}:
            config.execution_mode = "single"
        if config.environment_mode == "ros":
            config.human_agent_enabled = False
        return config


# ---------------------------------------------------------------------------
# Custom grid levels (Level Editor)
# ---------------------------------------------------------------------------

CUSTOM_CELL_CODES: dict[str, str] = {
    ".": "Free ground",
    "X": "Wall (burning tree, always blocked)",
    "B": "Fire (burning bush, passable, stamped out after two passes)",
    "F": "Person awaiting rescue (fire target)",
    "A": "Agent start position",
}

CUSTOM_LEVEL_MIN_SIZE = 3
CUSTOM_LEVEL_MAX_SIZE = 60


def default_custom_level(width: int = 12, height: int = 10) -> dict[str, Any]:
    """Return a small bordered arena that is immediately playable."""
    rows: list[str] = []
    for row in range(height):
        cells = []
        for column in range(width):
            border = row in {0, height - 1} or column in {0, width - 1}
            cells.append("X" if border else ".")
        rows.append("".join(cells))
    grid = [list(row) for row in rows]
    if width >= 8 and height >= 6:
        grid[2][2] = "A"
        grid[height - 3][width - 3] = "F"
        grid[2][width - 3] = "F"
        grid[height - 3][2] = "F"
        grid[height // 2][width // 2] = "B"
    return {"width": width, "height": height, "rows": ["".join(row) for row in grid]}


def normalize_custom_level(payload: Any) -> dict[str, Any]:
    """Coerce persisted editor data into a rectangular, known-code layout."""
    if not isinstance(payload, dict):
        return default_custom_level()
    try:
        width = int(payload.get("width", 0))
        height = int(payload.get("height", 0))
    except (TypeError, ValueError):
        return default_custom_level()
    width = max(CUSTOM_LEVEL_MIN_SIZE, min(CUSTOM_LEVEL_MAX_SIZE, width))
    height = max(CUSTOM_LEVEL_MIN_SIZE, min(CUSTOM_LEVEL_MAX_SIZE, height))
    raw_rows = payload.get("rows") or []
    rows: list[str] = []
    for row_index in range(height):
        raw = str(raw_rows[row_index]) if row_index < len(raw_rows) else ""
        cells = [
            character if character in CUSTOM_CELL_CODES else "."
            for character in raw[:width]
        ]
        cells.extend("." for _ in range(width - len(cells)))
        rows.append("".join(cells))
    return {"width": width, "height": height, "rows": rows}
