from dataclasses import dataclass, field

from lerobot.cameras.configs import CameraConfig
from lerobot.robots.config import RobotConfig


@RobotConfig.register_subclass("spot")
@dataclass
class SpotRobotConfig(RobotConfig):
    # Connection
    hostname: str = "192.168.80.3"
    username: str = "admin"
    password: str = "gidys5ybn07z"

    # Safety: maximum per-joint position delta per action step (radians).
    # Set to None to disable clipping.
    max_relative_target: float | None = 0.1

    # Cameras keyed by arbitrary name (e.g. "hand", "frontleft").
    cameras: dict[str, CameraConfig] = field(default_factory=dict)
