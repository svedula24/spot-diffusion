"""
SpotRobot — LeRobot Robot interface for Boston Dynamics Spot arm.

Exposes 6 arm joints (sh0, sh1, el0, el1, wr0, wr1) plus gripper as a
flat position-controlled interface matching LeRobot's data schema.

Hardware requirements:
  - Spot SDK: pip install bosdyn-client bosdyn-mission bosdyn-api bosdyn-core
  - Physical Spot with arm attachment, powered on and e-stopped clear
"""

from __future__ import annotations

import numpy as np
from functools import cached_property

from lerobot.cameras import make_cameras_from_configs
from lerobot.robots.robot import Robot
from lerobot.types import RobotAction, RobotObservation
from lerobot.utils.decorators import check_if_already_connected, check_if_not_connected

from .config_spot import SpotRobotConfig

# Spot arm joint order expected by ArmJointMoveCommand
ARM_JOINTS = ["sh0", "sh1", "el0", "el1", "wr0", "wr1"]
# SDK uses "arm0.<joint>" naming in kinematic state
SDK_JOINT_NAMES = [f"arm0.{j}" for j in ARM_JOINTS]
SDK_GRIPPER_NAME = "arm0.f1x"


class SpotRobot(Robot):
    """LeRobot Robot interface for the Spot arm."""

    config_class = SpotRobotConfig
    name = "spot"

    def __init__(self, config: SpotRobotConfig):
        super().__init__(config)
        self.config = config

        # SDK handles — populated on connect()
        self._sdk = None
        self._robot = None
        self._robot_state_client = None
        self._robot_command_client = None
        self._lease_client = None
        self._lease_keep_alive = None

        self._cameras = make_cameras_from_configs(config.cameras)

    # ------------------------------------------------------------------
    # Abstract properties
    # ------------------------------------------------------------------

    @cached_property
    def observation_features(self) -> dict:
        motor_ft: dict = {f"{j}.pos": float for j in ARM_JOINTS}
        motor_ft["gripper.pos"] = float
        camera_ft = {
            name: (cfg.height, cfg.width, 3)
            for name, cfg in self.config.cameras.items()
        }
        return {**motor_ft, **camera_ft}

    @cached_property
    def action_features(self) -> dict:
        return {f"{j}.pos": float for j in ARM_JOINTS} | {"gripper.pos": float}

    @property
    def is_connected(self) -> bool:
        return (
            self._robot is not None
            and self._robot_state_client is not None
            and self._robot_command_client is not None
        )

    @property
    def is_calibrated(self) -> bool:
        # Spot handles calibration internally at boot
        return True

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    @check_if_already_connected
    def connect(self, calibrate: bool = True) -> None:
        import bosdyn.client
        from bosdyn.client.lease import LeaseClient, LeaseKeepAlive
        from bosdyn.client.robot_command import RobotCommandClient
        from bosdyn.client.robot_state import RobotStateClient

        self._sdk = bosdyn.client.create_standard_sdk("lerobot-spot")
        self._robot = self._sdk.create_robot(self.config.hostname)
        self._robot.authenticate(self.config.username, self.config.password)
        self._robot.time_sync.wait_for_sync()

        self._robot_state_client = self._robot.ensure_client(
            RobotStateClient.default_service_name
        )
        self._robot_command_client = self._robot.ensure_client(
            RobotCommandClient.default_service_name
        )
        self._lease_client = self._robot.ensure_client(
            LeaseClient.default_service_name
        )
        self._lease_client.take()
        self._lease_keep_alive = LeaseKeepAlive(
            self._lease_client, must_acquire=True, return_at_exit=True
        )

        for cam in self._cameras.values():
            cam.connect()

        self.configure()

    def configure(self) -> None:
        # No extra runtime configuration needed; Spot manages its own control modes.
        pass

    def calibrate(self) -> None:
        # Spot self-calibrates at boot; nothing to do here.
        pass

    def disconnect(self) -> None:
        if self._lease_keep_alive is not None:
            self._lease_keep_alive.shutdown()
            self._lease_keep_alive = None

        for cam in self._cameras.values():
            if cam.is_connected:
                cam.disconnect()

        self._robot_state_client = None
        self._robot_command_client = None
        self._lease_client = None
        self._robot = None
        self._sdk = None

    # ------------------------------------------------------------------
    # Data I/O
    # ------------------------------------------------------------------

    @check_if_not_connected
    def get_observation(self) -> RobotObservation:
        robot_state = self._robot_state_client.get_robot_state()
        joint_map: dict[str, float] = {
            js.name: js.position.value
            for js in robot_state.kinematic_state.joint_states
        }

        obs: RobotObservation = {}
        for sdk_name, lerobot_key in zip(SDK_JOINT_NAMES, [f"{j}.pos" for j in ARM_JOINTS]):
            obs[lerobot_key] = joint_map[sdk_name]
        obs["gripper.pos"] = joint_map.get(SDK_GRIPPER_NAME, 0.0)

        for cam_name, cam in self._cameras.items():
            obs[cam_name] = cam.read_latest()

        return obs

    @check_if_not_connected
    def send_action(self, action: RobotAction) -> RobotAction:
        from bosdyn.client.robot_command import RobotCommandBuilder

        joint_positions = [float(action[f"{j}.pos"]) for j in ARM_JOINTS]
        gripper_fraction = float(action["gripper.pos"])

        if self.config.max_relative_target is not None:
            joint_positions = self._clip_to_safe_range(joint_positions)

        arm_command = RobotCommandBuilder.arm_joint_move_helper(
            joint_positions=joint_positions,
            times=[0.2],  # seconds to reach target — tunable
        )
        gripper_command = RobotCommandBuilder.claw_gripper_open_fraction_command(
            gripper_fraction
        )
        robot_command = RobotCommandBuilder.build_synchro_command(
            gripper_command, arm_command
        )
        self._robot_command_client.robot_command(robot_command)

        sent: RobotAction = {f"{j}.pos": p for j, p in zip(ARM_JOINTS, joint_positions)}
        sent["gripper.pos"] = gripper_fraction
        return sent

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _clip_to_safe_range(self, goal_positions: list[float]) -> list[float]:
        """Limit each joint delta to max_relative_target radians."""
        robot_state = self._robot_state_client.get_robot_state()
        joint_map: dict[str, float] = {
            js.name: js.position.value
            for js in robot_state.kinematic_state.joint_states
        }
        max_delta = self.config.max_relative_target
        clipped = []
        for sdk_name, goal in zip(SDK_JOINT_NAMES, goal_positions):
            current = joint_map[sdk_name]
            clipped.append(float(np.clip(goal, current - max_delta, current + max_delta)))
        return clipped
