"""
Teleoperated data collection for Spot arm using LeRobot's dataset pipeline.

Keyboard controls:
  Joint control (hold key = move joint):
    q / a  →  sh0  +/-
    w / s  →  sh1  +/-
    e / d  →  el0  +/-
    r / f  →  el1  +/-
    t / g  →  wr0  +/-
    y / h  →  wr1  +/-
    u / j  →  gripper open/close

  Episode control:
    SPACE  →  save current episode and start next
    LEFT   →  discard current episode and re-record
    ESC    →  stop recording and finalize dataset

Usage:
    python scripts/collect_data.py \
        --repo-id vedula.saumit/spot-pick-place \
        --num-episodes 60 \
        --fps 10 \
        --task "pick the object and place it in the bin"

Before running:
    pip install bosdyn-client bosdyn-mission bosdyn-api bosdyn-core pynput
    Spot must be powered on, e-stop cleared, and arm deployed.
"""

import argparse
import logging
import time
from pathlib import Path

import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# Joint step size per control tick (radians). Tune to taste.
JOINT_STEP = 0.02
GRIPPER_STEP = 0.05

# Keyboard → (joint_key, direction) mapping
KEY_MAP = {
    "q": ("sh0.pos", +JOINT_STEP),
    "a": ("sh0.pos", -JOINT_STEP),
    "w": ("sh1.pos", +JOINT_STEP),
    "s": ("sh1.pos", -JOINT_STEP),
    "e": ("el0.pos", +JOINT_STEP),
    "d": ("el0.pos", -JOINT_STEP),
    "r": ("el1.pos", +JOINT_STEP),
    "f": ("el1.pos", -JOINT_STEP),
    "t": ("wr0.pos", +JOINT_STEP),
    "g": ("wr0.pos", -JOINT_STEP),
    "y": ("wr1.pos", +JOINT_STEP),
    "h": ("wr1.pos", -JOINT_STEP),
    "u": ("gripper.pos", +GRIPPER_STEP),
    "j": ("gripper.pos", -GRIPPER_STEP),
}

# Joint limits (radians) — from Spot arm spec sheet
JOINT_LIMITS = {
    "sh0.pos": (-3.14, 3.14),
    "sh1.pos": (-3.14, 0.52),
    "el0.pos": (0.0,   3.14),
    "el1.pos": (-2.79, 2.79),
    "wr0.pos": (-1.57, 1.57),
    "wr1.pos": (-2.87, 2.87),
    "gripper.pos": (0.0, 1.0),  # 0 = closed, 1 = open
}

# Safe home position (arm tucked, gripper closed)
HOME_POSITION = {
    "sh0.pos": 0.0,
    "sh1.pos": -2.2,
    "el0.pos": 2.6,
    "el1.pos": 0.0,
    "wr0.pos": 1.1,
    "wr1.pos": 0.0,
    "gripper.pos": 0.0,
}


def build_features(robot):
    """Build LeRobot feature spec from SpotRobot's observation/action features."""
    from lerobot.configs.types import PolicyFeature, FeatureType

    features = {}

    for key in robot.observation_features:
        val = robot.observation_features[key]
        if isinstance(val, tuple):  # camera: (H, W, 3)
            features[f"observation.images.{key}"] = {
                "dtype": "video",
                "shape": val,
                "names": ["height", "width", "channel"],
            }
        else:
            # Collect all scalar joint observations into one vector
            pass

    # Pack all joint observations as a single flat vector
    joint_obs_keys = [k for k, v in robot.observation_features.items() if v is float]
    features["observation.state"] = {
        "dtype": "float32",
        "shape": (len(joint_obs_keys),),
        "names": {"motors": joint_obs_keys},
    }

    action_keys = list(robot.action_features.keys())
    features["action"] = {
        "dtype": "float32",
        "shape": (len(action_keys),),
        "names": {"motors": action_keys},
    }

    return features, joint_obs_keys, action_keys


def obs_to_frame(obs: dict, action: dict, joint_obs_keys: list, action_keys: list, task: str) -> dict:
    """Convert raw robot obs + action dicts into a LeRobot dataset frame."""
    frame = {}

    # Flat joint state vector
    frame["observation.state"] = np.array(
        [obs[k] for k in joint_obs_keys], dtype=np.float32
    )

    # Camera images
    for key, val in obs.items():
        if isinstance(val, np.ndarray) and val.ndim == 3:
            frame[f"observation.images.{key}"] = val

    # Action vector
    frame["action"] = np.array(
        [action[k] for k in action_keys], dtype=np.float32
    )

    frame["task"] = task
    return frame


def init_keyboard_listener():
    """Start pynput keyboard listener. Returns (pressed_keys set, events dict, listener)."""
    try:
        from pynput import keyboard as kb
    except ImportError:
        raise ImportError("pynput required: pip install pynput")

    pressed = set()
    events = {"save_episode": False, "rerecord_episode": False, "stop_recording": False}

    def on_press(key):
        if hasattr(key, "char") and key.char:
            pressed.add(key.char.lower())
        if key == kb.Key.space:
            events["save_episode"] = True
        elif key == kb.Key.left:
            events["rerecord_episode"] = True
        elif key == kb.Key.esc:
            events["stop_recording"] = True

    def on_release(key):
        if hasattr(key, "char") and key.char:
            pressed.discard(key.char.lower())

    listener = kb.Listener(on_press=on_press, on_release=on_release)
    listener.start()
    return pressed, events, listener


def run_teleop_loop(robot, dataset, task: str, fps: int, episode_idx: int) -> bool:
    """
    Run one teleoperation episode. Returns True if episode was saved, False if discarded.

    The operator holds keys to move joints. SPACE saves, LEFT discards, ESC exits.
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    pressed, events, listener = init_keyboard_listener()

    # Reset all events
    events["save_episode"] = False
    events["rerecord_episode"] = False
    events["stop_recording"] = False

    # Read initial joint state as the starting action
    current_action = dict(robot.get_observation())
    # Strip any camera keys — only keep scalar joints
    current_action = {k: v for k, v in current_action.items() if isinstance(v, float)}

    joint_obs_keys = [k for k, v in robot.observation_features.items() if v is float]
    action_keys = list(robot.action_features.keys())

    dt = 1.0 / fps
    frame_count = 0

    log.info(f"Episode {episode_idx}: recording started. SPACE=save, LEFT=discard, ESC=stop.")
    print("\n  Controls: q/a=sh0  w/s=sh1  e/d=el0  r/f=el1  t/g=wr0  y/h=wr1  u/j=gripper\n")

    try:
        while True:
            t_start = time.perf_counter()

            # Apply held keys → update target action
            for char, (joint, delta) in KEY_MAP.items():
                if char in pressed:
                    lo, hi = JOINT_LIMITS[joint]
                    current_action[joint] = float(
                        np.clip(current_action.get(joint, 0.0) + delta, lo, hi)
                    )

            # Send action to robot and record what was actually sent
            sent_action = robot.send_action(current_action)

            # Read resulting observation
            obs = robot.get_observation()

            # Store frame
            frame = obs_to_frame(obs, sent_action, joint_obs_keys, action_keys, task)
            dataset.add_frame(frame)
            frame_count += 1

            # Handle episode events
            if events["save_episode"]:
                events["save_episode"] = False
                log.info(f"Saving episode {episode_idx} ({frame_count} frames).")
                dataset.save_episode()
                listener.stop()
                return True

            if events["rerecord_episode"]:
                events["rerecord_episode"] = False
                log.info(f"Discarding episode {episode_idx} and re-recording.")
                dataset.clear_episode_buffer()
                listener.stop()
                return False

            if events["stop_recording"]:
                log.info("ESC pressed — stopping recording.")
                dataset.clear_episode_buffer()
                listener.stop()
                raise KeyboardInterrupt

            # Maintain target FPS
            elapsed = time.perf_counter() - t_start
            time.sleep(max(0.0, dt - elapsed))

    except KeyboardInterrupt:
        listener.stop()
        raise


def main():
    parser = argparse.ArgumentParser(description="Collect Spot arm demonstrations.")
    parser.add_argument("--repo-id", type=str, default="vedula.saumit/spot-pick-place",
                        help="HuggingFace dataset repo ID (user/dataset-name)")
    parser.add_argument("--num-episodes", type=int, default=60,
                        help="Target number of episodes to collect")
    parser.add_argument("--fps", type=int, default=10,
                        help="Control and recording frequency (Hz)")
    parser.add_argument("--task", type=str,
                        default="pick the object and place it in the bin",
                        help="Natural language task description stored with dataset")
    parser.add_argument("--data-dir", type=str, default="data",
                        help="Local directory to store the dataset")
    args = parser.parse_args()

    # --- Import here so the script is importable without hardware deps ---
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from spot_robot import SpotRobot, SpotRobotConfig

    # TODO: Add cameras to config if you want visual observations, e.g.:
    # from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
    # cameras = {"hand": OpenCVCameraConfig(camera_index=0, fps=args.fps, width=640, height=480)}
    cfg = SpotRobotConfig()
    robot = SpotRobot(cfg)

    log.info(f"Connecting to Spot at {cfg.hostname}...")
    robot.connect()
    log.info("Connected.")

    # Move to home position before starting
    log.info("Moving to home position...")
    robot.send_action(HOME_POSITION)
    time.sleep(2.0)

    # Build dataset feature spec from the robot's observation/action schema
    features, joint_obs_keys, action_keys = build_features(robot)

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=args.fps,
        features=features,
        root=Path(args.data_dir),
        robot_type=robot.name,
    )

    log.info(f"Dataset created. Collecting {args.num_episodes} episodes.")
    log.info("Controls printed before each episode. Press SPACE to save, LEFT to re-record.")

    episode_idx = 0
    try:
        while episode_idx < args.num_episodes:
            saved = run_teleop_loop(robot, dataset, args.task, args.fps, episode_idx)
            if saved:
                episode_idx += 1
                log.info(f"Progress: {episode_idx}/{args.num_episodes} episodes saved.")
                # Return to home between episodes
                robot.send_action(HOME_POSITION)
                time.sleep(1.5)
            else:
                log.info("Re-recording same episode...")

    except KeyboardInterrupt:
        log.info("Recording stopped early.")

    finally:
        log.info("Finalizing dataset...")
        dataset.finalize()
        log.info(f"Dataset saved to {args.data_dir}/{args.repo_id}")
        log.info(f"Total episodes recorded: {episode_idx}")

        robot.disconnect()
        log.info("Disconnected from Spot.")


if __name__ == "__main__":
    main()
