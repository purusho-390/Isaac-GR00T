"""
ELLOBOT ROS 2 → GR00T Policy Bridge.

Subscribes to ROS 2 sensor topics for each ELLOBOT robot type,
packages observations into the format expected by GR00T policy server,
and publishes resulting actions back to ROS 2 control topics.

This is the production deployment glue between:
  ROS 2 robot topics  ↔  GR00T Policy Server (ZMQ)  ↔  Motor controllers

Runs as a standalone ROS 2 node inside the robot's Docker container.

Usage (inside robot container):
    python -m gr00t.policy.ellobot_ros_bridge \\
        --robot-type ELLOBOT_SCOUT \\
        --policy-host localhost \\
        --policy-port 5555 \\
        --control-hz 10

Requirements:
    - ROS 2 Humble
    - rclpy, sensor_msgs, geometry_msgs, std_msgs
    - gr00t.policy.server_client (PolicyClient)
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
import tyro

from gr00t.policy.server_client import PolicyClient


@dataclass
class RosBridgeConfig:
    robot_type: str = "ELLOBOT_SCOUT"
    """One of ELLOBOT_{SCOUT,CARRIER,PICKER,COUNTER,SORTER,GUARD}"""
    policy_host: str = "localhost"
    policy_port: int = 5555
    control_hz: float = 10.0
    """Action publish rate (must match robot's training FPS)"""
    task_instruction: str = "execute warehouse task"
    """Default task instruction (overridden by ELLORA task dispatcher)"""
    image_width: int = 640
    image_height: int = 480
    safety_override: bool = False
    """Disable safety checks (NEVER set True in production)"""


# ── Topic maps per robot type ─────────────────────────────────────────────
TOPIC_CONFIG: dict[str, dict] = {
    "ELLOBOT_SCOUT": {
        "image_topics": {
            "stereo_left":  "/camera/stereo_left/image_raw",
            "stereo_right": "/camera/stereo_right/image_raw",
            "thermal":      "/camera/thermal/image_raw",
        },
        "state_topics": {
            "pose": "/slam/pose",          # geometry_msgs/PoseStamped
        },
        "action_topic":   "/cmd_vel",      # geometry_msgs/Twist
        "action_keys":    ["vx", "vy", "vz", "yaw_rate"],
        "state_keys":     ["pose_x", "pose_y", "pose_z", "roll", "pitch", "yaw"],
        "safety_topic":   "/safety/speed_limit",
    },
    "ELLOBOT_CARRIER": {
        "image_topics": {
            "depth_front": "/camera/depth_front/image_raw",
            "depth_rear":  "/camera/depth_rear/image_raw",
        },
        "state_topics": {
            "pose":        "/slam/pose",
            "load":        "/load_cells/weight",
            "lift":        "/lift/encoder",
        },
        "action_topic":   "/cmd_vel",
        "lift_topic":     "/lift/cmd",
        "action_keys":    ["vx", "vy", "yaw_rate", "lift_delta"],
        "state_keys":     ["pose_x", "pose_y", "yaw", "load_weight_kg",
                           "lift_height_m", "dock_proximity", "belt_engaged", "battery_soc"],
    },
    "ELLOBOT_PICKER": {
        "image_topics": {
            "wrist_rgb":       "/camera/wrist/color/image_raw",
            "wrist_depth":     "/camera/wrist/depth/image_raw",
            "base_camera":     "/camera/base/color/image_raw",
            "overhead_camera": "/camera/overhead/color/image_raw",
        },
        "state_topics": {
            "joints":    "/arm/joint_states",     # sensor_msgs/JointState
            "ft_sensor": "/ft_sensor/wrench",     # geometry_msgs/WrenchStamped
            "gripper":   "/gripper/state",
        },
        "action_topic":   "/arm/joint_cmd",
        "gripper_topic":  "/gripper/cmd",
        "vacuum_topic":   "/vacuum/enable",
        "action_keys":    ["arm_joints", "gripper", "vacuum"],
        "state_keys":     [f"joint_{i}" for i in range(7)] + [
                           "gripper_aperture", "vacuum_pressure",
                           "ft_fx", "ft_fy", "ft_fz", "ft_tx", "ft_ty", "ft_tz",
                           "eef_x", "eef_y", "eef_z", "eef_qx", "eef_qy", "eef_qz", "eef_qw"],
    },
    "ELLOBOT_COUNTER": {
        "image_topics": {
            "downward_camera": "/camera/downward/image_raw",
            "forward_camera":  "/camera/forward/image_raw",
        },
        "state_topics": {
            "odom":    "/mavros/local_position/odom",
            "battery": "/mavros/battery",
        },
        "action_topic": "/mavros/rc/override",
        "action_keys":  ["thrust_fl", "thrust_fr", "thrust_rl", "thrust_rr",
                         "yaw_rate", "altitude_delta"],
        "state_keys":   ["pos_x", "pos_y", "pos_z", "vel_x", "vel_y", "vel_z",
                         "roll", "pitch", "yaw", "altitude_m", "battery_v", "scan_progress_pct"],
    },
    "ELLOBOT_SORTER": {
        "image_topics": {
            "overhead_camera_a": "/camera/overhead_a/image_raw",
            "overhead_camera_b": "/camera/overhead_b/image_raw",
        },
        "state_topics": {
            "conveyor": "/conveyor/state",
            "vision":   "/sorter/item_detection",
        },
        "action_topic": "/delta_robot/cartesian_cmd",
        "action_keys":  ["delta_x", "delta_y", "delta_z"],
        "state_keys":   ["belt_speed_ms", "item_pos_x", "item_pos_y",
                         "item_pos_z", "item_class_id", "item_weight_g"],
    },
    "ELLOBOT_GUARD": {
        "image_topics": {
            "thermal_ptz": "/camera/thermal_ptz/image_raw",
            "rgb_ptz":     "/camera/rgb_ptz/image_raw",
        },
        "state_topics": {
            "pose":   "/slam/pose",
            "env":    "/sensors/environment",
        },
        "action_topic":     "/cmd_vel",
        "ptz_pan_topic":    "/ptz/pan/cmd",
        "ptz_tilt_topic":   "/ptz/tilt/cmd",
        "action_keys":      ["vx", "vy", "yaw_rate", "ptz_pan_delta", "ptz_tilt_delta"],
        "state_keys":       ["pose_x", "pose_y", "yaw", "gas_co_ppm", "gas_co2_ppm",
                             "gas_voc_ppb", "smoke_level", "temperature_c", "humidity_pct"],
        "alert_topic":      "/guard/alert",
    },
}


class EllobotRosBridge:
    """
    ROS 2 bridge connecting live robot sensors to the GR00T policy server.

    Thread-safe: sensor callbacks run in ROS executor thread;
    the control loop runs in the main thread.
    """

    def __init__(self, cfg: RosBridgeConfig):
        self.cfg        = cfg
        self.robot_type = cfg.robot_type.upper()
        self.topic_cfg  = TOPIC_CONFIG[self.robot_type]
        self.client     = PolicyClient(host=cfg.policy_host, port=cfg.policy_port)

        # Shared observation buffers (written by callbacks, read by control loop)
        self._lock   = threading.Lock()
        self._images: dict[str, np.ndarray] = {}
        self._state:  dict[str, np.ndarray] = {}
        self._task_instruction = cfg.task_instruction
        self._safety_speed_limit = 1.0  # normalised [0, 1]

        # Initialise with zero buffers
        for cam_key in self.topic_cfg["image_topics"]:
            self._images[cam_key] = np.zeros(
                (cfg.image_height, cfg.image_width, 3), dtype=np.uint8
            )
        for state_key in self.topic_cfg["state_keys"]:
            self._state[state_key] = np.array([0.0])

        self._ros_init()

    def _ros_init(self) -> None:
        """Initialise ROS 2 node and subscribe to sensor topics."""
        try:
            import rclpy
            from rclpy.node import Node
            rclpy.init()
            self._node = Node(f"ellobot_{self.robot_type.lower()}_bridge")
            self._rclpy = rclpy
            self._setup_subscribers()
            self._setup_publishers()
            # Spin ROS callbacks in background thread
            self._ros_thread = threading.Thread(
                target=rclpy.spin, args=(self._node,), daemon=True
            )
            self._ros_thread.start()
            self._node.get_logger().info(
                f"ELLOBOT ROS bridge started for {self.robot_type}"
            )
        except ImportError:
            print("[WARNING] rclpy not available — running in stub mode (no ROS topics).")
            self._node = None

    def _setup_subscribers(self) -> None:
        """Subscribe to image and state topics."""
        if self._node is None:
            return
        try:
            from cv_bridge import CvBridge
            from sensor_msgs.msg import Image, JointState
            from geometry_msgs.msg import PoseStamped, WrenchStamped, Twist
            from std_msgs.msg import Float32, Bool, String

            self._cv_bridge = CvBridge()

            # Image subscribers
            for cam_key, topic in self.topic_cfg["image_topics"].items():
                self._node.create_subscription(
                    Image, topic,
                    lambda msg, k=cam_key: self._image_callback(msg, k),
                    qos_profile=10,
                )

            # Task instruction subscriber (from ELLORA fleet controller)
            self._node.create_subscription(
                String, "/ellobot/task_instruction",
                self._task_callback, 10,
            )

            # Safety speed limit subscriber
            if "safety_topic" in self.topic_cfg:
                self._node.create_subscription(
                    Float32, self.topic_cfg["safety_topic"],
                    self._safety_callback, 10,
                )
        except ImportError as e:
            self._node.get_logger().warning(f"ROS message import failed: {e}")

    def _setup_publishers(self) -> None:
        """Create action publishers."""
        if self._node is None:
            return
        try:
            from geometry_msgs.msg import Twist
            from std_msgs.msg import Float32, Bool
            self._cmd_vel_pub = self._node.create_publisher(
                Twist, self.topic_cfg.get("action_topic", "/cmd_vel"), 10
            )
        except ImportError:
            pass

    def _image_callback(self, msg: Any, cam_key: str) -> None:
        try:
            frame = self._cv_bridge.imgmsg_to_cv2(msg, desired_encoding="rgb8")
            with self._lock:
                self._images[cam_key] = frame
        except Exception:
            pass

    def _task_callback(self, msg: Any) -> None:
        with self._lock:
            self._task_instruction = msg.data

    def _safety_callback(self, msg: Any) -> None:
        with self._lock:
            self._safety_speed_limit = float(msg.data)

    def _get_observation(self) -> dict[str, Any]:
        with self._lock:
            obs = {
                "video":  {k: v[None].copy() for k, v in self._images.items()},
                "state":  {k: v.copy()        for k, v in self._state.items()},
                "annotation.human.task_description": self._task_instruction,
            }
        return obs

    def _publish_action(self, action: np.ndarray) -> None:
        """Publish action vector to ROS 2 topics."""
        if self._node is None:
            return

        action_keys = self.topic_cfg["action_keys"]
        action_dict = {}
        idx = 0
        for k in action_keys:
            if k == "arm_joints":   # 7-dim
                action_dict[k] = action[idx:idx+7]
                idx += 7
            else:
                action_dict[k] = float(action[idx])
                idx += 1

        # Apply safety speed limit for navigation robots
        speed_limit = self._safety_speed_limit
        for k in ("vx", "vy", "vz"):
            if k in action_dict:
                action_dict[k] *= speed_limit

        try:
            from geometry_msgs.msg import Twist
            if hasattr(self, "_cmd_vel_pub"):
                twist = Twist()
                twist.linear.x  = float(action_dict.get("vx", 0.0))
                twist.linear.y  = float(action_dict.get("vy", 0.0))
                twist.linear.z  = float(action_dict.get("vz", 0.0))
                twist.angular.z = float(action_dict.get("yaw_rate", 0.0))
                self._cmd_vel_pub.publish(twist)
        except Exception:
            pass

        # Log action (always — useful for debugging and data collection)
        if self._node:
            self._node.get_logger().debug(
                f"Action: { {k: round(float(v) if np.ndim(v)==0 else v[0], 3) for k, v in action_dict.items()} }"
            )

    def run(self) -> None:
        """Main control loop: observe → infer → act at cfg.control_hz."""
        dt = 1.0 / self.cfg.control_hz
        print(f"\n[BRIDGE] {self.robot_type} bridge running at {self.cfg.control_hz:.0f} Hz")
        print(f"[BRIDGE] Policy server: {self.cfg.policy_host}:{self.cfg.policy_port}")
        print(f"[BRIDGE] Initial task: '{self.cfg.task_instruction}'")
        print(f"[BRIDGE] Press Ctrl+C to stop.\n")

        latencies = []
        step = 0
        try:
            while True:
                t0 = time.monotonic()

                obs    = self._get_observation()
                result = self.client.get_action(obs)
                # result["action"]: (horizon, action_dim) — execute first step
                self._publish_action(result["action"][0])

                elapsed = time.monotonic() - t0
                latencies.append(elapsed * 1000)
                time.sleep(max(0.0, dt - elapsed))
                step += 1

                if step % int(self.cfg.control_hz * 10) == 0:
                    p99 = np.percentile(latencies, 99) if latencies else 0.0
                    print(f"[BRIDGE] Step {step}  p99={p99:.1f}ms  "
                          f"task='{self._task_instruction[:40]}'")
                    latencies.clear()

        except KeyboardInterrupt:
            print(f"\n[BRIDGE] Stopped after {step} steps.")
        finally:
            if self._node is not None:
                self._rclpy.shutdown()


def main() -> None:
    cfg    = tyro.cli(RosBridgeConfig)
    bridge = EllobotRosBridge(cfg)
    bridge.run()


if __name__ == "__main__":
    main()
