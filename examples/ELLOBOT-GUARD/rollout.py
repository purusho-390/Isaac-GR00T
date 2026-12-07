"""
ELLOBOT-GUARD closed-loop rollout (security patrol AMR + anomaly detection).

Runs two parallel inference paths:
  1. GR00T Navigation Policy → patrol motion commands
  2. Anomaly Detection → gas/thermal/smoke alerts → ELLORA MQTT

Usage:
    uv run python gr00t/eval/run_gr00t_server.py \
        --embodiment-tag ELLOBOT_GUARD --model-path /path/to/checkpoint
    uv run python examples/ELLOBOT-GUARD/rollout.py \
        --instruction "patrol zones A B C and report any anomalies"
"""

import argparse
import time
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import numpy as np

from gr00t.policy.server_client import PolicyClient


class AlertLevel(Enum):
    INFO     = "INFO"
    MEDIUM   = "MEDIUM"
    HIGH     = "HIGH"
    CRITICAL = "CRITICAL"


@dataclass
class Alert:
    level: AlertLevel
    message: str
    location: tuple


# ── Anomaly detection thresholds ──────────────────────────────────────────
THRESHOLDS = {
    "gas_co_ppm":   (25.0,  AlertLevel.HIGH,     "CO gas detected"),
    "gas_co2_ppm":  (2000.0, AlertLevel.MEDIUM,  "Elevated CO2"),
    "gas_voc_ppb":  (500.0,  AlertLevel.HIGH,    "VOC gas detected"),
    "smoke_level":  (0.5,    AlertLevel.CRITICAL, "SMOKE/FIRE detected"),
    "temperature_c": (45.0,  AlertLevel.HIGH,    "Abnormal temperature"),
    "humidity_pct": (85.0,   AlertLevel.MEDIUM,  "High humidity"),
}


def get_guard_state() -> dict:
    # TODO: subscribe to /odom, /gas_sensor, /smoke_sensor, /environment
    return {
        "pose_x":        np.array([0.0]),
        "pose_y":        np.array([0.0]),
        "yaw":           np.array([0.0]),
        "gas_co_ppm":    np.array([0.0]),
        "gas_co2_ppm":   np.array([400.0]),  # normal ~400 ppm
        "gas_voc_ppb":   np.array([0.0]),
        "smoke_level":   np.array([0.0]),
        "temperature_c": np.array([22.0]),
        "humidity_pct":  np.array([55.0]),
    }


def get_thermal_frame() -> np.ndarray:
    # TODO: /camera/thermal/image_raw
    return np.zeros((240, 320, 3), dtype=np.uint8)


def get_rgb_frame() -> np.ndarray:
    # TODO: /camera/ptz/color/image_raw
    return np.zeros((1080, 1920, 3), dtype=np.uint8)


def check_anomalies(state: dict, pose: tuple) -> list[Alert]:
    """Check sensor readings against safety thresholds."""
    alerts = []
    for key, (threshold, level, msg) in THRESHOLDS.items():
        if state[key][0] > threshold:
            alerts.append(Alert(level=level, message=f"{msg} ({key}={state[key][0]:.1f})", location=pose))
    return alerts


def send_motion_command(action: np.ndarray) -> None:
    vx, vy, yaw_rate, ptz_pan, ptz_tilt = action
    # TODO: publish Twist to /cmd_vel, Float32 to /ptz/pan, /ptz/tilt
    print(f"[GUARD] vx={vx:.3f} vy={vy:.3f} yaw={yaw_rate:.3f} "
          f"pan={ptz_pan:.3f} tilt={ptz_tilt:.3f}")


def publish_alert(alert: Alert) -> None:
    """Publish alert to ELLORA via MQTT."""
    # TODO: mqtt_client.publish("ellobot/guard/alert", json.dumps(dataclasses.asdict(alert)))
    level_prefix = "🚨" if alert.level == AlertLevel.CRITICAL else "⚠️"
    print(f"{level_prefix} [{alert.level.value}] {alert.message} at {alert.location}")


def rollout(client: PolicyClient, instruction: str, max_steps: int = 1000, hz: float = 10.0) -> None:
    dt = 1.0 / hz
    print(f"[GUARD] Patrol instruction: '{instruction}'\n")

    for step in range(max_steps):
        t0 = time.monotonic()

        state = get_guard_state()
        pose  = (float(state["pose_x"][0]), float(state["pose_y"][0]))

        # 1. Anomaly detection (always-on, runs every step)
        alerts = check_anomalies(state, pose)
        for alert in alerts:
            publish_alert(alert)
            if alert.level == AlertLevel.CRITICAL:
                # Emergency: stop and broadcast
                send_motion_command(np.zeros(5))
                print("[GUARD] CRITICAL alert — holding position and alerting ELLORA.")
                time.sleep(5.0)   # hold while ops team responds

        # 2. Navigation policy
        obs = {
            "video": {
                "thermal_ptz": get_thermal_frame()[None],
                "rgb_ptz":     get_rgb_frame()[None],
            },
            "state": state,
            "annotation.human.task_description": instruction,
        }
        result = client.get_action(obs)
        send_motion_command(result["action"][0])

        elapsed = time.monotonic() - t0
        time.sleep(max(0.0, dt - elapsed))

        if step % 100 == 0:
            print(f"[GUARD] Step {step}/{max_steps} — latency {elapsed*1000:.1f}ms")

    send_motion_command(np.zeros(5))
    print("[GUARD] Patrol complete.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=5555)
    p.add_argument("--instruction", default="patrol zones A B C and report anomalies")
    p.add_argument("--max-steps", type=int, default=1000)
    args = p.parse_args()
    rollout(PolicyClient(args.host, args.port), args.instruction, args.max_steps)


if __name__ == "__main__":
    main()
