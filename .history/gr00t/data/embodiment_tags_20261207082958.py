# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from enum import Enum


"""
Embodiment tags are used to identify the robot embodiment in the data.

Naming convention:
<dataset>_<robot_name>

If using multiple datasets, e.g. sim GR1 and real GR1, we can drop the dataset name and use only the robot name.
"""


class EmbodimentTag(Enum):
    """Embodiment tags supported by the GR00T N1.7 checkpoint.

    Pretrain tags (baked into the base model nvidia/GR00T-N1.7-3B, inference-ready):
    - OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT -> "oxe_droid_relative_eef_relative_joint"
    - XDOF                                  -> "xdof_relative_eef_relative_joint"
    - XDOF_SUBTASK                          -> "xdof_relative_eef_relative_joint_subtask"
    - REAL_G1                               -> "real_g1_relative_eef_relative_joints"
    - REAL_R1_PRO_SHARPA                    -> "real_r1_pro_sharpa_relative_eef"
    - REAL_R1_PRO_SHARPA_HUMAN              -> "real_r1_pro_sharpa_relative_eef_human"
    - REAL_R1_PRO_SHARPA_MAXINSIGHTS        -> "real_r1_pro_sharpa_relative_eef_maxinsights"
    - REAL_R1_PRO_SHARPA_MECKA              -> "real_r1_pro_sharpa_relative_eef_mecka"

    Pre-registered posttrain tags (require finetuned checkpoint):
    - UNITREE_G1           -> "unitree_g1_full_body_with_waist_height_nav_cmd"
    - UNITREE_G1_SONIC     -> "unitree_g1_sonic"
    - SIMPLER_ENV_GOOGLE   -> "simpler_env_google"
    - SIMPLER_ENV_WIDOWX   -> "simpler_env_widowx"
    - LIBERO_PANDA         -> "libero_sim"

    Finetuning tag (for custom robots):
    - NEW_EMBODIMENT        -> "new_embodiment"
    - ROBOCASA_PANDA_OMRON  -> "robocasa_panda_omron"
    - ROBOCASA_GR1_TABLETOP -> "robocasa_gr1_tabletop"

    Use ``EmbodimentTag.resolve(s)`` to look up a tag by name or value,
    case-insensitively.
    """

    ##### Pretrain embodiment tags (in base model processor_config.json) #####

    OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT = "oxe_droid_relative_eef_relative_joint"
    """
    The Open-X-Embodiment DROID robot with relative EEF and relative joint position actions.
    """

    XDOF = "xdof_relative_eef_relative_joint"
    """
    The generic X-DOF robot with relative EEF and relative joint position actions.
    """

    XDOF_SUBTASK = "xdof_relative_eef_relative_joint_subtask"
    """
    The generic X-DOF robot (subtask variant).
    """

    REAL_G1 = "real_g1_relative_eef_relative_joints"
    """
    Real-world Unitree G1 with relative EEF and relative joint actions.
    """

    REAL_R1_PRO_SHARPA = "real_r1_pro_sharpa_relative_eef"
    """
    Real-world R1 Pro Sharpa with relative EEF actions.
    """

    REAL_R1_PRO_SHARPA_HUMAN = "real_r1_pro_sharpa_relative_eef_human"
    """
    Real-world R1 Pro Sharpa with relative EEF actions (human teleop data).
    """

    REAL_R1_PRO_SHARPA_MAXINSIGHTS = "real_r1_pro_sharpa_relative_eef_maxinsights"
    """
    Real-world R1 Pro Sharpa with relative EEF actions (MaxInsights data, single-cam).
    """

    REAL_R1_PRO_SHARPA_MECKA = "real_r1_pro_sharpa_relative_eef_mecka"
    """
    Real-world R1 Pro Sharpa with relative EEF actions (Mecka data, single-cam).
    """

    ##### Pre-registered posttrain embodiment tags #####

    UNITREE_G1 = "unitree_g1_full_body_with_waist_height_nav_cmd"
    """
    The Unitree G1 robot (sim, full-body with waist height and nav commands).
    """

    UNITREE_G1_SONIC = "unitree_g1_sonic"
    """
    The Unitree G1 robot with SONIC whole-body controller. VLA action space is SONIC latents.
    """

    SIMPLER_ENV_GOOGLE = "simpler_env_google"
    """
    The SimplerEnv Google robot.
    """

    SIMPLER_ENV_WIDOWX = "simpler_env_widowx"
    """
    The SimplerEnv WidowX robot.
    """

    LIBERO_PANDA = "libero_sim"
    """
    The LIBERO Panda robot (used for LIBERO-Goal, LIBERO-Object, LIBERO-Spatial, LIBERO-10).
    """

    # New embodiment during post-training
    NEW_EMBODIMENT = "new_embodiment"
    """
    Any new embodiment.
    """

<<<<<<< Updated upstream
    ROBOCASA_GR1_TABLETOP = "robocasa_gr1_tabletop"
    """
    RoboCasa GR1 tabletop tasks with arms, waist, and Fourier hands.
    Uses the custom-embodiment finetuning projector slot.
    """

    ROBOCASA_PANDA_OMRON = "robocasa_panda_omron"
    """
    RoboCasa Panda arm tasks with an Omron gripper.
    Uses the custom-embodiment finetuning projector slot.
    """

    @classmethod
    def resolve(cls, tag: "str | EmbodimentTag") -> "EmbodimentTag":
        """Resolve a string to an EmbodimentTag, case-insensitively.

        Matches by enum **name** first (e.g. ``"xdof"`` -> ``XDOF``), then by
        enum **value** (e.g. ``"xdof_relative_eef_relative_joint"`` -> ``XDOF``).

        Raises:
            ValueError: If *tag* does not match any known embodiment.
        """
        if isinstance(tag, cls):
            return tag
        key = tag.strip()
        key_lower = key.lower()
        # Match by enum name (case-insensitive)
        for member in cls:
            if member.name.lower() == key_lower:
                return member
        # Match by enum value (case-insensitive)
        for member in cls:
            if member.value.lower() == key_lower:
                return member

        def _fmt(tags):
            return "\n".join(f"    {m.name:40s} -> {m.value}" for m in tags)

        msg = (
            f"Unknown embodiment tag: {tag!r}\n\n"
            f"  Base model tags (work with nvidia/GR00T-N1.7-3B):\n"
            f"{_fmt(PRETRAIN_TAGS)}\n\n"
            f"  Posttrain tags (require a finetuned checkpoint):\n"
            f"{_fmt(POSTTRAIN_TAGS)}\n\n"
            f"  Finetuning-only tags (for custom robots):\n"
            f"{_fmt(FINETUNE_ONLY_TAGS)}"
        )
        raise ValueError(msg)

    @classmethod
    def reverse_lookup(cls, value: str) -> "str":
        """Map a tag value string back to its enum name, or return the value as-is."""
        for member in cls:
            if member.value == value:
                return member.name
        return value


# Module-level tag category sets (cannot be Enum class attributes).
PRETRAIN_TAGS: frozenset[EmbodimentTag] = frozenset(
    {
        EmbodimentTag.OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT,
        EmbodimentTag.XDOF,
        EmbodimentTag.XDOF_SUBTASK,
        EmbodimentTag.REAL_G1,
        EmbodimentTag.REAL_R1_PRO_SHARPA,
        EmbodimentTag.REAL_R1_PRO_SHARPA_HUMAN,
        EmbodimentTag.REAL_R1_PRO_SHARPA_MAXINSIGHTS,
        EmbodimentTag.REAL_R1_PRO_SHARPA_MECKA,
    }
)
"""Tags baked into the base model (nvidia/GR00T-N1.7-3B) — usable without finetuning."""

POSTTRAIN_TAGS: frozenset[EmbodimentTag] = frozenset(
    {
        EmbodimentTag.UNITREE_G1,
        EmbodimentTag.UNITREE_G1_SONIC,
        EmbodimentTag.SIMPLER_ENV_GOOGLE,
        EmbodimentTag.SIMPLER_ENV_WIDOWX,
        EmbodimentTag.LIBERO_PANDA,
    }
)
"""Tags that require a finetuned checkpoint."""

FINETUNE_ONLY_TAGS: frozenset[EmbodimentTag] = frozenset(
    {
        EmbodimentTag.NEW_EMBODIMENT,
        EmbodimentTag.ROBOCASA_PANDA_OMRON,
        EmbodimentTag.ROBOCASA_GR1_TABLETOP,
    }
)
"""Tags for custom robots (finetuning only, not in any shipped checkpoint)."""
=======
    ##### ELLOBOT fleet embodiment tags #####
    ELLOBOT_SCOUT = "ellobot_scout"
    """
    ELLOBOT-SCOUT: Autonomous mapping & patrol AMR.
    Sensors: 360° LiDAR (Velodyne VLP-16), stereo camera (RealSense D455), FLIR thermal, IMU.
    Actions: [vx, vy, vz, yaw_rate] — 4-DOF velocity commands @ 10 Hz.
    Compute: Jetson Orin Nano (40 TOPS) or RPi5 + Hailo-8L (budget).
    """

    ELLOBOT_CARRIER = "ellobot_carrier"
    """
    ELLOBOT-CARRIER: Heavy-load AGV for pallet/tote transport (up to 500 kg).
    Sensors: 2D LiDAR (SICK TiM7xx), 2× depth cameras, load cells, encoder wheels.
    Actions: [vx, vy, yaw_rate, lift_delta] — 4-DOF @ 10 Hz.
    Compute: Jetson Orin Nano (40 TOPS) or RPi5 + Hailo-8L (budget).
    """

    ELLOBOT_PICKER = "ellobot_picker"
    """
    ELLOBOT-PICKER: 6-DOF articulated arm on mobile base for bin picking.
    Sensors: wrist RealSense D405 (RGB+D), base + overhead cameras, force-torque sensor.
    Actions: [Δj0..Δj6, gripper_delta, vacuum_cmd] — 9-DOF joint deltas @ 30 Hz.
    Compute: Jetson AGX Orin (275 TOPS) — MANDATORY (manipulation inference).
    """

    ELLOBOT_COUNTER = "ellobot_counter"
    """
    ELLOBOT-COUNTER: Quadcopter drone for aerial RFID/barcode cycle counting.
    Sensors: downward + forward cameras, IMU, barometer, RFID reader (Impinj R700).
    Actions: [thrust_fl, thrust_fr, thrust_rl, thrust_rr, yaw_rate, altitude_delta] — 6-DOF @ 20 Hz.
    Compute: Jetson Orin Nano (40 TOPS).
    """

    ELLOBOT_SORTER = "ellobot_sorter"
    """
    ELLOBOT-SORTER: Fixed-mount delta robot for high-speed conveyor sorting (120 picks/min).
    Sensors: 2× overhead stereo cameras, linear encoder, barcode scanner, weight sensor.
    Actions: [delta_x, delta_y, delta_z] — 3-DOF Cartesian deltas @ 60 Hz.
    Compute: Jetson Orin Nano (40 TOPS) — MANDATORY (deterministic timing).
    """

    ELLOBOT_GUARD = "ellobot_guard"
    """
    ELLOBOT-GUARD: Security patrol AMR with environmental monitoring.
    Sensors: PTZ thermal + RGB camera, 2D LiDAR, microphone array (×4), smoke/gas sensors.
    Actions: [vx, vy, yaw_rate, ptz_pan_delta, ptz_tilt_delta] — 5-DOF @ 10 Hz.
    Compute: Jetson Orin Nano (40 TOPS) or RPi5 + Hailo-8L (budget).
    """
>>>>>>> Stashed changes
