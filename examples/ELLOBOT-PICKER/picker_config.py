"""
ELLOBOT-PICKER modality configuration.

6-DOF articulated arm on mobile base for bin picking and shelf stocking.
Requires Jetson AGX Orin (275 TOPS) — cannot run on Orin Nano.

Dataset keys (LeRobot v2 format):
  observation.images.wrist_rgb      → wrist_rgb
  observation.images.wrist_depth    → wrist_depth
  observation.images.base_camera    → base_camera
  observation.images.overhead_camera → overhead_camera
  observation.state                 → [j0..j6, gripper_aperture,
                                       vacuum_pressure, ft_fx..ft_tz,
                                       eef_x..eef_qw]
  action                            → [arm_joints(7), gripper, vacuum] × 16 steps
"""

from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.data.embodiment_tags import EmbodimentTag

PICKER_EMBODIMENT_TAG = EmbodimentTag.ELLOBOT_PICKER

assert PICKER_EMBODIMENT_TAG.value in MODALITY_CONFIGS, (
    "ELLOBOT_PICKER config not found. Check embodiment_configs.py."
)

picker_config = MODALITY_CONFIGS[PICKER_EMBODIMENT_TAG.value]
