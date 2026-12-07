"""
ELLOBOT-SCOUT modality configuration.

Registers the SCOUT embodiment with the GR00T modality config system.
The SCOUT is a differential-drive AMR for warehouse mapping and patrol.

Dataset keys (LeRobot v2 format):
  observation.images.stereo_left  → stereo_left
  observation.images.stereo_right → stereo_right
  observation.images.thermal      → thermal
  observation.state               → [pose_x, pose_y, pose_z, roll, pitch, yaw]
  action                          → [vx, vy, vz, yaw_rate] × 8 steps
"""

from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.data.embodiment_tags import EmbodimentTag

# SCOUT config is pre-registered in embodiment_configs.py under "ellobot_scout".
# This file exists as the --modality_config_path entry point for launch_finetune.py.
# Simply importing this module confirms the tag is available.

SCOUT_EMBODIMENT_TAG = EmbodimentTag.ELLOBOT_SCOUT

assert SCOUT_EMBODIMENT_TAG.value in MODALITY_CONFIGS, (
    f"ELLOBOT_SCOUT config not found in MODALITY_CONFIGS. "
    "Ensure gr00t/configs/data/embodiment_configs.py has been updated."
)

# Re-export for convenience
scout_config = MODALITY_CONFIGS[SCOUT_EMBODIMENT_TAG.value]
