"""
ELLOBOT-CARRIER modality configuration.

Heavy-load AGV for pallet/tote transport (up to 500 kg).
Dataset keys (LeRobot v2 format):
  observation.images.depth_front  → depth_front
  observation.images.depth_rear   → depth_rear
  observation.state               → [pose_x, pose_y, yaw, load_weight_kg,
                                      lift_height_m, dock_proximity,
                                      belt_engaged, battery_soc]
  action                          → [vx, vy, yaw_rate, lift_delta] × 8 steps
"""

from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.data.embodiment_tags import EmbodimentTag

CARRIER_EMBODIMENT_TAG = EmbodimentTag.ELLOBOT_CARRIER

assert CARRIER_EMBODIMENT_TAG.value in MODALITY_CONFIGS, (
    "ELLOBOT_CARRIER config not found. Check embodiment_configs.py."
)

carrier_config = MODALITY_CONFIGS[CARRIER_EMBODIMENT_TAG.value]
