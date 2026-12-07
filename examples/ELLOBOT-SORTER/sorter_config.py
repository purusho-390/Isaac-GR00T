"""ELLOBOT-SORTER modality configuration (high-speed delta robot, 120 picks/min)."""
from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.data.embodiment_tags import EmbodimentTag

SORTER_EMBODIMENT_TAG = EmbodimentTag.ELLOBOT_SORTER
assert SORTER_EMBODIMENT_TAG.value in MODALITY_CONFIGS
sorter_config = MODALITY_CONFIGS[SORTER_EMBODIMENT_TAG.value]
