"""ELLOBOT-COUNTER modality configuration (quadcopter drone for cycle counting)."""
from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.data.embodiment_tags import EmbodimentTag

COUNTER_EMBODIMENT_TAG = EmbodimentTag.ELLOBOT_COUNTER
assert COUNTER_EMBODIMENT_TAG.value in MODALITY_CONFIGS
counter_config = MODALITY_CONFIGS[COUNTER_EMBODIMENT_TAG.value]
