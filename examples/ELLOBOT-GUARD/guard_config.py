"""ELLOBOT-GUARD modality configuration (security patrol AMR)."""
from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.data.embodiment_tags import EmbodimentTag

GUARD_EMBODIMENT_TAG = EmbodimentTag.ELLOBOT_GUARD
assert GUARD_EMBODIMENT_TAG.value in MODALITY_CONFIGS
guard_config = MODALITY_CONFIGS[GUARD_EMBODIMENT_TAG.value]
