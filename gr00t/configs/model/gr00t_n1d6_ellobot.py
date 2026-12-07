"""
ELLOBOT-specific GR00T N1.6 model configurations.

Each ELLOBOT robot type has a tailored model config that overrides the base
Gr00tN1d6Config defaults to match its action space, state dimensions, and
inference latency requirements.

Usage:
    from gr00t.configs.model.gr00t_n1d6_ellobot import (
        ELLOBOT_SCOUT_CONFIG,
        ELLOBOT_CARRIER_CONFIG,
        ELLOBOT_PICKER_CONFIG,
        ELLOBOT_COUNTER_CONFIG,
        ELLOBOT_SORTER_CONFIG,
        ELLOBOT_GUARD_CONFIG,
        ELLOBOT_CONFIGS,
    )
    from gr00t.data.embodiment_tags import EmbodimentTag

    cfg = ELLOBOT_CONFIGS[EmbodimentTag.ELLOBOT_PICKER]
"""

from dataclasses import dataclass, field

from gr00t.configs.model.gr00t_n1d6 import Gr00tN1d6Config
from gr00t.data.embodiment_tags import EmbodimentTag


@dataclass
class Gr00tN1d6EllobotBaseConfig(Gr00tN1d6Config):
    """
    Shared ELLOBOT overrides applied to every robot type:
    - state-relative action prediction (N1.6 default, explicit here for clarity)
    - all embodiments use BF16 mixed precision
    - 4-step denoising inference (faster than training schedule)
    """

    # All ELLOBOT actions are state-relative deltas
    # (N1.6 default, made explicit)
    num_inference_steps: int = 4

    # Tune the top 4 LLM layers of the backbone during fine-tuning
    # (N1.6 improvement over N1.5)
    tune_vlln: bool = True

    # Enable embodiment-conditioned MLP projections
    max_num_embodiments: int = 32


# ---------------------------------------------------------------------------
# ELLOBOT-SCOUT
# AMR: 360° LiDAR + stereo + thermal | 4-DOF velocity | 8-step horizon
# Target: TensorRT INT8 on Orin Nano, <18ms end-to-end
# ---------------------------------------------------------------------------
@dataclass
class Gr00tN1d6ScoutConfig(Gr00tN1d6EllobotBaseConfig):
    """GR00T config for ELLOBOT-SCOUT (mapping & patrol AMR)."""

    # State: [pose_x, pose_y, pose_z, roll_sin, roll_cos, pitch_sin,
    #          pitch_cos, yaw_sin, yaw_cos]  (9 after sin/cos expansion)
    max_state_dim: int = 9

    # Action: [vx, vy, vz, yaw_rate]
    max_action_dim: int = 4

    # 8-step horizon @ 10 Hz → 0.8 s lookahead
    action_horizon: int = 8

    # Diffusion layers: full 32 (patrol tasks have high variability)
    num_diffusion_layers: int = 32

    # Tuning flags: freeze visual, tune projector + diffusion
    tune_llm: bool = False
    tune_visual: bool = False
    tune_projector: bool = True
    tune_diffusion_model: bool = True


# ---------------------------------------------------------------------------
# ELLOBOT-CARRIER
# AGV: 2D LiDAR + depth cameras | 4-DOF velocity+lift | 8-step horizon
# Target: TensorRT FP16 on Orin Nano, <20ms end-to-end
# ---------------------------------------------------------------------------
@dataclass
class Gr00tN1d6CarrierConfig(Gr00tN1d6EllobotBaseConfig):
    """GR00T config for ELLOBOT-CARRIER (heavy-load AGV)."""

    # State: [pose_x, pose_y, yaw_sin, yaw_cos, load_weight_kg,
    #          lift_height_m, dock_proximity, belt_engaged, battery_soc]
    max_state_dim: int = 9

    # Action: [vx, vy, yaw_rate, lift_delta]
    max_action_dim: int = 4

    # 8-step horizon @ 10 Hz → 0.8 s lookahead
    action_horizon: int = 8

    num_diffusion_layers: int = 32

    tune_llm: bool = False
    tune_visual: bool = False
    tune_projector: bool = True
    tune_diffusion_model: bool = True


# ---------------------------------------------------------------------------
# ELLOBOT-PICKER
# 6-DOF Arm: wrist/base/overhead cameras + F/T | 9-DOF joints | 16-step horizon
# Target: TensorRT FP16 on AGX Orin (275 TOPS), <20ms end-to-end
# NOTE: Unfreeze top 4 LLM layers for fine-grained manipulation grounding
# ---------------------------------------------------------------------------
@dataclass
class Gr00tN1d6PickerConfig(Gr00tN1d6EllobotBaseConfig):
    """GR00T config for ELLOBOT-PICKER (6-DOF manipulation arm)."""

    # State: 7 joints + gripper + vacuum + 6 F/T + 7 EEF pose = 22 dims
    # After sin/cos expansion on joints: 7*2 + gripper + vacuum + 6 F/T + 7 EEF = 35
    max_state_dim: int = 35

    # Action: arm_joints (7) + gripper (1) + vacuum (1) = 9
    max_action_dim: int = 9

    # 16-step horizon @ 30 Hz → 0.53 s lookahead (manipulation needs longer)
    action_horizon: int = 16

    # Full 32 DiT layers — manipulation is the most complex task
    num_diffusion_layers: int = 32

    # Unfreeze top 4 LLM layers (N1.6 key improvement for fine-tuning)
    tune_llm: bool = True    # top 4 layers only (controlled by tune_vlln)
    tune_visual: bool = False
    tune_projector: bool = True
    tune_diffusion_model: bool = True

    # Larger hidden size for manipulation precision
    hidden_size: int = 1536  # vs default 1024


# ---------------------------------------------------------------------------
# ELLOBOT-COUNTER
# Quadcopter Drone: downward/forward cameras + IMU | 6-DOF thrust | 8-step
# Target: TensorRT INT8 on Orin Nano, <15ms end-to-end
# ---------------------------------------------------------------------------
@dataclass
class Gr00tN1d6CounterConfig(Gr00tN1d6EllobotBaseConfig):
    """GR00T config for ELLOBOT-COUNTER (aerial counting drone)."""

    # State: [pos_xyz, vel_xyz, roll_sin, roll_cos, pitch_sin, pitch_cos,
    #          yaw_sin, yaw_cos, altitude_m, battery_v, scan_progress_pct]
    max_state_dim: int = 14

    # Action: [thrust_fl, thrust_fr, thrust_rl, thrust_rr, yaw_rate, altitude_delta]
    max_action_dim: int = 6

    # 8-step horizon @ 20 Hz → 0.4 s lookahead
    action_horizon: int = 8

    # Reduced DiT layers for drone speed requirements
    num_diffusion_layers: int = 24

    tune_llm: bool = False
    tune_visual: bool = False
    tune_projector: bool = True
    tune_diffusion_model: bool = True


# ---------------------------------------------------------------------------
# ELLOBOT-SORTER
# Delta Robot: 2× overhead cameras | 3-DOF Cartesian | 4-step horizon
# Target: TensorRT INT8 on Orin Nano, <8ms end-to-end (120 picks/min)
# LATENCY-CRITICAL: reduced DiT layers + 2-step denoising
# ---------------------------------------------------------------------------
@dataclass
class Gr00tN1d6SorterConfig(Gr00tN1d6EllobotBaseConfig):
    """GR00T config for ELLOBOT-SORTER (high-speed delta robot)."""

    # State: [belt_speed_ms, item_pos_xyz, item_class_id, item_weight_g]
    max_state_dim: int = 6

    # Action: [delta_x, delta_y, delta_z]
    max_action_dim: int = 3

    # 4-step horizon @ 60 Hz → 67 ms lookahead (ultra-short for conveyor speed)
    action_horizon: int = 4

    # Reduced DiT layers for <8ms latency budget
    num_diffusion_layers: int = 16  # vs standard 32

    # 2-step denoising inference (vs standard 4) for latency
    num_inference_steps: int = 2

    # Reduced hidden size for speed
    hidden_size: int = 768  # vs default 1024

    tune_llm: bool = False
    tune_visual: bool = False
    tune_projector: bool = True
    tune_diffusion_model: bool = True


# ---------------------------------------------------------------------------
# ELLOBOT-GUARD
# Security AMR: PTZ thermal+RGB + 2D LiDAR + gas sensors | 5-DOF | 8-step
# Target: TensorRT INT8 on Orin Nano, <50ms (non-latency-critical)
# ---------------------------------------------------------------------------
@dataclass
class Gr00tN1d6GuardConfig(Gr00tN1d6EllobotBaseConfig):
    """GR00T config for ELLOBOT-GUARD (security patrol AMR)."""

    # State: [pose_xy, yaw_sin, yaw_cos, gas_co_ppm, gas_co2_ppm,
    #          gas_voc_ppb, smoke_level, temperature_c, humidity_pct]
    max_state_dim: int = 10

    # Action: [vx, vy, yaw_rate, ptz_pan_delta, ptz_tilt_delta]
    max_action_dim: int = 5

    # 8-step horizon @ 10 Hz → 0.8 s lookahead
    action_horizon: int = 8

    # Full 32 DiT layers — anomaly detection needs rich representations
    num_diffusion_layers: int = 32

    tune_llm: bool = False
    tune_visual: bool = False
    tune_projector: bool = True
    tune_diffusion_model: bool = True


# ---------------------------------------------------------------------------
# Registry: EmbodimentTag → Config class
# ---------------------------------------------------------------------------
ELLOBOT_CONFIGS: dict[EmbodimentTag, type[Gr00tN1d6EllobotBaseConfig]] = {
    EmbodimentTag.ELLOBOT_SCOUT:   Gr00tN1d6ScoutConfig,
    EmbodimentTag.ELLOBOT_CARRIER: Gr00tN1d6CarrierConfig,
    EmbodimentTag.ELLOBOT_PICKER:  Gr00tN1d6PickerConfig,
    EmbodimentTag.ELLOBOT_COUNTER: Gr00tN1d6CounterConfig,
    EmbodimentTag.ELLOBOT_SORTER:  Gr00tN1d6SorterConfig,
    EmbodimentTag.ELLOBOT_GUARD:   Gr00tN1d6GuardConfig,
}


def get_ellobot_config(embodiment_tag: EmbodimentTag) -> Gr00tN1d6EllobotBaseConfig:
    """Return a fresh config instance for the given ELLOBOT embodiment."""
    if embodiment_tag not in ELLOBOT_CONFIGS:
        raise ValueError(
            f"No ELLOBOT config registered for {embodiment_tag}. "
            f"Available: {list(ELLOBOT_CONFIGS.keys())}"
        )
    return ELLOBOT_CONFIGS[embodiment_tag]()
