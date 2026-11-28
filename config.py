"""Central configuration for TwinGuard."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


RANDOM_SEED: int = 42

# Simulation defaults
MINUTES_PER_DAY: int = 1440
DEFAULT_BASELINE_MINUTES: int = 360  # 6 hours of clean history for fitting detectors
DEFAULT_LEAKAGE_RATE: float = 0.015  # 1.5% baseline network leakage (<3%)
MAX_ALLOWED_LEAKAGE: float = 0.03    # 3% ground-truth physical leakage ceiling

# Detection layer weights (must sum to 1.0)
LAYER_WEIGHTS: Dict[str, float] = {
    "statistical": 0.25,
    "spatial": 0.25,
    "physics": 0.25,
    "prediction": 0.25,
}

# Statistical detector settings
STAT_ROLLING_WINDOW: int = 20
STAT_ZSCORE_SOFT: float = 2.5
STAT_ZSCORE_HARD: float = 5.5
FLATLINE_WINDOW: int = 6
FLATLINE_STD_EPS: float = 1e-4

# Spatial detector settings
SPATIAL_MIN_RESIDUAL_REL: float = 0.04   # 4% relative deviation tolerance
SPATIAL_MAX_RESIDUAL_REL: float = 0.28   # 28% relative deviation -> score 0

# Physics (mass balance) detector settings
PHYSICS_TOLERANCE: float = 0.045         # 4.5% (3% leakage + sensor noise margin)
PHYSICS_SEVERE_VIOLATION: float = 0.22   # 22% imbalance -> score 0

# Prediction (CUSUM / EWMA) detector settings
PRED_EWMA_ALPHA: float = 0.25
PRED_CUSUM_K: float = 0.65               # slack in residual std units
PRED_CUSUM_H_SOFT: float = 3.0           # start penalizing score
PRED_CUSUM_H_HARD: float = 10.0          # score reaches 0

# Trust engine settings
TRUST_EMA_ALPHA: float = 0.35            # smoothing factor for trust updates
RECOVERY_REQUIRED_STEPS: int = 8         # consecutive healthy intervals to un-quarantine
SENSOR_QUARANTINE_THRESHOLD: float = 0.72
SENSOR_HEALTHY_THRESHOLD: float = 0.85

# Decision gate thresholds
GATE_TRUSTED_THRESHOLD: float = 0.80
GATE_DEGRADED_THRESHOLD: float = 0.50


@dataclass(frozen=True)
class TwinGuardConfig:
    """Runtime configuration container for TwinGuard."""

    seed: int = RANDOM_SEED
    layer_weights: Dict[str, float] = field(default_factory=lambda: dict(LAYER_WEIGHTS))
    trust_ema_alpha: float = TRUST_EMA_ALPHA
    recovery_steps: int = RECOVERY_REQUIRED_STEPS
    quarantine_threshold: float = SENSOR_QUARANTINE_THRESHOLD
    healthy_threshold: float = SENSOR_HEALTHY_THRESHOLD
    trusted_threshold: float = GATE_TRUSTED_THRESHOLD
    degraded_threshold: float = GATE_DEGRADED_THRESHOLD
    physics_tolerance: float = PHYSICS_TOLERANCE
