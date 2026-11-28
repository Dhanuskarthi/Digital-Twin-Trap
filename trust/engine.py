"""Per-sensor and global twin trust engine with EMA smoothing and recovery hysteresis."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List

import numpy as np

from config import TwinGuardConfig
from detection import LayerResult


@dataclass
class TrustSnapshot:
    """Trust assessment at a single simulated minute."""

    minute: int
    global_trust: float
    sensor_trust: Dict[str, float]
    raw_sensor_scores: Dict[str, float]
    layer_scores: Dict[str, Dict[str, LayerResult]]  # sensor_id -> layer_name -> LayerResult
    quarantined_sensors: List[str]
    healthy_streaks: Dict[str, int] = field(default_factory=dict)


class TrustEngine:
    """Fuses 4 detection layers into smoothed per-sensor and global twin trust scores."""

    def __init__(self, sensor_ids: List[str], config: TwinGuardConfig | None = None) -> None:
        self.sensor_ids = list(sensor_ids)
        self.config = config or TwinGuardConfig()

        total_w = sum(self.config.layer_weights.values())
        if total_w <= 0:
            raise ValueError("Layer weights must sum to a positive number")
        self.weights: Dict[str, float] = {k: v / total_w for k, v in self.config.layer_weights.items()}

        self.sensor_trust: Dict[str, float] = {sid: 1.0 for sid in self.sensor_ids}
        self.quarantined: Dict[str, bool] = {sid: False for sid in self.sensor_ids}
        self.healthy_streak: Dict[str, int] = {sid: 0 for sid in self.sensor_ids}

    def reset(self) -> None:
        """Reset all sensors to fully trusted healthy state."""
        for sid in self.sensor_ids:
            self.sensor_trust[sid] = 1.0
            self.quarantined[sid] = False
            self.healthy_streak[sid] = 0

    def _fuse_sensor_layers(self, stat: float, spat: float, phys: float, pred: float) -> float:
        weighted = (
            self.weights.get("statistical", 0.25) * stat
            + self.weights.get("spatial", 0.25) * spat
            + self.weights.get("physics", 0.25) * phys
            + self.weights.get("prediction", 0.25) * pred
        )
        # If any layer reports a severe violation, ensure it pulls fused score down decisively
        worst = min(stat, spat, phys, pred)
        if worst < 0.25:
            return float(np.clip(0.60 * weighted + 0.40 * worst, 0.0, 1.0))
        if worst < 0.45:
            return float(np.clip(0.75 * weighted + 0.25 * worst, 0.0, 1.0))
        return float(np.clip(weighted, 0.0, 1.0))

    def _compute_global_trust(self) -> float:
        vals = sorted(self.sensor_trust.values())
        mean_all = float(np.mean(vals))
        min_one = vals[0]
        lowest_k = float(np.mean(vals[: min(3, len(vals))]))
        return float(np.clip(0.40 * mean_all + 0.35 * min_one + 0.25 * lowest_k, 0.0, 1.0))

    def update(
        self,
        minute: int,
        statistical: Dict[str, LayerResult],
        spatial: Dict[str, LayerResult],
        physics: Dict[str, LayerResult],
        prediction: Dict[str, LayerResult],
    ) -> TrustSnapshot:
        """Update per-sensor trust with smoothing + recovery hysteresis and return snapshot."""
        alpha = self.config.trust_ema_alpha
        raw_scores: Dict[str, float] = {}
        per_sensor_layers: Dict[str, Dict[str, LayerResult]] = {}

        for sid in self.sensor_ids:
            l_stat = statistical[sid]
            l_spat = spatial[sid]
            l_phys = physics[sid]
            l_pred = prediction[sid]

            per_sensor_layers[sid] = {
                "statistical": l_stat,
                "spatial": l_spat,
                "physics": l_phys,
                "prediction": l_pred,
            }

            raw = self._fuse_sensor_layers(l_stat.score, l_spat.score, l_phys.score, l_pred.score)
            raw_scores[sid] = raw
            prev = self.sensor_trust[sid]

            if self.quarantined[sid]:
                if raw >= self.config.healthy_threshold:
                    self.healthy_streak[sid] += 1
                    if self.healthy_streak[sid] >= self.config.recovery_steps:
                        # Recovery condition met: un-quarantine and resume gradual EMA rise
                        self.quarantined[sid] = False
                        self.sensor_trust[sid] = float(np.clip(alpha * raw + (1.0 - alpha) * prev, 0.0, 1.0))
                    else:
                        # Hold trust below quarantine exit until N consecutive healthy steps
                        self.sensor_trust[sid] = min(prev + 0.01, self.config.quarantine_threshold - 0.02)
                else:
                    self.healthy_streak[sid] = 0
                    self.sensor_trust[sid] = float(np.clip(alpha * raw + (1.0 - alpha) * prev, 0.0, 1.0))
            else:
                smoothed = float(np.clip(alpha * raw + (1.0 - alpha) * prev, 0.0, 1.0))
                self.sensor_trust[sid] = smoothed
                if smoothed < self.config.quarantine_threshold:
                    self.quarantined[sid] = True
                    self.healthy_streak[sid] = 0

        global_trust = self._compute_global_trust()
        quarantined_list = [sid for sid in self.sensor_ids if self.quarantined[sid]]

        return TrustSnapshot(
            minute=minute,
            global_trust=global_trust,
            sensor_trust=dict(self.sensor_trust),
            raw_sensor_scores=raw_scores,
            layer_scores=per_sensor_layers,
            quarantined_sensors=quarantined_list,
            healthy_streaks=dict(self.healthy_streak),
        )


class TwinGuardMonitor:
    """End-to-end orchestrator wiring the 4 detectors, trust engine, gate, and explainer."""

    def __init__(self, sensor_ids: List[str], config: TwinGuardConfig | None = None) -> None:
        from decision.gate import DecisionGate
        from detection.physics import PhysicsDetector
        from detection.prediction import PredictionDetector
        from detection.spatial import SpatialDetector
        from detection.statistical import StatisticalDetector
        from explain.explainer import AlertExplainer

        self.sensor_ids = list(sensor_ids)
        self.config = config or TwinGuardConfig()

        self.statistical = StatisticalDetector(self.sensor_ids, seed=self.config.seed)
        self.spatial = SpatialDetector(self.sensor_ids)
        self.physics = PhysicsDetector(self.sensor_ids, tolerance=self.config.physics_tolerance)
        self.prediction = PredictionDetector(self.sensor_ids)

        self.trust_engine = TrustEngine(self.sensor_ids, config=self.config)
        self.gate = DecisionGate(
            self.sensor_ids,
            config=self.config,
            neighbor_estimator=self.spatial.estimate_from_neighbors,
        )
        self.explainer = AlertExplainer()
        self._baseline_tail = None
        self._safe_defaults: Dict[str, float] = {}

    def fit(self, baseline_df) -> None:
        """Fit all baseline-dependent detection layers on clean historical telemetry."""
        self.statistical.fit(baseline_df)
        self.spatial.fit(baseline_df)
        self.prediction.fit(baseline_df)
        self._safe_defaults = {sid: float(baseline_df[sid].mean()) for sid in self.sensor_ids}
        self.reset_runtime()

    def reset_runtime(self) -> None:
        """Reset online state (buffers, CUSUM, trust, gate, alerts) keeping fitted models."""
        self.statistical.reset_state(None)
        self.prediction.reset_state()
        self.trust_engine.reset()
        self.gate.reset(safe_defaults=self._safe_defaults)
        self.explainer.reset()

    def process_step(self, minute: int, reading: Dict[str, float]):
        """Run one telemetry step through detection -> trust -> gate -> explainer."""
        l_stat = self.statistical.score_step(reading)
        l_spat = self.spatial.score_step(reading)
        l_phys = self.physics.score_step(reading)
        l_pred = self.prediction.score_step(minute, reading)

        snapshot = self.trust_engine.update(minute, l_stat, l_spat, l_phys, l_pred)
        decision = self.gate.evaluate(snapshot, reading)
        alerts = self.explainer.explain_step(snapshot, decision)
        return snapshot, decision, alerts

