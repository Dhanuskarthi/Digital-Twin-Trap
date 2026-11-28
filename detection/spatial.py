"""Layer 2: Spatial consistency detector using topological neighbor estimates."""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from config import SPATIAL_MAX_RESIDUAL_REL, SPATIAL_MIN_RESIDUAL_REL
from detection import LayerResult
from simulator.network import SENSOR_SPECS


class SpatialDetector:
    """Compares each sensor against robust consensus estimates from its neighbors."""

    def __init__(
        self,
        sensor_ids: List[str] | None = None,
        min_rel_tol: float = SPATIAL_MIN_RESIDUAL_REL,
        max_rel_err: float = SPATIAL_MAX_RESIDUAL_REL,
    ) -> None:
        self.sensor_ids = list(sensor_ids or SENSOR_SPECS.keys())
        self.min_rel_tol = min_rel_tol
        self.max_rel_err = max_rel_err
        # Per-neighbor 1D models (slope, intercept) + baseline residual scale
        self._pairwise_models: Dict[str, List[Tuple[str, float, float]]] = {}
        self._joint_models: Dict[str, Ridge] = {}
        self._sensor_scale: Dict[str, float] = {}
        self._noise_floor_rel: Dict[str, float] = {}

    def fit(self, baseline_df: pd.DataFrame) -> None:
        """Fit pairwise and joint Ridge neighbor estimators on clean data."""
        self._pairwise_models.clear()
        self._joint_models.clear()
        self._sensor_scale.clear()
        self._noise_floor_rel.clear()

        for sid in self.sensor_ids:
            y = baseline_df[sid].to_numpy(dtype=float)
            scale = max(float(np.mean(np.abs(y))), 1.0)
            self._sensor_scale[sid] = scale

            neighbors = list(SENSOR_SPECS[sid].neighbors)
            pair_list: List[Tuple[str, float, float]] = []
            preds = []
            for nb in neighbors:
                x = baseline_df[nb].to_numpy(dtype=float)
                # Simple regularized 1D linear fit y ~ a * x + b
                x_mean = float(np.mean(x))
                y_mean = float(np.mean(y))
                var_x = float(np.var(x))
                if var_x > 1e-8:
                    cov = float(np.mean((x - x_mean) * (y - y_mean)))
                    a = cov / (var_x + 1e-4)
                else:
                    a = 0.0
                b = y_mean - a * x_mean
                pair_list.append((nb, a, b))
                preds.append(a * x + b)

            self._pairwise_models[sid] = pair_list

            # Multi-neighbor Ridge model as backup
            X_nb = baseline_df[neighbors].to_numpy(dtype=float)
            ridge = Ridge(alpha=1.0)
            ridge.fit(X_nb, y)
            self._joint_models[sid] = ridge

            # Measure median-neighbor baseline error so noisy pairs get realistic tolerance
            med_pred = np.median(np.vstack(preds), axis=0)
            rel_errs = np.abs(y - med_pred) / scale
            p99_rel = float(np.percentile(rel_errs, 99))
            self._noise_floor_rel[sid] = max(self.min_rel_tol, p99_rel * 1.35)

    def estimate_from_neighbors(self, sid: str, reading: Dict[str, float]) -> float:
        """Return Byzantine-robust median estimate of `sid` from its neighbors."""
        pair_models = self._pairwise_models.get(sid)
        if not pair_models:
            return float(reading[sid])
        ests = [a * float(reading[nb]) + b for nb, a, b in pair_models]
        return float(np.median(ests))

    def score_step(self, reading: Dict[str, float]) -> Dict[str, LayerResult]:
        """Score spatial consistency for every sensor at one minute."""
        results: Dict[str, LayerResult] = {}
        for sid in self.sensor_ids:
            actual = float(reading[sid])
            expected = self.estimate_from_neighbors(sid, reading)
            scale = self._sensor_scale.get(sid, max(abs(expected), 1.0))
            rel_err = abs(actual - expected) / scale
            tol = self._noise_floor_rel.get(sid, self.min_rel_tol)
            hard = max(self.max_rel_err, tol + 0.16)

            if rel_err <= tol:
                score = 1.0
                reason = "Normal"
            else:
                score = float(np.clip(1.0 - (rel_err - tol) / (hard - tol), 0.0, 1.0))
                pct = rel_err * 100.0
                direction = "above" if actual >= expected else "below"
                reason = (
                    f"Sensor {sid} reads {pct:.1f}% {direction} neighbor estimate "
                    f"(actual={actual:.2f}, expected={expected:.2f})"
                )

            results[sid] = LayerResult(
                score=score,
                reason=reason,
                metric_value=rel_err * 100.0,
                expected_value=expected,
            )
        return results
