"""Layer 4: Prediction residual detector using diurnal baseline + CUSUM/EWMA."""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from config import (
    MINUTES_PER_DAY,
    PRED_CUSUM_H_HARD,
    PRED_CUSUM_H_SOFT,
    PRED_CUSUM_K,
    PRED_EWMA_ALPHA,
)
from detection import LayerResult


class PredictionDetector:
    """Forecasts expected reading and tracks residuals with two-sided CUSUM + EWMA."""

    def __init__(
        self,
        sensor_ids: List[str],
        ewma_alpha: float = PRED_EWMA_ALPHA,
        cusum_k: float = PRED_CUSUM_K,
        cusum_h_soft: float = PRED_CUSUM_H_SOFT,
        cusum_h_hard: float = PRED_CUSUM_H_HARD,
    ) -> None:
        self.sensor_ids = list(sensor_ids)
        self.ewma_alpha = ewma_alpha
        self.cusum_k = cusum_k
        self.cusum_h_soft = cusum_h_soft
        self.cusum_h_hard = cusum_h_hard

        # Learned diurnal curve per sensor (length MINUTES_PER_DAY) or fallback constant
        self._seasonal_curve: Dict[str, np.ndarray] = {}
        self._resid_std: Dict[str, float] = {}
        self._has_full_day = False

        # Online state
        self._s_pos: Dict[str, float] = {sid: 0.0 for sid in self.sensor_ids}
        self._s_neg: Dict[str, float] = {sid: 0.0 for sid in self.sensor_ids}
        self._ewma_abs: Dict[str, float] = {sid: 0.0 for sid in self.sensor_ids}

    def fit(self, baseline_df: pd.DataFrame) -> None:
        """Fit smooth diurnal baseline forecast per sensor from clean history."""
        self._seasonal_curve.clear()
        self._resid_std.clear()

        minutes = baseline_df["minute"].to_numpy(dtype=int) % MINUTES_PER_DAY
        unique_bins = len(np.unique(minutes))
        self._has_full_day = unique_bins >= 1200

        for sid in self.sensor_ids:
            vals = baseline_df[sid].to_numpy(dtype=float)
            if self._has_full_day:
                # Build minute-of-day lookup and smooth with circular rolling window
                curve = np.zeros(MINUTES_PER_DAY, dtype=float)
                counts = np.zeros(MINUTES_PER_DAY, dtype=float)
                for m, v in zip(minutes, vals):
                    curve[m] += v
                    counts[m] += 1.0
                # Fill any unvisited minute linearly
                valid = counts > 0
                if np.all(valid):
                    curve = curve / counts
                else:
                    idx = np.arange(MINUTES_PER_DAY)
                    curve = np.interp(idx, idx[valid], curve[valid] / counts[valid])

                # Circular smoothing (radius 7 min)
                pad = 7
                ext = np.concatenate([curve[-pad:], curve, curve[:pad]])
                kernel = np.ones(2 * pad + 1) / (2 * pad + 1)
                smooth = np.convolve(ext, kernel, mode="valid")
                self._seasonal_curve[sid] = smooth

                preds = smooth[minutes]
                resids = vals - preds
                mean_abs = max(float(np.mean(np.abs(vals))), 1.0)
                self._resid_std[sid] = max(float(np.std(resids)), 0.015 * mean_abs, 1e-3)
            else:
                # Partial-day fallback: store baseline mean and diff-scaled std
                mean_v = float(np.mean(vals))
                self._seasonal_curve[sid] = np.full(MINUTES_PER_DAY, mean_v, dtype=float)
                self._resid_std[sid] = max(float(np.std(vals)), 0.015 * abs(mean_v), 1e-2)

        self.reset_state()

    def reset_state(self) -> None:
        """Reset CUSUM and EWMA accumulators."""
        for sid in self.sensor_ids:
            self._s_pos[sid] = 0.0
            self._s_neg[sid] = 0.0
            self._ewma_abs[sid] = 0.0

    def forecast(self, minute: int, sid: str) -> float:
        """Return baseline predicted value for `sid` at `minute`."""
        curve = self._seasonal_curve.get(sid)
        if curve is None:
            return 0.0
        return float(curve[minute % MINUTES_PER_DAY])

    def score_step(self, minute: int, reading: Dict[str, float]) -> Dict[str, LayerResult]:
        """Update CUSUM/EWMA state and return prediction consistency scores."""
        results: Dict[str, LayerResult] = {}
        for sid in self.sensor_ids:
            actual = float(reading[sid])
            pred = self.forecast(minute, sid)
            sigma = self._resid_std.get(sid, 1.0)
            z_res = (actual - pred) / sigma

            # Two-sided CUSUM with cap so sensor can recover smoothly post-attack
            self._s_pos[sid] = min(16.0, max(0.0, self._s_pos[sid] + z_res - self.cusum_k))
            self._s_neg[sid] = min(16.0, max(0.0, self._s_neg[sid] - z_res - self.cusum_k))
            cusum_stat = max(self._s_pos[sid], self._s_neg[sid])

            # EWMA of absolute standardized residual catches fast jumps immediately
            self._ewma_abs[sid] = self.ewma_alpha * abs(z_res) + (1.0 - self.ewma_alpha) * self._ewma_abs[sid]

            # Combine CUSUM (catches slow drift) and EWMA (catches rapid bias)
            if cusum_stat <= self.cusum_h_soft:
                cusum_score = 1.0
            else:
                cusum_score = float(
                    np.clip(
                        1.0 - (cusum_stat - self.cusum_h_soft) / (self.cusum_h_hard - self.cusum_h_soft),
                        0.0,
                        1.0,
                    )
                )

            if self._ewma_abs[sid] <= 2.4:
                ewma_score = 1.0
            else:
                ewma_score = float(np.clip(1.0 - (self._ewma_abs[sid] - 2.4) / 3.5, 0.0, 1.0))

            score = min(cusum_score, ewma_score)
            if score < 0.8:
                rel_dev = ((actual - pred) / max(abs(pred), 1e-6)) * 100.0
                reason = (
                    f"Prediction drift/residual on {sid} "
                    f"(CUSUM={cusum_stat:.1f}, residual={rel_dev:+.1f}% vs forecast {pred:.2f})"
                )
            else:
                reason = "Normal"

            results[sid] = LayerResult(
                score=score,
                reason=reason,
                metric_value=cusum_stat,
                expected_value=pred,
            )
        return results
