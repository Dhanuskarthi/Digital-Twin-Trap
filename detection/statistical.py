"""Layer 1: Statistical anomaly detection (rolling z-score, IsolationForest, flatline)."""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from config import FLATLINE_STD_EPS, FLATLINE_WINDOW, RANDOM_SEED, STAT_ROLLING_WINDOW
from detection import LayerResult


class StatisticalDetector:
    """Evaluates each sensor against its own historical distribution and recent window."""

    def __init__(
        self,
        sensor_ids: List[str],
        window_size: int = STAT_ROLLING_WINDOW,
        flatline_window: int = FLATLINE_WINDOW,
        seed: int = RANDOM_SEED,
    ) -> None:
        self.sensor_ids = list(sensor_ids)
        self.window_size = window_size
        self.flatline_window = flatline_window
        self.seed = seed

        self._history: Dict[str, Deque[float]] = {
            sid: deque(maxlen=max(window_size, flatline_window) + 1) for sid in self.sensor_ids
        }
        self._models: Dict[str, IsolationForest] = {}
        self._baseline_diff_std: Dict[str, float] = {}
        self._if_raw_min: Dict[str, float] = {}
        self._is_fitted = False

    def _extract_features(self, series: np.ndarray) -> np.ndarray:
        """Diurnal-invariant local dynamics features: [delta_1, dev_from_5, local_std_5]."""
        n = len(series)
        feats = np.zeros((n, 3), dtype=float)
        for i in range(n):
            d1 = series[i] - series[i - 1] if i >= 1 else 0.0
            start5 = max(0, i - 5)
            prev5 = series[start5:i] if i > 0 else series[0:1]
            dev5 = series[i] - float(np.mean(prev5))
            win5 = series[max(0, i - 4) : i + 1]
            std5 = float(np.std(win5)) if len(win5) >= 2 else 0.0
            feats[i] = [d1, dev5, std5]
        return feats

    def fit(self, baseline_df: pd.DataFrame) -> None:
        """Fit per-sensor IsolationForest models on clean baseline telemetry."""
        self._models.clear()
        self._baseline_diff_std.clear()
        self._if_raw_min.clear()

        for sid in self.sensor_ids:
            vals = baseline_df[sid].to_numpy(dtype=float)
            diffs = np.diff(vals)
            self._baseline_diff_std[sid] = max(float(np.std(diffs)), 1e-4)

            feats = self._extract_features(vals)
            # Drop first few warmup samples
            train_feats = feats[5:] if len(feats) > 10 else feats
            model = IsolationForest(
                n_estimators=25,
                max_samples=min(256, len(train_feats)),
                contamination=0.01,
                random_state=self.seed,
            )
            model.fit(train_feats)
            self._models[sid] = model
            dec = model.decision_function(train_feats)
            self._if_raw_min[sid] = float(np.percentile(dec, 1))

        self.reset_state(seed_df=None)
        self._is_fitted = True

    def reset_state(self, seed_df: pd.DataFrame | None = None) -> None:
        """Reset rolling buffers, optionally seeding from tail of clean baseline."""
        for sid in self.sensor_ids:
            self._history[sid].clear()
            if seed_df is not None and sid in seed_df.columns:
                tail = seed_df[sid].tail(self.window_size).to_numpy(dtype=float)
                for v in tail:
                    self._history[sid].append(float(v))

    def score_step(self, reading: Dict[str, float]) -> Dict[str, LayerResult]:
        """Score all sensors for a single minute reading."""
        results: Dict[str, LayerResult] = {}
        for sid in self.sensor_ids:
            val = float(reading[sid])
            hist = self._history[sid]
            prior = np.array(hist, dtype=float)
            hist.append(val)

            if len(prior) < 5:
                results[sid] = LayerResult(score=1.0, reason="Warmup", metric_value=0.0)
                continue

            # 1. Flatline check (variance ~ 0 over last flatline_window readings)
            recent_full = np.array(hist, dtype=float)[-self.flatline_window :]
            flat_std = float(np.std(recent_full))
            if len(recent_full) >= self.flatline_window and flat_std < FLATLINE_STD_EPS:
                results[sid] = LayerResult(
                    score=0.05,
                    reason=f"Flatline detected on {sid} (std={flat_std:.5f} over {self.flatline_window} min)",
                    metric_value=flat_std,
                )
                continue

            # 2. Rolling z-score against prior window
            mean_p = float(np.mean(prior[-self.window_size :]))
            std_p = max(float(np.std(prior[-self.window_size :])), self._baseline_diff_std.get(sid, 0.05) * 1.5)
            z = abs(val - mean_p) / std_p
            if z <= 3.2:
                z_score = 1.0
            elif z >= 6.8:
                z_score = 0.0
            else:
                z_score = 1.0 - (z - 3.2) / (6.8 - 3.2)

            # 3. IsolationForest on local dynamics (fast-path skips sklearn overhead inside tight normal core)
            if_score = 1.0
            diff_std = self._baseline_diff_std.get(sid, 0.05)
            d1 = val - float(prior[-1])
            dev5 = val - float(np.mean(prior[-5:]))
            std5 = float(np.std(recent_full[-5:]))
            if (
                self._is_fitted
                and sid in self._models
                and (z > 1.8 or abs(d1) > 2.4 * diff_std or abs(dev5) > 2.4 * diff_std or std5 < 0.2 * diff_std)
            ):
                dec = float(self._models[sid].decision_function([[d1, dev5, std5]])[0])
                # dec >= 0 is inlier; negative is outlier
                if dec < -0.04:
                    if_score = float(np.clip(1.0 + (dec + 0.04) / 0.16, 0.0, 1.0))

            combined = float(np.clip(min(z_score, 0.4 * z_score + 0.6 * if_score), 0.0, 1.0))
            if combined < 0.8:
                reason = f"Statistical anomaly on {sid} (z={z:.2f}, IF_score={if_score:.2f})"
            else:
                reason = "Normal"
            results[sid] = LayerResult(
                score=combined,
                reason=reason,
                metric_value=float(z),
                expected_value=mean_p,
            )
        return results
