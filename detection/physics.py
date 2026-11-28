"""Layer 3: Physics-based mass balance detector per hydraulic zone."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from config import PHYSICS_SEVERE_VIOLATION, PHYSICS_TOLERANCE
from detection import LayerResult
from simulator.network import SENSOR_SPECS, ZONE_BALANCES, ZoneBalanceSpec


class PhysicsDetector:
    """Checks inflow = outflow + consumption + leakage tolerance per zone."""

    def __init__(
        self,
        sensor_ids: List[str] | None = None,
        zone_balances: Dict[str, ZoneBalanceSpec] | None = None,
        tolerance: float = PHYSICS_TOLERANCE,
        severe_violation: float = PHYSICS_SEVERE_VIOLATION,
    ) -> None:
        self.sensor_ids = list(sensor_ids or SENSOR_SPECS.keys())
        self.zone_balances = dict(zone_balances or ZONE_BALANCES)
        self.tolerance = tolerance
        self.severe_violation = severe_violation

        # Map each flow sensor to the zones whose mass balance it participates in
        self._sensor_zones: Dict[str, List[str]] = {sid: [] for sid in self.sensor_ids}
        for zid, spec in self.zone_balances.items():
            for sid in (*spec.inflows, *spec.outflows, *spec.consumptions):
                if sid in self._sensor_zones:
                    self._sensor_zones[sid].append(zid)

    def evaluate_zones(self, reading: Dict[str, float]) -> Dict[str, LayerResult]:
        """Compute mass balance score and violation percentage for each zone."""
        zone_results: Dict[str, LayerResult] = {}
        for zid, spec in self.zone_balances.items():
            inflow = sum(float(reading[s]) for s in spec.inflows)
            out_and_cons = sum(float(reading[s]) for s in (*spec.outflows, *spec.consumptions))
            denom = max(inflow, out_and_cons, 1e-6)
            # Ground truth expects inflow - out_and_cons in [0, ~3%]; large positive or negative is violation
            signed_diff = (inflow - out_and_cons) / denom
            abs_diff = abs(signed_diff)

            # Leakage > 0 up to ~3% is normal; negative balance (consumption > inflow) is even tighter
            eff_tol = self.tolerance if signed_diff >= 0 else self.tolerance * 0.7
            if abs_diff <= eff_tol:
                score = 1.0
                reason = "Normal"
            else:
                score = float(
                    np.clip(
                        1.0 - (abs_diff - eff_tol) / (self.severe_violation - eff_tol),
                        0.0,
                        1.0,
                    )
                )
                reason = (
                    f"Zone {zid} mass balance violated by {abs_diff * 100.0:.1f}% "
                    f"(inflow={inflow:.1f}, out+cons={out_and_cons:.1f})"
                )

            zone_results[zid] = LayerResult(
                score=score,
                reason=reason,
                metric_value=abs_diff * 100.0,
                expected_value=inflow,
            )
        return zone_results

    def score_step(self, reading: Dict[str, float]) -> Dict[str, LayerResult]:
        """Map zone mass-balance scores onto individual sensors."""
        zone_results = self.evaluate_zones(reading)
        sensor_results: Dict[str, LayerResult] = {}
        for sid in self.sensor_ids:
            zones = self._sensor_zones.get(sid, [])
            if not zones:
                sensor_results[sid] = LayerResult(score=1.0, reason="Normal", metric_value=0.0)
                continue
            # Worst zone violation that this sensor participates in
            worst = min((zone_results[z] for z in zones), key=lambda r: r.score)
            sensor_results[sid] = worst
        return sensor_results
