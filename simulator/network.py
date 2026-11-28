"""20-sensor water distribution network graph and normal data generator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from config import DEFAULT_LEAKAGE_RATE, MINUTES_PER_DAY, RANDOM_SEED


@dataclass(frozen=True)
class SensorSpec:
    """Metadata and graph neighbors for a single network sensor."""

    sensor_id: str
    zone: str
    kind: str  # "flow", "pressure", or "tank_level"
    unit: str
    role: str  # "source", "inflow", "outflow", "consumer", "trunk", "tank"
    neighbors: Tuple[str, ...]
    nominal_noise_std: float


@dataclass(frozen=True)
class ZoneBalanceSpec:
    """Mass balance equation definition for a hydraulic zone."""

    zone_id: str
    inflows: Tuple[str, ...]
    outflows: Tuple[str, ...]
    consumptions: Tuple[str, ...]


SENSOR_SPECS: Dict[str, SensorSpec] = {
    # Zone Z0: Source & Main Manifold
    "F-SRC": SensorSpec(
        "F-SRC", "Z0", "flow", "L/min", "source",
        ("F-Z1-IN", "F-Z2-IN", "P-SRC", "L-T1"), 7.0,
    ),
    "P-SRC": SensorSpec(
        "P-SRC", "Z0", "pressure", "bar", "source",
        ("F-SRC", "P-T1", "P-Z1-A", "P-Z2-A"), 0.025,
    ),
    "L-T1": SensorSpec(
        "L-T1", "Z0", "tank_level", "%", "tank",
        ("F-SRC", "P-SRC", "P-T1"), 0.12,
    ),
    "P-T1": SensorSpec(
        "P-T1", "Z0", "pressure", "bar", "trunk",
        ("P-SRC", "L-T1", "P-Z1-A"), 0.025,
    ),
    # Zone Z1: Upper Residential
    "F-Z1-IN": SensorSpec(
        "F-Z1-IN", "Z1", "flow", "L/min", "inflow",
        ("F-SRC", "F-Z1-OUT", "F-Z1-C1", "F-Z1-C2", "P-Z1-A"), 4.0,
    ),
    "F-Z1-OUT": SensorSpec(
        "F-Z1-OUT", "Z1", "flow", "L/min", "outflow",
        ("F-Z1-IN", "F-Z3-IN", "P-Z1-B"), 2.2,
    ),
    "F-Z1-C1": SensorSpec(
        "F-Z1-C1", "Z1", "flow", "L/min", "consumer",
        ("F-Z1-IN", "F-Z1-C2", "P-Z1-A"), 1.5,
    ),
    "F-Z1-C2": SensorSpec(
        "F-Z1-C2", "Z1", "flow", "L/min", "consumer",
        ("F-Z1-IN", "F-Z1-C1", "P-Z1-B"), 1.2,
    ),
    "P-Z1-A": SensorSpec(
        "P-Z1-A", "Z1", "pressure", "bar", "trunk",
        ("P-SRC", "P-T1", "P-Z1-B", "F-Z1-IN"), 0.025,
    ),
    "P-Z1-B": SensorSpec(
        "P-Z1-B", "Z1", "pressure", "bar", "trunk",
        ("P-Z1-A", "P-Z3-A", "F-Z1-OUT"), 0.025,
    ),
    # Zone Z2: Central Commercial
    "F-Z2-IN": SensorSpec(
        "F-Z2-IN", "Z2", "flow", "L/min", "inflow",
        ("F-SRC", "F-Z2-C1", "F-Z2-C2", "P-Z2-A"), 3.0,
    ),
    "F-Z2-C1": SensorSpec(
        "F-Z2-C1", "Z2", "flow", "L/min", "consumer",
        ("F-Z2-IN", "F-Z2-C2", "P-Z2-A"), 1.8,
    ),
    "F-Z2-C2": SensorSpec(
        "F-Z2-C2", "Z2", "flow", "L/min", "consumer",
        ("F-Z2-IN", "F-Z2-C1", "P-Z2-B"), 1.4,
    ),
    "P-Z2-A": SensorSpec(
        "P-Z2-A", "Z2", "pressure", "bar", "trunk",
        ("P-SRC", "P-Z2-B", "F-Z2-IN"), 0.025,
    ),
    "P-Z2-B": SensorSpec(
        "P-Z2-B", "Z2", "pressure", "bar", "trunk",
        ("P-Z2-A", "F-Z2-C2", "F-Z2-IN"), 0.025,
    ),
    # Zone Z3: South Industrial & Buffer Tank
    "F-Z3-IN": SensorSpec(
        "F-Z3-IN", "Z3", "flow", "L/min", "inflow",
        ("F-Z1-OUT", "F-Z3-C1", "F-Z3-C2", "P-Z3-A"), 2.2,
    ),
    "F-Z3-C1": SensorSpec(
        "F-Z3-C1", "Z3", "flow", "L/min", "consumer",
        ("F-Z3-IN", "F-Z3-C2", "P-Z3-A"), 1.3,
    ),
    "F-Z3-C2": SensorSpec(
        "F-Z3-C2", "Z3", "flow", "L/min", "consumer",
        ("F-Z3-IN", "F-Z3-C1", "L-T2"), 1.0,
    ),
    "P-Z3-A": SensorSpec(
        "P-Z3-A", "Z3", "pressure", "bar", "trunk",
        ("P-Z1-B", "F-Z3-IN", "L-T2"), 0.025,
    ),
    "L-T2": SensorSpec(
        "L-T2", "Z3", "tank_level", "%", "tank",
        ("F-Z3-IN", "P-Z3-A", "F-Z3-C2"), 0.12,
    ),
}


ZONE_BALANCES: Dict[str, ZoneBalanceSpec] = {
    "Z0": ZoneBalanceSpec("Z0", inflows=("F-SRC",), outflows=("F-Z1-IN", "F-Z2-IN"), consumptions=()),
    "Z1": ZoneBalanceSpec("Z1", inflows=("F-Z1-IN",), outflows=("F-Z1-OUT",), consumptions=("F-Z1-C1", "F-Z1-C2")),
    "Z2": ZoneBalanceSpec("Z2", inflows=("F-Z2-IN",), outflows=(), consumptions=("F-Z2-C1", "F-Z2-C2")),
    "Z3": ZoneBalanceSpec("Z3", inflows=("F-Z3-IN",), outflows=(), consumptions=("F-Z3-C1", "F-Z3-C2")),
}


def diurnal_demand_factor(minute_of_day: float) -> float:
    """Smooth daily water demand multiplier with morning (~08:00) and evening (~19:00) peaks."""
    m = minute_of_day % MINUTES_PER_DAY
    morning_peak = 0.45 * np.exp(-0.5 * ((m - 480.0) / 110.0) ** 2)
    evening_peak = 0.55 * np.exp(-0.5 * ((m - 1140.0) / 135.0) ** 2)
    night_dip = -0.32 * np.exp(-0.5 * ((m - 180.0) / 120.0) ** 2)
    return float(0.95 + morning_peak + evening_peak + night_dip)


class WaterNetworkSimulator:
    """Simulates a 20-sensor water distribution network obeying mass balance."""

    def __init__(self, seed: int = RANDOM_SEED, leakage_rate: float = DEFAULT_LEAKAGE_RATE) -> None:
        if not 0.0 <= leakage_rate < 0.03:
            raise ValueError("leakage_rate must be in [0.0, 0.03)")
        self.seed = seed
        self.leakage_rate = leakage_rate
        self.specs: Dict[str, SensorSpec] = SENSOR_SPECS
        self.zone_balances: Dict[str, ZoneBalanceSpec] = ZONE_BALANCES
        self.sensor_ids: List[str] = list(SENSOR_SPECS.keys())
        self.rng = np.random.default_rng(seed)

        # Tank state variables (%) using exact 24h periodic storage integral + AR(1) wander
        diurnals = np.array([diurnal_demand_factor(m) for m in range(MINUTES_PER_DAY)], dtype=float)
        mean_d = float(np.mean(diurnals))
        storage_wave = np.cumsum(mean_d - diurnals)
        # Center around 0 and scale to realistic +-12% diurnal tank swing
        storage_wave = storage_wave - float(np.mean(storage_wave))
        max_amp = max(float(np.max(np.abs(storage_wave))), 1e-6)
        self._tank1_curve = 72.0 + 11.0 * (storage_wave / max_amp)
        self._tank2_curve = 68.0 + 13.0 * (storage_wave / max_amp)
        self._tank1_offset = 0.0
        self._tank2_offset = 0.0

    def reset(self, seed: Optional[int] = None) -> None:
        """Reset RNG and internal tank states for reproducible runs."""
        if seed is not None:
            self.seed = seed
        self.rng = np.random.default_rng(self.seed)
        self._tank1_offset = 0.0
        self._tank2_offset = 0.0

    def get_neighbors(self, sensor_id: str) -> List[str]:
        """Return topological neighbor sensor IDs for a given sensor."""
        return list(self.specs[sensor_id].neighbors)

    def _compute_true_state(self, minute: int) -> Dict[str, float]:
        """Compute noiseless ground-truth physical state at simulated minute."""
        d_res = diurnal_demand_factor(minute)
        d_comm = diurnal_demand_factor(minute - 45.0)  # commercial peaks slightly later

        # Slight realistic stochastic demand jitter per minute
        j = lambda s: float(1.0 + self.rng.normal(0.0, s))
        c11 = 180.0 * d_res * j(0.005)
        c12 = 140.0 * d_res * j(0.005)
        c21 = 220.0 * d_comm * j(0.005)
        c22 = 160.0 * d_res * j(0.005)
        c31 = 150.0 * d_res * j(0.005)
        c32 = 110.0 * d_comm * j(0.005)

        # Small physical leakage (<3%) per zone
        leak_z3 = float(np.clip(self.leakage_rate + self.rng.normal(0.0, 0.002), 0.005, 0.026))
        leak_z1 = float(np.clip(self.leakage_rate + self.rng.normal(0.0, 0.002), 0.005, 0.026))
        leak_z2 = float(np.clip(self.leakage_rate + self.rng.normal(0.0, 0.002), 0.005, 0.026))
        leak_z0 = float(np.clip(self.leakage_rate * 0.7 + self.rng.normal(0.0, 0.0015), 0.003, 0.022))

        f_z3_in = (c31 + c32) / (1.0 - leak_z3)
        f_z1_out = f_z3_in / (1.0 - 0.004)  # minimal trunk line loss between Z1 and Z3
        f_z1_in = (f_z1_out + c11 + c12) / (1.0 - leak_z1)
        f_z2_in = (c21 + c22) / (1.0 - leak_z2)
        f_src = (f_z1_in + f_z2_in) / (1.0 - leak_z0)

        # Update balancing tank levels from periodic storage curve + small AR(1) flow-coupled wander
        m_idx = minute % MINUTES_PER_DAY
        self._tank1_offset = 0.92 * self._tank1_offset + float(self.rng.normal(0.0, 0.04))
        self._tank2_offset = 0.92 * self._tank2_offset + float(self.rng.normal(0.0, 0.05))
        tank1 = float(np.clip(self._tank1_curve[m_idx] + self._tank1_offset, 45.0, 92.0))
        tank2 = float(np.clip(self._tank2_curve[m_idx] + self._tank2_offset, 45.0, 92.0))

        # Pressures derived from hydraulic head loss
        p_src = 4.85 - 0.00035 * (f_src - 1000.0)
        p_t1 = 4.55 + 0.012 * (tank1 - 72.0) - 0.0002 * (f_src - 1000.0)
        p_z1_a = p_src - 0.35 - 0.00045 * f_z1_in
        p_z1_b = p_z1_a - 0.25 - 0.00040 * f_z1_out
        p_z2_a = p_src - 0.45 - 0.00055 * f_z2_in
        p_z2_b = p_z2_a - 0.30 - 0.00050 * c22
        p_z3_a = p_z1_b - 0.30 - 0.00040 * f_z3_in

        return {
            "F-SRC": f_src,
            "P-SRC": p_src,
            "L-T1": tank1,
            "P-T1": p_t1,
            "F-Z1-IN": f_z1_in,
            "F-Z1-OUT": f_z1_out,
            "F-Z1-C1": c11,
            "F-Z1-C2": c12,
            "P-Z1-A": p_z1_a,
            "P-Z1-B": p_z1_b,
            "F-Z2-IN": f_z2_in,
            "F-Z2-C1": c21,
            "F-Z2-C2": c22,
            "P-Z2-A": p_z2_a,
            "P-Z2-B": p_z2_b,
            "F-Z3-IN": f_z3_in,
            "F-Z3-C1": c31,
            "F-Z3-C2": c32,
            "P-Z3-A": p_z3_a,
            "L-T2": tank2,
        }

    def step(self, minute: int) -> Dict[str, float]:
        """Generate one noisy sensor reading vector for the given minute."""
        true_state = self._compute_true_state(minute)
        observed: Dict[str, float] = {}
        for sid, val in true_state.items():
            noise = float(self.rng.normal(0.0, self.specs[sid].nominal_noise_std))
            observed[sid] = max(0.0, val + noise)
        return observed

    def simulate(self, n_minutes: int, start_minute: int = 0) -> pd.DataFrame:
        """Simulate `n_minutes` of clean network telemetry (1 row per minute)."""
        rows = []
        for offset in range(n_minutes):
            t = start_minute + offset
            reading = self.step(t)
            reading["minute"] = t
            rows.append(reading)
        df = pd.DataFrame(rows)
        cols = ["minute"] + self.sensor_ids
        return df[cols]
