"""Tests for the water distribution network simulator."""

from __future__ import annotations

import numpy as np

from config import MAX_ALLOWED_LEAKAGE
from simulator.network import SENSOR_SPECS, ZONE_BALANCES, WaterNetworkSimulator, diurnal_demand_factor


def test_network_has_20_sensors_and_neighbors() -> None:
    sim = WaterNetworkSimulator(seed=42)
    assert len(sim.sensor_ids) == 20
    for sid in sim.sensor_ids:
        neighbors = sim.get_neighbors(sid)
        assert len(neighbors) >= 2
        for nb in neighbors:
            assert nb in SENSOR_SPECS
            assert nb != sid


def test_simulation_reproducibility_and_shape() -> None:
    sim_a = WaterNetworkSimulator(seed=123)
    sim_b = WaterNetworkSimulator(seed=123)
    df_a = sim_a.simulate(120)
    df_b = sim_b.simulate(120)
    assert df_a.shape == (120, 21)
    assert df_a.equals(df_b)


def test_diurnal_peaks_exist() -> None:
    night = diurnal_demand_factor(180)   # 03:00
    morning = diurnal_demand_factor(480) # 08:00
    evening = diurnal_demand_factor(1140)# 19:00
    assert morning > night
    assert evening > night


def test_mass_balance_physics_holds() -> None:
    sim = WaterNetworkSimulator(seed=42)
    df = sim.simulate(240, start_minute=360)
    for zone_id, spec in ZONE_BALANCES.items():
        inflow = df[list(spec.inflows)].sum(axis=1)
        out_and_cons = df[list(spec.outflows) + list(spec.consumptions)].sum(axis=1)
        rel_diff = (inflow - out_and_cons) / inflow
        mean_leak = float(np.mean(rel_diff))
        # Mean leakage should match ~1.5% and stay well below 3%
        assert 0.0 <= mean_leak < MAX_ALLOWED_LEAKAGE, f"Zone {zone_id} mean leak={mean_leak:.4f}"
