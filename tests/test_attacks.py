"""Tests for the cyber-physical attack injector."""

from __future__ import annotations

import numpy as np

from simulator.attacks import AttackEvent, AttackInjector
from simulator.network import WaterNetworkSimulator


def test_spike_attack_modifies_only_target_window() -> None:
    sim = WaterNetworkSimulator(seed=42)
    df = sim.simulate(80)
    ev = AttackEvent(attack_type="spike", target="P-Z2-B", start_time=40, duration=10, magnitude=0.5)
    injector = AttackInjector([ev])
    atk_df = injector.apply_dataframe(df)

    assert np.allclose(atk_df.loc[:39, "P-Z2-B"], df.loc[:39, "P-Z2-B"])
    assert np.allclose(atk_df.loc[40:49, "P-Z2-B"], df.loc[40:49, "P-Z2-B"] * 1.5)
    assert np.allclose(atk_df.loc[50:, "P-Z2-B"], df.loc[50:, "P-Z2-B"])
    assert np.allclose(atk_df["F-SRC"], df["F-SRC"])


def test_slow_drift_grows_monotonically_relative_to_clean() -> None:
    sim = WaterNetworkSimulator(seed=42)
    df = sim.simulate(60)
    ev = AttackEvent(attack_type="slow_drift", target="P-Z1-A", start_time=20, duration=20, drift_rate=0.01)
    atk_df = AttackInjector([ev]).apply_dataframe(df)

    rel_bias = (atk_df.loc[20:39, "P-Z1-A"] / df.loc[20:39, "P-Z1-A"]) - 1.0
    assert np.allclose(rel_bias.iloc[0], 0.01)
    assert np.allclose(rel_bias.iloc[-1], 0.20)
    assert np.all(np.diff(rel_bias) > 0)


def test_coordinated_fake_alters_zone_consumers_consistently() -> None:
    sim = WaterNetworkSimulator(seed=42)
    df = sim.simulate(50)
    ev = AttackEvent(attack_type="coordinated_fake", target="Z2", start_time=20, duration=10, magnitude=0.25)
    atk_df = AttackInjector([ev]).apply_dataframe(df)

    assert set(ev.affected_sensors()) == {"F-Z2-C1", "F-Z2-C2"}
    assert np.allclose(atk_df.loc[20:29, "F-Z2-C1"], df.loc[20:29, "F-Z2-C1"] * 1.25)
    assert np.allclose(atk_df.loc[20:29, "F-Z2-C2"], df.loc[20:29, "F-Z2-C2"] * 1.25)
    assert np.allclose(atk_df.loc[20:29, "F-Z2-IN"], df.loc[20:29, "F-Z2-IN"])


def test_flatline_attack_produces_zero_variance() -> None:
    sim = WaterNetworkSimulator(seed=42)
    df = sim.simulate(50)
    ev = AttackEvent(attack_type="flatline", target="F-Z1-C1", start_time=20, duration=15)
    atk_df = AttackInjector([ev]).apply_dataframe(df)

    stuck_slice = atk_df.loc[20:34, "F-Z1-C1"]
    assert float(stuck_slice.std()) < 1e-10
    assert float(stuck_slice.iloc[0]) == float(df.loc[19, "F-Z1-C1"])


def test_replay_attack_repeats_past_readings() -> None:
    sim = WaterNetworkSimulator(seed=42)
    df = sim.simulate(80)
    ev = AttackEvent(attack_type="replay", target="F-Z3-C1", start_time=50, duration=10, replay_lag=30)
    atk_df = AttackInjector([ev]).apply_dataframe(df)

    assert np.allclose(atk_df.loc[50:59, "F-Z3-C1"], df.loc[20:29, "F-Z3-C1"])
