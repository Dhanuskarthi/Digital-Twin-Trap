"""End-to-end acceptance and benchmark tests."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from config import MINUTES_PER_DAY, TwinGuardConfig
from decision.gate import STATE_DEGRADED, STATE_TRUSTED, STATE_UNTRUSTED
from evaluation.benchmark import build_default_scenarios, run_benchmark
from simulator.attacks import AttackEvent, AttackInjector
from simulator.network import WaterNetworkSimulator
from trust.engine import TwinGuardMonitor


def test_normal_run_keeps_trust_above_0_9() -> None:
    sim = WaterNetworkSimulator(seed=42)
    baseline = sim.simulate(MINUTES_PER_DAY, start_minute=0)
    normal_stream = sim.simulate(180, start_minute=MINUTES_PER_DAY + 420)

    monitor = TwinGuardMonitor(sim.sensor_ids, TwinGuardConfig(seed=42))
    monitor.fit(baseline)

    trusts = []
    non_trusted = 0
    for _, row in normal_stream.iterrows():
        m = int(row["minute"])
        r = {sid: float(row[sid]) for sid in sim.sensor_ids}
        snap, dec, _ = monitor.process_step(m, r)
        trusts.append(snap.global_trust)
        if dec.state != STATE_TRUSTED:
            non_trusted += 1

    assert float(np.mean(trusts)) > 0.92
    assert float(np.min(trusts)) > 0.90
    assert non_trusted == 0


def test_lifecycle_normal_attack_degraded_recovery() -> None:
    sim = WaterNetworkSimulator(seed=42)
    baseline = sim.simulate(MINUTES_PER_DAY, start_minute=0)
    stream = sim.simulate(90, start_minute=MINUTES_PER_DAY + 480)

    start_m = int(stream["minute"].iloc[0])
    ev = AttackEvent("spike", "P-Z2-B", start_time=start_m + 20, duration=15, magnitude=0.45)
    atk_stream = AttackInjector([ev]).apply_dataframe(stream)

    monitor = TwinGuardMonitor(sim.sensor_ids, TwinGuardConfig(seed=42))
    monitor.fit(baseline)

    states = []
    for _, row in atk_stream.iterrows():
        m = int(row["minute"])
        r = {sid: float(row[sid]) for sid in sim.sensor_ids}
        _, dec, _ = monitor.process_step(m, r)
        states.append(dec.state)

    assert states[10] == STATE_TRUSTED
    assert any(s in (STATE_DEGRADED, STATE_UNTRUSTED) for s in states[20:36])
    assert states[-1] == STATE_TRUSTED


def test_benchmark_runs_20_plus_scenarios_and_writes_csv(tmp_path: Path) -> None:
    scenarios = build_default_scenarios()
    assert len(scenarios) >= 20

    csv_path = tmp_path / "results.csv"
    summary = run_benchmark(output_csv=csv_path, scenarios=scenarios)
    assert csv_path.exists()

    overall = summary[summary["attack_type"] == "OVERALL"].iloc[0]
    assert overall["detection_rate"] >= 0.90
    assert overall["false_positive_rate"] <= 0.02

    slow_drift_row = summary[summary["attack_type"] == "slow_drift"].iloc[0]
    assert slow_drift_row["detection_rate"] >= 0.80
    assert slow_drift_row["detection_rate"] > slow_drift_row["static_baseline_detection_rate"]
