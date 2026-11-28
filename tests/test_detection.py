"""Tests for all four detection layers."""

from __future__ import annotations

import numpy as np

from detection.physics import PhysicsDetector
from detection.prediction import PredictionDetector
from detection.spatial import SpatialDetector
from detection.statistical import StatisticalDetector
from simulator.attacks import AttackEvent, AttackInjector
from simulator.network import MINUTES_PER_DAY, WaterNetworkSimulator


def _make_baseline_and_test(duration: int = 80):
    sim = WaterNetworkSimulator(seed=42)
    baseline = sim.simulate(MINUTES_PER_DAY, start_minute=0)
    test_clean = sim.simulate(duration, start_minute=MINUTES_PER_DAY + 480)  # morning peak
    return sim, baseline, test_clean


def test_clean_telemetry_has_high_scores_across_all_layers() -> None:
    sim, baseline, clean = _make_baseline_and_test(80)
    stat = StatisticalDetector(sim.sensor_ids)
    spat = SpatialDetector(sim.sensor_ids)
    phys = PhysicsDetector(sim.sensor_ids)
    pred = PredictionDetector(sim.sensor_ids)

    stat.fit(baseline)
    spat.fit(baseline)
    pred.fit(baseline)

    min_scores = {"stat": [], "spat": [], "phys": [], "pred": []}
    for _, row in clean.iterrows():
        m = int(row["minute"])
        r = {sid: float(row[sid]) for sid in sim.sensor_ids}
        min_scores["stat"].append(np.mean([v.score for v in stat.score_step(r).values()]))
        min_scores["spat"].append(np.mean([v.score for v in spat.score_step(r).values()]))
        min_scores["phys"].append(np.mean([v.score for v in phys.score_step(r).values()]))
        min_scores["pred"].append(np.mean([v.score for v in pred.score_step(m, r).values()]))

    for layer_name, vals in min_scores.items():
        assert float(np.mean(vals)) > 0.94, f"{layer_name} mean score too low: {np.mean(vals):.3f}"


def test_statistical_catches_spike_and_flatline() -> None:
    sim, baseline, clean = _make_baseline_and_test(60)
    stat = StatisticalDetector(sim.sensor_ids)
    stat.fit(baseline)

    start_m = int(clean["minute"].iloc[0])
    # Spike test
    spike_ev = AttackEvent("spike", "P-Z2-B", start_time=start_m + 20, duration=5, magnitude=0.45)
    spike_df = AttackInjector([spike_ev]).apply_dataframe(clean)
    spike_scores = [stat.score_step({s: float(r[s]) for s in sim.sensor_ids})["P-Z2-B"].score for _, r in spike_df.iterrows()]
    assert min(spike_scores[20:25]) < 0.3

    # Flatline test
    stat.reset_state(baseline)
    flat_ev = AttackEvent("flatline", "F-Z1-C1", start_time=start_m + 20, duration=15)
    flat_df = AttackInjector([flat_ev]).apply_dataframe(clean)
    flat_scores = [stat.score_step({s: float(r[s]) for s in sim.sensor_ids})["F-Z1-C1"].score for _, r in flat_df.iterrows()]
    assert min(flat_scores[25:35]) <= 0.1


def test_spatial_catches_single_sensor_deviation_without_blaming_neighbors() -> None:
    sim, baseline, clean = _make_baseline_and_test(40)
    spat = SpatialDetector(sim.sensor_ids)
    spat.fit(baseline)

    start_m = int(clean["minute"].iloc[0])
    ev = AttackEvent("spike", "P-Z2-B", start_time=start_m + 15, duration=10, magnitude=0.40)
    atk_df = AttackInjector([ev]).apply_dataframe(clean)

    row = atk_df.iloc[18]
    res = spat.score_step({s: float(row[s]) for s in sim.sensor_ids})
    assert res["P-Z2-B"].score < 0.25
    assert "neighbor estimate" in res["P-Z2-B"].reason
    assert res["P-Z2-A"].score > 0.85


def test_physics_catches_coordinated_fake() -> None:
    sim, baseline, clean = _make_baseline_and_test(40)
    phys = PhysicsDetector(sim.sensor_ids)

    start_m = int(clean["minute"].iloc[0])
    ev = AttackEvent("coordinated_fake", "Z2", start_time=start_m + 10, duration=15, magnitude=0.22)
    atk_df = AttackInjector([ev]).apply_dataframe(clean)

    row = atk_df.iloc[15]
    res = phys.score_step({s: float(row[s]) for s in sim.sensor_ids})
    assert res["F-Z2-C1"].score < 0.35
    assert "Zone Z2 mass balance violated" in res["F-Z2-C1"].reason


def test_prediction_cusum_catches_slow_drift() -> None:
    sim, baseline, clean = _make_baseline_and_test(70)
    pred = PredictionDetector(sim.sensor_ids)
    pred.fit(baseline)

    start_m = int(clean["minute"].iloc[0])
    # Subtle 0.6% per minute drift -> small at first, accumulates via CUSUM
    ev = AttackEvent("slow_drift", "P-Z1-A", start_time=start_m + 15, duration=40, drift_rate=0.006)
    atk_df = AttackInjector([ev]).apply_dataframe(clean)

    scores = []
    for _, row in atk_df.iterrows():
        m = int(row["minute"])
        r = {s: float(row[s]) for s in sim.sensor_ids}
        scores.append(pred.score_step(m, r)["P-Z1-A"].score)

    assert min(scores[:15]) > 0.85
    assert min(scores[25:55]) < 0.3
