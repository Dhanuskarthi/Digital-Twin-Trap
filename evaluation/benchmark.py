"""Benchmark suite running 25 attack scenarios and saving metrics to results.csv."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

from config import MINUTES_PER_DAY, RANDOM_SEED, TwinGuardConfig
from decision.gate import STATE_TRUSTED
from simulator.attacks import AttackEvent, AttackInjector
from simulator.network import WaterNetworkSimulator
from trust.engine import TwinGuardMonitor


@dataclass(frozen=True)
class ScenarioSpec:
    """Single benchmark evaluation scenario."""

    name: str
    event: AttackEvent
    sim_start_minute: int = MINUTES_PER_DAY
    pre_attack_minutes: int = 30
    post_attack_minutes: int = 25


def build_default_scenarios() -> List[ScenarioSpec]:
    """Build 25 reproducible attack scenarios (5 per attack type) across zones and times."""
    scenarios: List[ScenarioSpec] = []

    # 1. Spike scenarios (5)
    spike_targets = [
        ("P-Z2-B", 480, 0.45),
        ("F-Z1-C1", 720, 0.50),
        ("P-SRC", 960, -0.35),
        ("F-Z3-IN", 1140, 0.48),
        ("L-T1", 300, 0.30),
    ]
    for i, (tgt, t_base, mag) in enumerate(spike_targets, start=1):
        start_sim = MINUTES_PER_DAY + t_base
        scenarios.append(
            ScenarioSpec(
                name=f"spike_{i}_{tgt}",
                event=AttackEvent("spike", tgt, start_time=start_sim + 30, duration=15, magnitude=mag),
                sim_start_minute=start_sim,
            )
        )

    # 2. Slow drift (stealth) scenarios (5) - calibrated to remain within diurnal envelope
    drift_targets = [
        ("P-Z1-A", 200, 0.008),
        ("F-Z2-C1", 300, 0.009),
        ("P-Z2-B", 600, -0.008),
        ("F-Z1-C2", 750, 0.009),
        ("P-Z3-A", 850, 0.008),
    ]
    for i, (tgt, t_base, rate) in enumerate(drift_targets, start=1):
        start_sim = MINUTES_PER_DAY + t_base
        scenarios.append(
            ScenarioSpec(
                name=f"slow_drift_{i}_{tgt}",
                event=AttackEvent("slow_drift", tgt, start_time=start_sim + 30, duration=35, drift_rate=rate),
                sim_start_minute=start_sim,
            )
        )

    # 3. Coordinated fake scenarios (5) - alters zone consumers consistently, breaks mass balance
    coord_targets = [
        ("Z2", 420, 0.24),
        ("Z1", 660, 0.22),
        ("Z3", 900, 0.25),
        ("Z2", 1080, -0.22),
        ("Z0", 540, 0.20),
    ]
    for i, (tgt, t_base, mag) in enumerate(coord_targets, start=1):
        start_sim = MINUTES_PER_DAY + t_base
        scenarios.append(
            ScenarioSpec(
                name=f"coordinated_fake_{i}_{tgt}",
                event=AttackEvent("coordinated_fake", tgt, start_time=start_sim + 30, duration=20, magnitude=mag),
                sim_start_minute=start_sim,
            )
        )

    # 4. Flatline scenarios (5)
    flat_targets = [
        ("F-Z1-C1", 450),
        ("P-Z2-A", 650),
        ("F-Z2-C2", 800),
        ("F-Z3-C1", 1020),
        ("P-Z1-B", 1180),
    ]
    for i, (tgt, t_base) in enumerate(flat_targets, start=1):
        start_sim = MINUTES_PER_DAY + t_base
        scenarios.append(
            ScenarioSpec(
                name=f"flatline_{i}_{tgt}",
                event=AttackEvent("flatline", tgt, start_time=start_sim + 30, duration=20),
                sim_start_minute=start_sim,
            )
        )

    # 5. Replay scenarios (5) - replays readings from peak/off-peak offset
    replay_targets = [
        ("F-Z2-IN", 480, 300),
        ("F-Z1-C1", 1140, 600),
        ("P-Z2-B", 480, 300),
        ("F-Z3-IN", 1140, 540),
        ("P-Z1-A", 480, 300),
    ]
    for i, (tgt, t_base, lag) in enumerate(replay_targets, start=1):
        start_sim = MINUTES_PER_DAY + t_base
        scenarios.append(
            ScenarioSpec(
                name=f"replay_{i}_{tgt}",
                event=AttackEvent("replay", tgt, start_time=start_sim + 30, duration=20, replay_lag=lag),
                sim_start_minute=start_sim,
            )
        )

    return scenarios


def _compute_static_bounds(baseline_df: pd.DataFrame, sensor_ids: List[str]) -> Dict[str, tuple[float, float]]:
    """Compute naive static threshold baseline [min - 2*std_diff, max + 2*std_diff] / 3-sigma bounds."""
    bounds: Dict[str, tuple[float, float]] = {}
    for sid in sensor_ids:
        vals = baseline_df[sid].to_numpy(dtype=float)
        mu = float(np.mean(vals))
        sd = float(np.std(vals))
        bounds[sid] = (mu - 3.0 * sd, mu + 3.0 * sd)
    return bounds


def run_benchmark(
    output_csv: str | Path = "results.csv",
    seed: int = RANDOM_SEED,
    scenarios: Optional[List[ScenarioSpec]] = None,
) -> pd.DataFrame:
    """Execute benchmark scenarios and write per-attack-type summary metrics to CSV."""
    scenarios = scenarios or build_default_scenarios()
    sim = WaterNetworkSimulator(seed=seed)
    baseline_df = sim.simulate(MINUTES_PER_DAY, start_minute=0)

    monitor = TwinGuardMonitor(sim.sensor_ids, TwinGuardConfig(seed=seed))
    monitor.fit(baseline_df)
    static_bounds = _compute_static_bounds(baseline_df, sim.sensor_ids)

    # Pre-generate a clean 2-day evaluation timeline for fast scenario slicing & replay lookups
    eval_sim = WaterNetworkSimulator(seed=seed + 101)
    full_eval_df = eval_sim.simulate(MINUTES_PER_DAY * 2, start_minute=MINUTES_PER_DAY)

    records = []
    for idx, sc in enumerate(scenarios):
        ev = sc.event
        total_start = sc.sim_start_minute
        total_end = ev.end_time + sc.post_attack_minutes

        # Include enough prior history for replay lags
        slice_start = max(MINUTES_PER_DAY, total_start - max(ev.replay_lag + 5, 30))
        sub_clean = full_eval_df[
            (full_eval_df["minute"] >= slice_start) & (full_eval_df["minute"] < total_end)
        ].copy()

        injector = AttackInjector([ev])
        sub_attacked = injector.apply_dataframe(sub_clean)

        # Evaluate only the scenario window [total_start, total_end)
        window_df = sub_attacked[sub_attacked["minute"] >= total_start]

        monitor.reset_runtime()
        # Warm statistical window on the last 20 clean minutes right before scenario window
        pre_warm = sub_clean[(sub_clean["minute"] >= total_start - 20) & (sub_clean["minute"] < total_start)]
        if len(pre_warm) > 0:
            monitor.statistical.reset_state(pre_warm)

        detected = False
        first_detect_min: Optional[int] = None
        static_detected = False
        fp_minutes = 0
        clean_minutes = 0

        for _, row in window_df.iterrows():
            m = int(row["minute"])
            reading = {sid: float(row[sid]) for sid in sim.sensor_ids}
            _, decision, _ = monitor.process_step(m, reading)

            in_attack = ev.is_active(m)
            if in_attack:
                if decision.state != STATE_TRUSTED and not detected:
                    detected = True
                    first_detect_min = m
                # Check static threshold baseline on affected sensors
                for tgt in ev.affected_sensors():
                    lo, hi = static_bounds[tgt]
                    if reading[tgt] < lo or reading[tgt] > hi:
                        static_detected = True
            elif m < ev.start_time:
                clean_minutes += 1
                if decision.state != STATE_TRUSTED:
                    fp_minutes += 1

        delay = float(first_detect_min - ev.start_time) if first_detect_min is not None else np.nan
        records.append(
            {
                "scenario": sc.name,
                "attack_type": ev.attack_type,
                "detected": int(detected),
                "static_baseline_detected": int(static_detected),
                "delay_minutes": delay,
                "fp_minutes": fp_minutes,
                "clean_minutes": clean_minutes,
            }
        )

    raw_df = pd.DataFrame(records)
    summary_rows = []
    for atk_type, grp in raw_df.groupby("attack_type", sort=False):
        det_rate = float(grp["detected"].mean())
        static_rate = float(grp["static_baseline_detected"].mean())
        total_clean = int(grp["clean_minutes"].sum())
        fpr = float(grp["fp_minutes"].sum() / total_clean) if total_clean > 0 else 0.0
        delays = grp["delay_minutes"].dropna()
        mean_delay = float(delays.mean()) if len(delays) > 0 else float("nan")
        summary_rows.append(
            {
                "attack_type": atk_type,
                "scenarios": len(grp),
                "detection_rate": round(det_rate, 3),
                "false_positive_rate": round(fpr, 4),
                "mean_detection_delay_min": round(mean_delay, 2) if not np.isnan(mean_delay) else None,
                "static_baseline_detection_rate": round(static_rate, 3),
            }
        )

    # Append overall aggregate row
    total_clean_all = int(raw_df["clean_minutes"].sum())
    delays_all = raw_df["delay_minutes"].dropna()
    summary_rows.append(
        {
            "attack_type": "OVERALL",
            "scenarios": len(raw_df),
            "detection_rate": round(float(raw_df["detected"].mean()), 3),
            "false_positive_rate": round(float(raw_df["fp_minutes"].sum() / max(total_clean_all, 1)), 4),
            "mean_detection_delay_min": round(float(delays_all.mean()), 2) if len(delays_all) > 0 else None,
            "static_baseline_detection_rate": round(float(raw_df["static_baseline_detected"].mean()), 3),
        }
    )

    summary_df = pd.DataFrame(summary_rows)
    out_path = Path(output_csv)
    summary_df.to_csv(out_path, index=False)
    return summary_df


if __name__ == "__main__":
    df_res = run_benchmark("results.csv")
    print("\n=== TwinGuard Benchmark Results (25 Scenarios) ===")
    print(df_res.to_string(index=False))
    print("\nSaved summary to results.csv")
