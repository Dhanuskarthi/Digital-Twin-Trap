"""TwinGuard CLI demo: normal -> slow drift (DEGRADED) -> recovery -> coordinated fake (UNTRUSTED) -> recovery."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from config import MINUTES_PER_DAY, RANDOM_SEED, TwinGuardConfig
from simulator.attacks import AttackEvent, AttackInjector
from simulator.network import WaterNetworkSimulator
from trust.engine import TwinGuardMonitor


def main() -> None:
    print("=" * 72)
    print("TwinGuard: Trust Layer for Water Network Digital Twins (CLI Demo)")
    print("=" * 72)

    cfg = TwinGuardConfig(seed=RANDOM_SEED)
    sim = WaterNetworkSimulator(seed=RANDOM_SEED)
    print("[1/4] Generating 24h clean baseline and fitting 4 detection layers...")
    baseline_df = sim.simulate(MINUTES_PER_DAY, start_minute=0)

    monitor = TwinGuardMonitor(sim.sensor_ids, cfg)
    monitor.fit(baseline_df)

    # Simulate 120 minutes starting at 08:00 (minute 480 of day 2)
    start_m = MINUTES_PER_DAY + 480
    clean_stream = sim.simulate(120, start_minute=start_m)

    events = [
        AttackEvent(
            attack_type="slow_drift",
            target="P-Z2-B",
            start_time=start_m + 20,
            duration=22,
            drift_rate=0.011,
            label="Slow drift on P-Z2-B",
        ),
        AttackEvent(
            attack_type="coordinated_fake",
            target="Z2",
            start_time=start_m + 65,
            duration=20,
            magnitude=0.25,
            label="Coordinated fake on Zone Z2",
        ),
    ]
    injector = AttackInjector(events)
    stream_df = injector.apply_dataframe(clean_stream)

    print("[2/4] Running 120-minute scenario:")
    print(f"      t={start_m}..{start_m+19}: Normal operation")
    print(f"      t={start_m+20}..{start_m+41}: Slow drift on P-Z2-B (+1.1%/min)")
    print(f"      t={start_m+42}..{start_m+64}: Clean recovery window")
    print(f"      t={start_m+65}..{start_m+84}: Coordinated fake on Zone Z2 (+25% consumers)")
    print(f"      t={start_m+85}..{start_m+119}: Clean recovery window\n")

    trace_rows = []
    for i, (_, row) in enumerate(stream_df.iterrows()):
        m = int(row["minute"])
        reading = {sid: float(row[sid]) for sid in sim.sensor_ids}
        snap, dec, alerts = monitor.process_step(m, reading)

        trace_rows.append(
            {
                "minute": m,
                "step": i,
                "global_trust": round(snap.global_trust, 4),
                "state": dec.state,
                "automated_allowed": dec.automated_decisions_allowed,
                "quarantined": ",".join(dec.quarantined_sensors),
            }
        )

        if i % 10 == 0 or dec.transition is not None:
            q_str = ", ".join(dec.quarantined_sensors) if dec.quarantined_sensors else "none"
            print(
                f"  step={i:03d} (m={m}) | trust={snap.global_trust:.3f} | "
                f"state={dec.state:<9} | auto={str(dec.automated_decisions_allowed):<5} | "
                f"quarantined=[{q_str}]"
            )
        for alert in alerts:
            print(f"    ALERT >> {alert.message}")

    # Persist CSV & JSON logs offline
    logs_dir = Path("logs")
    logs_dir.mkdir(exist_ok=True)
    pd.DataFrame(trace_rows).to_csv(logs_dir / "demo_trace.csv", index=False)
    audit_payload = {
        "transitions": [
            {
                "minute": tr.minute,
                "from": tr.from_state,
                "to": tr.to_state,
                "global_trust": round(tr.global_trust, 4),
                "reason": tr.reason,
            }
            for tr in monitor.gate.transitions
        ],
        "alerts": [
            {
                "minute": al.minute,
                "severity": al.severity,
                "sensors": al.sensors,
                "zones": al.zones,
                "layers": al.layers,
                "details": al.details,
                "action_taken": al.action_taken,
            }
            for al in monitor.explainer.alerts
        ],
    }
    (logs_dir / "demo_audit.json").write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")

    print("\n[3/4] State Transitions:")
    for tr in monitor.gate.transitions:
        print(f"  m={tr.minute}: {tr.from_state} -> {tr.to_state} (trust={tr.global_trust:.3f})")

    print("\n[4/4] Saved trace & audit logs to logs/demo_trace.csv and logs/demo_audit.json")


if __name__ == "__main__":
    main()
