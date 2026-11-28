"""Minimal Streamlit dashboard for TwinGuard digital twin trust monitoring."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from config import MINUTES_PER_DAY, RANDOM_SEED, TwinGuardConfig
from decision.gate import STATE_DEGRADED, STATE_TRUSTED, STATE_UNTRUSTED
from evaluation.benchmark import run_benchmark
from simulator.attacks import AttackEvent, AttackInjector
from simulator.network import SENSOR_SPECS, WaterNetworkSimulator, ZONE_BALANCES
from trust.engine import TwinGuardMonitor


st.set_page_config(page_title="TwinGuard", layout="wide")


@st.cache_resource
def load_fitted_components():
    """Simulate 24h clean baseline once and fit detection models."""
    cfg = TwinGuardConfig(seed=RANDOM_SEED)
    sim = WaterNetworkSimulator(seed=RANDOM_SEED)
    baseline_df = sim.simulate(MINUTES_PER_DAY, start_minute=0)
    monitor = TwinGuardMonitor(sim.sensor_ids, cfg)
    monitor.fit(baseline_df)
    return cfg, baseline_df


def _init_state() -> None:
    if "initialized" in st.session_state:
        return
    cfg, baseline_df = load_fitted_components()
    sim = WaterNetworkSimulator(seed=RANDOM_SEED + 7)
    monitor = TwinGuardMonitor(sim.sensor_ids, cfg)
    monitor.fit(baseline_df)

    st.session_state.sim = sim
    st.session_state.monitor = monitor
    st.session_state.injector = AttackInjector()
    st.session_state.current_minute = MINUTES_PER_DAY + 480  # start at 08:00
    st.session_state.history = []
    st.session_state.last_snapshot = None
    st.session_state.last_decision = None
    st.session_state.last_raw = {}
    st.session_state.initialized = True

    # Seed with 25 clean minutes so chart is populated on startup
    _advance_steps(25)


def _advance_steps(n_steps: int) -> None:
    sim: WaterNetworkSimulator = st.session_state.sim
    monitor: TwinGuardMonitor = st.session_state.monitor
    injector: AttackInjector = st.session_state.injector

    for _ in range(n_steps):
        m = st.session_state.current_minute
        clean_reading = sim.step(m)
        reading = injector.apply_step(m, clean_reading)
        snap, dec, _ = monitor.process_step(m, reading)

        st.session_state.history.append(
            {
                "minute": m,
                "global_trust": snap.global_trust,
                "state": dec.state,
                "quarantined_count": len(dec.quarantined_sensors),
            }
        )
        st.session_state.last_snapshot = snap
        st.session_state.last_decision = dec
        st.session_state.last_raw = reading
        st.session_state.current_minute += 1


def _reset_simulation() -> None:
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    _init_state()


def _trigger_attack(attack_type: str, target: str, steps: int = 18) -> None:
    m = st.session_state.current_minute
    injector: AttackInjector = st.session_state.injector

    if attack_type == "spike":
        ev = AttackEvent("spike", target, start_time=m, duration=15, magnitude=0.45)
    elif attack_type == "slow_drift":
        ev = AttackEvent("slow_drift", target, start_time=m, duration=28, drift_rate=0.012)
    elif attack_type == "coordinated_fake":
        ev = AttackEvent("coordinated_fake", target, start_time=m, duration=18, magnitude=0.25)
    elif attack_type == "flatline":
        ev = AttackEvent("flatline", target, start_time=m, duration=18)
    else:
        ev = AttackEvent("replay", target, start_time=m, duration=18, replay_lag=20)

    injector.add_event(ev)
    _advance_steps(steps)


def main() -> None:
    _init_state()

    st.title("TwinGuard — Trust Layer for Water Digital Twins")
    snap = st.session_state.last_snapshot
    dec = st.session_state.last_decision
    monitor: TwinGuardMonitor = st.session_state.monitor

    # Sidebar controls
    with st.sidebar:
        st.header("Attack & Simulation Controls")
        sensor_target = st.selectbox("Target Sensor", list(SENSOR_SPECS.keys()), index=14)  # P-Z2-B
        zone_target = st.selectbox("Target Zone (Coordinated)", list(ZONE_BALANCES.keys()), index=2)  # Z2

        if st.button("Inject Spike", width="stretch"):
            _trigger_attack("spike", sensor_target, steps=14)
        if st.button("Inject Slow Drift", width="stretch"):
            _trigger_attack("slow_drift", sensor_target, steps=20)
        if st.button("Inject Coordinated Fake", width="stretch"):
            _trigger_attack("coordinated_fake", zone_target, steps=16)
        if st.button("Inject Flatline", width="stretch"):
            _trigger_attack("flatline", sensor_target, steps=16)
        if st.button("Inject Replay", width="stretch"):
            _trigger_attack("replay", sensor_target, steps=16)

        st.divider()
        if st.button("Advance Clean (+12 min)", width="stretch"):
            _advance_steps(12)
        if st.button("Reset Simulation", type="primary", width="stretch"):
            _reset_simulation()
            st.rerun()

    # Re-read latest after potential button triggers
    snap = st.session_state.last_snapshot
    dec = st.session_state.last_decision
    raw = st.session_state.last_raw

    # Top status bar & badge
    badge_colors = {
        STATE_TRUSTED: "#1b8a3e",
        STATE_DEGRADED: "#d97706",
        STATE_UNTRUSTED: "#dc2626",
    }
    badge_color = badge_colors.get(dec.state, "#4b5563")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f"<div style='padding:10px;border-radius:6px;background:{badge_color};color:white;text-align:center;"
            f"font-weight:700;font-size:20px;'>{dec.state}</div>",
            unsafe_allow_html=True,
        )
    col2.metric("Global Trust", f"{snap.global_trust:.3f}")
    col3.metric("Automated Decisions", "ALLOWED" if dec.automated_decisions_allowed else "BLOCKED")
    col4.metric("Quarantined Sensors", len(dec.quarantined_sensors))

    st.caption(f"Gate Action: {dec.action_summary}")

    # Live trust-score line chart
    hist_df = pd.DataFrame(st.session_state.history)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist_df["minute"],
            y=hist_df["global_trust"],
            mode="lines+markers",
            name="Global Trust",
            line={"width": 2},
        )
    )
    fig.add_hline(y=0.80, line_dash="dash", line_color="orange", annotation_text="Trusted (0.80)")
    fig.add_hline(y=0.50, line_dash="dash", line_color="red", annotation_text="Untrusted (0.50)")
    fig.update_layout(
        title="Live Twin Global Trust Score",
        xaxis_title="Simulated Minute",
        yaxis_title="Trust Score (0..1)",
        yaxis_range=[0.0, 1.05],
        height=340,
        margin={"l": 40, "r": 20, "t": 40, "b": 40},
    )
    st.plotly_chart(fig, width="stretch")

    # Sensor trust table & Alert log
    left, right = st.columns([1.2, 1.0])
    with left:
        st.subheader("Sensor Trust Table")
        rows = []
        for sid in monitor.sensor_ids:
            spec = SENSOR_SPECS[sid]
            ls = snap.layer_scores[sid]
            rows.append(
                {
                    "Sensor": sid,
                    "Zone": spec.zone,
                    "Trust": round(snap.sensor_trust[sid], 3),
                    "Status": "QUARANTINED" if sid in dec.quarantined_sensors else "OK",
                    "Raw": round(raw[sid], 2),
                    "Twin Input": round(dec.effective_readings[sid], 2),
                    "Stat": round(ls["statistical"].score, 2),
                    "Spatial": round(ls["spatial"].score, 2),
                    "Physics": round(ls["physics"].score, 2),
                    "Pred": round(ls["prediction"].score, 2),
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, height=380)

    with right:
        st.subheader("Explainable Alert Log")
        alerts = list(reversed(monitor.explainer.alerts))
        if not alerts:
            st.info("No alerts raised. All 20 sensors consistent with physical twin.")
        else:
            alert_rows = [
                {
                    "Minute": a.minute,
                    "Severity": a.severity,
                    "Sensors": ", ".join(a.sensors),
                    "Zones": ", ".join(a.zones),
                    "Layers": ", ".join(a.layers),
                    "Details": a.details,
                    "Action": a.action_taken,
                }
                for a in alerts[:25]
            ]
            st.dataframe(pd.DataFrame(alert_rows), width="stretch", hide_index=True, height=380)

    # Benchmark Results Section
    st.subheader("Evaluation Benchmark Results (results.csv)")
    results_path = ROOT_DIR / "results.csv"
    if st.button("Run Benchmark (25 Scenarios)"):
        with st.spinner("Running 25 attack scenarios..."):
            run_benchmark(output_csv=results_path)
    if results_path.exists():
        st.dataframe(pd.read_csv(results_path), width="stretch", hide_index=True)
    else:
        st.info("Click 'Run Benchmark (25 Scenarios)' or run `python -m evaluation.benchmark` to generate results.csv.")


if __name__ == "__main__":
    main()
