"""User-friendly Streamlit dashboard for TwinGuard with live network topology & working principles."""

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


st.set_page_config(page_title="TwinGuard — Digital Twin Trust Layer", layout="wide")


# Fixed layout coordinates (x, y) for clear Source -> Zones -> Consumers network map
NODE_COORDS = {
    # Zone Z0: Source & Main Tank (left)
    "F-SRC": (0.8, 3.0),
    "P-SRC": (0.8, 2.0),
    "L-T1": (0.2, 3.6),
    "P-T1": (0.8, 4.0),
    # Zone Z1: Upper Residential (top-center)
    "F-Z1-IN": (2.2, 4.0),
    "P-Z1-A": (2.2, 5.0),
    "F-Z1-C1": (3.2, 5.2),
    "F-Z1-C2": (3.2, 4.4),
    "F-Z1-OUT": (3.4, 3.4),
    "P-Z1-B": (3.4, 2.5),
    # Zone Z2: Central Commercial (bottom-center)
    "F-Z2-IN": (2.2, 1.4),
    "P-Z2-A": (2.2, 0.4),
    "F-Z2-C1": (3.4, 1.6),
    "F-Z2-C2": (3.4, 0.7),
    "P-Z2-B": (4.4, 0.7),
    # Zone Z3: South Industrial & Buffer Tank (right)
    "F-Z3-IN": (4.6, 3.4),
    "P-Z3-A": (4.6, 2.4),
    "F-Z3-C1": (5.6, 4.2),
    "F-Z3-C2": (5.6, 3.1),
    "L-T2": (5.6, 2.1),
}

PIPE_EDGES = [
    ("L-T1", "P-T1"), ("L-T1", "F-SRC"), ("P-T1", "P-SRC"), ("F-SRC", "P-SRC"),
    ("F-SRC", "F-Z1-IN"), ("F-SRC", "F-Z2-IN"),
    ("P-SRC", "P-Z1-A"), ("P-SRC", "P-Z2-A"),
    ("F-Z1-IN", "P-Z1-A"), ("F-Z1-IN", "F-Z1-C1"), ("F-Z1-IN", "F-Z1-C2"), ("F-Z1-IN", "F-Z1-OUT"),
    ("P-Z1-A", "P-Z1-B"), ("F-Z1-OUT", "P-Z1-B"), ("F-Z1-OUT", "F-Z3-IN"),
    ("F-Z2-IN", "P-Z2-A"), ("F-Z2-IN", "F-Z2-C1"), ("F-Z2-IN", "F-Z2-C2"),
    ("P-Z2-A", "P-Z2-B"), ("F-Z2-C2", "P-Z2-B"),
    ("P-Z1-B", "P-Z3-A"), ("F-Z3-IN", "P-Z3-A"), ("F-Z3-IN", "F-Z3-C1"),
    ("F-Z3-IN", "F-Z3-C2"), ("F-Z3-C2", "L-T2"), ("P-Z3-A", "L-T2"),
]


def _format_sim_time(minute: int) -> str:
    day = (minute // MINUTES_PER_DAY) + 1
    m_day = minute % MINUTES_PER_DAY
    return f"Day {day} {m_day // 60:02d}:{m_day % 60:02d}"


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
    st.session_state.current_minute = MINUTES_PER_DAY + 480  # start at Day 2 08:00
    st.session_state.history = []
    st.session_state.last_snapshot = None
    st.session_state.last_decision = None
    st.session_state.last_raw = {}
    st.session_state.initialized = True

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
                "time_label": _format_sim_time(m),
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


def _build_topology_figure(snap, dec, raw) -> go.Figure:
    """Build interactive 20-sensor water network map colored by trust status."""
    edge_x, edge_y = [], []
    for u, v in PIPE_EDGES:
        x0, y0 = NODE_COORDS[u]
        x1, y1 = NODE_COORDS[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line={"width": 1.6, "color": "#4b5563"},
            hoverinfo="none",
            showlegend=False,
        )
    )

    xs, ys, colors, texts, hovers = [], [], [], [], []
    for sid, spec in SENSOR_SPECS.items():
        x, y = NODE_COORDS[sid]
        trust_val = snap.sensor_trust[sid]
        is_q = sid in dec.quarantined_sensors
        if trust_val < 0.50:
            col = "#dc2626"
            status_lbl = "CRITICAL / QUARANTINED"
        elif is_q or trust_val < 0.80:
            col = "#d97706"
            status_lbl = "QUARANTINED (Substituted)"
        else:
            col = "#1b8a3e"
            status_lbl = "TRUSTED"

        xs.append(x)
        ys.append(y)
        colors.append(col)
        texts.append(sid)
        hovers.append(
            f"<b>{sid}</b> ({spec.zone} • {spec.kind})<br>"
            f"Status: {status_lbl}<br>"
            f"Trust: {trust_val:.3f}<br>"
            f"Raw Sensor: {raw[sid]:.2f} {spec.unit}<br>"
            f"Twin Input: {dec.effective_readings[sid]:.2f} {spec.unit}"
        )

    fig.add_trace(
        go.Scatter(
            x=xs,
            y=ys,
            mode="markers+text",
            text=texts,
            textposition="top center",
            textfont={"size": 10},
            hovertext=hovers,
            hoverinfo="text",
            marker={"size": 18, "color": colors, "line": {"width": 1.5, "color": "#ffffff"}},
            showlegend=False,
        )
    )

    # Zone labels
    for lbl, zx, zy in [
        ("Zone Z0: Source & Tank", 0.7, 4.6),
        ("Zone Z1: Residential", 2.8, 5.7),
        ("Zone Z2: Commercial", 3.3, -0.2),
        ("Zone Z3: Industrial", 5.1, 4.8),
    ]:
        fig.add_annotation(x=zx, y=zy, text=lbl, showarrow=False, font={"size": 11, "color": "#9ca3af"})

    fig.update_layout(
        title="Live 20-Sensor Water Network Map (Green = Trusted, Amber = Quarantined/Substituted, Red = Critical)",
        xaxis={"showgrid": False, "zeroline": False, "showticklabels": False, "range": [-0.3, 6.2]},
        yaxis={"showgrid": False, "zeroline": False, "showticklabels": False, "range": [-0.6, 6.2]},
        height=370,
        margin={"l": 10, "r": 10, "t": 40, "b": 10},
    )
    return fig


def _render_working_principles_tab() -> None:
    """Render clear user-friendly explanation of TwinGuard's architecture and math."""
    st.subheader("Why TwinGuard Exists")
    st.markdown(
        """
A **City Digital Twin** mirrors a real water network in software and automatically controls pumps, valves, and pressure zones.
If an attacker compromises incoming sensor feeds, the digital twin's internal state **silently diverges from physical reality**, causing bad automated decisions (e.g., over-pressurizing pipes or draining tanks).

**TwinGuard** acts as an explainable **Trust Firewall** between raw telemetry and the digital twin:
1. Checks every sensor reading across **4 independent detection layers** every simulated minute.
2. Fuses layer scores into smoothed **per-sensor** and **global trust scores (`0.0 – 1.0`)**.
3. Enforces a **3-tier Decision Gate** that isolates bad sensors, substitutes trusted estimates, or halts automation before damage occurs.
        """
    )

    st.divider()
    st.subheader("1. Water Network Simulation & Ground-Truth Physics")
    c1, c2, c3 = st.columns(3)
    c1.info("**20 Connected Sensors**\n\nFlow meters (`F-*`), pressure gauges (`P-*`), and tank levels (`L-*`) arranged as `Source (Z0) → Zones (Z1, Z2, Z3) → Consumers`.")
    c2.info("**Realistic Diurnal Demand**\n\n1 reading/min following morning (~08:00) and evening (~19:00) demand peaks, nighttime lows (~03:00), plus Gaussian sensor noise.")
    c3.info("**Physical Conservation Law**\n\nEvery zone obeys mass balance: `Inflow = Outflow + Consumption + Leakage (< 3%)`, plus hydraulic pressure head loss.")

    st.divider()
    st.subheader("2. Four Explainable Detection Layers (Score `0.0` = Anomalous → `1.0` = Consistent)")
    l1, l2 = st.columns(2)
    with l1:
        st.markdown(
            """
#### Layer 1 — Statistical (`detection/statistical.py`)
- **What it checks**: Compares each sensor against its own recent history using a **rolling Z-score**, a per-sensor **IsolationForest** (on diurnal-invariant local changes `Δ1`, `Δ5`, `std`), and a **flatline variance check** (`std ≈ 0`).
- **Best at catching**: Sudden **spikes** and frozen **flatlines**.

#### Layer 2 — Spatial (`detection/spatial.py`)
- **What it checks**: Predicts each sensor's expected value from its **graph neighbors** using pairwise linear models learned on clean baseline data, taking the **Byzantine-robust median**.
- **Best at catching**: Single-sensor spoofing without falsely blaming healthy neighbors, and providing safe **neighbor substitution values**.
            """
        )
    with l2:
        st.markdown(
            """
#### Layer 3 — Physics Mass Balance (`detection/physics.py`)
- **What it checks**: Verifies `|Inflow − (Outflow + Consumption)| / Inflow` per hydraulic zone (`Z0–Z3`) against the `4.5%` physical leakage + noise tolerance.
- **Best at catching**: **Coordinated fakes** where an attacker shifts multiple consumer sensors together consistently, yet breaks conservation of mass.

#### Layer 4 — Prediction & CUSUM (`detection/prediction.py`)
- **What it checks**: Forecasts each sensor's expected reading from its 24h diurnal baseline and tracks cumulative residuals with a **two-sided CUSUM + EWMA** detector.
- **Best at catching**: **Stealth slow drift** (tiny biases per minute that stay under static min/max thresholds) and **replay attacks**.
            """
        )

    st.divider()
    st.subheader("3. Trust Fusion, Hysteresis Recovery & Tiered Decision Gate")
    g1, g2, g3 = st.columns(3)
    g1.success(
        "**TRUSTED (`trust > 0.80`)**\n\n"
        "- Raw sensor readings pass directly to the twin.\n"
        "- Automated control decisions are **ALLOWED**.\n"
        "- Twin snapshots the readings as `last-known-good`."
    )
    g2.warning(
        "**DEGRADED (`0.50 ≤ trust ≤ 0.80`)**\n\n"
        "- Compromised sensors are **QUARANTINED**.\n"
        "- Twin receives **neighbor-estimated substitute values** instead of poisoned readings.\n"
        "- Alert is flagged for operator review."
    )
    g3.error(
        "**UNTRUSTED (`trust < 0.50`)**\n\n"
        "- Automated twin decisions are **BLOCKED**.\n"
        "- System falls back to **last-known-good / safe defaults**.\n"
        "- Critical alert escalated with exact zone & layer evidence."
    )
    st.caption(
        "**Anti-Panic Smoothing & Safe Recovery**: Exponential smoothing (`α = 0.35`) prevents a single noisy reading from triggering false alarms. "
        "Once a sensor is quarantined, it regains trust gradually **only after 8 consecutive healthy intervals**."
    )


def _render_benchmark_tab() -> None:
    """Render 25-scenario evaluation metrics and TwinGuard vs static baseline chart."""
    st.subheader("25-Scenario Automated Attack Benchmark")
    st.markdown(
        "Evaluates **5 scenarios for each of the 5 attack types** (`spike`, `slow_drift`, `coordinated_fake`, `flatline`, `replay`) "
        "across different zones and times of day, comparing TwinGuard against a plain 3-sigma static threshold baseline."
    )

    results_path = ROOT_DIR / "results.csv"
    if st.button("Re-run 25-Scenario Benchmark"):
        with st.spinner("Simulating and scoring 25 attack scenarios..."):
            run_benchmark(output_csv=results_path)

    if results_path.exists():
        res_df = pd.read_csv(results_path)
        per_type = res_df[res_df["attack_type"] != "OVERALL"]

        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                name="TwinGuard Detection Rate",
                x=per_type["attack_type"],
                y=per_type["detection_rate"] * 100.0,
                marker_color="#1b8a3e",
            )
        )
        fig.add_trace(
            go.Bar(
                name="Static 3-Sigma Threshold Baseline",
                x=per_type["attack_type"],
                y=per_type["static_baseline_detection_rate"] * 100.0,
                marker_color="#6b7280",
            )
        )
        fig.update_layout(
            barmode="group",
            title="Detection Rate (%): TwinGuard vs Static Threshold Baseline",
            yaxis_title="Detection Rate (%)",
            yaxis_range=[0, 110],
            height=340,
        )
        st.plotly_chart(fig, width="stretch")
        st.dataframe(res_df, width="stretch", hide_index=True)
    else:
        st.info("Click 'Re-run 25-Scenario Benchmark' to generate results.csv.")


def main() -> None:
    _init_state()

    st.title("TwinGuard — Trust Layer for Water Digital Twins")
    st.caption(
        "Real-time cyber-physical verification protecting city water digital twins from manipulated sensor telemetry "
        "(100% offline • 20 sensors • 4 explainable detection layers)."
    )

    monitor: TwinGuardMonitor = st.session_state.monitor

    # Sidebar controls
    with st.sidebar:
        st.header("Interactive Attack Lab")
        st.caption("Pick a target and inject an attack to watch TwinGuard detect, isolate, explain, and recover.")
        sensor_target = st.selectbox("Target Sensor", list(SENSOR_SPECS.keys()), index=14)
        zone_target = st.selectbox("Target Zone (Coordinated)", list(ZONE_BALANCES.keys()), index=2)

        if st.button(
            "Inject Spike",
            width="stretch",
            help="Sudden +45% jump on target sensor (caught by Statistical, Spatial & Prediction).",
        ):
            _trigger_attack("spike", sensor_target, steps=14)

        if st.button(
            "Inject Slow Drift (Stealth)",
            width="stretch",
            help="Gradual +1.2%/min bias designed to evade static thresholds (caught by CUSUM & Spatial).",
        ):
            _trigger_attack("slow_drift", sensor_target, steps=20)

        if st.button(
            "Inject Coordinated Fake",
            width="stretch",
            help="Shifts all zone consumers +25% together consistently (caught by Physics mass balance).",
        ):
            _trigger_attack("coordinated_fake", zone_target, steps=16)

        if st.button(
            "Inject Flatline",
            width="stretch",
            help="Freezes sensor at its last reading with zero variance (caught by Statistical variance check).",
        ):
            _trigger_attack("flatline", sensor_target, steps=16)

        if st.button(
            "Inject Replay",
            width="stretch",
            help="Replays older historical telemetry onto the sensor (caught by Spatial & Prediction).",
        ):
            _trigger_attack("replay", sensor_target, steps=16)

        st.divider()
        st.subheader("Recovery & Reset")
        if st.button(
            "Simulate Clean Recovery (+12 min)",
            width="stretch",
            help="Advance clean readings so quarantined sensors pass 8 healthy intervals and regain trust.",
        ):
            _advance_steps(12)
        if st.button("Reset Simulation", type="primary", width="stretch"):
            _reset_simulation()
            st.rerun()

    snap = st.session_state.last_snapshot
    dec = st.session_state.last_decision
    raw = st.session_state.last_raw

    tab_live, tab_principles, tab_bench = st.tabs(
        ["Live Monitor & Attack Lab", "How It Works (Working Principles)", "25-Scenario Benchmark"]
    )

    with tab_live:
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

        if dec.state == STATE_TRUSTED:
            st.success(f"**Twin Status ({_format_sim_time(snap.minute)})**: {dec.action_summary}")
        elif dec.state == STATE_DEGRADED:
            st.warning(f"**Twin Status ({_format_sim_time(snap.minute)})**: {dec.action_summary}")
        else:
            st.error(f"**Twin Status ({_format_sim_time(snap.minute)})**: {dec.action_summary}")

        # 4-layer live health strip (minimum score across sensors shows any active layer trigger)
        layer_mins = {
            lname: min(snap.layer_scores[sid][lname].score for sid in monitor.sensor_ids)
            for lname in ("statistical", "spatial", "physics", "prediction")
        }
        lc1, lc2, lc3, lc4 = st.columns(4)
        lc1.metric("L1 Statistical (Min)", f"{layer_mins['statistical']:.2f}", help="Rolling Z-score + IsolationForest + Flatline")
        lc2.metric("L2 Spatial (Min)", f"{layer_mins['spatial']:.2f}", help="Neighbor consensus estimate")
        lc3.metric("L3 Physics (Min)", f"{layer_mins['physics']:.2f}", help="Zone mass balance (inflow = out + cons + <3% leak)")
        lc4.metric("L4 Prediction (Min)", f"{layer_mins['prediction']:.2f}", help="Diurnal forecast + CUSUM/EWMA drift")

        # Charts row: Live Trust Timeline + Interactive Network Topology
        chart_left, chart_right = st.columns([1.05, 1.0])
        with chart_left:
            hist_df = pd.DataFrame(st.session_state.history)
            fig_trust = go.Figure()
            fig_trust.add_trace(
                go.Scatter(
                    x=hist_df["minute"],
                    y=hist_df["global_trust"],
                    customdata=hist_df["time_label"],
                    hovertemplate="<b>%{customdata}</b> (m=%{x})<br>Trust: %{y:.3f}<extra></extra>",
                    mode="lines+markers",
                    name="Global Trust",
                    line={"width": 2.5},
                )
            )
            fig_trust.add_hline(y=0.80, line_dash="dash", line_color="orange", annotation_text="Trusted (0.80)")
            fig_trust.add_hline(y=0.50, line_dash="dash", line_color="red", annotation_text="Untrusted (0.50)")
            fig_trust.update_layout(
                title="Live Twin Global Trust Score",
                xaxis_title="Simulated Minute",
                yaxis_title="Trust Score (0..1)",
                yaxis_range=[0.0, 1.05],
                height=370,
                margin={"l": 40, "r": 20, "t": 40, "b": 40},
            )
            st.plotly_chart(fig_trust, width="stretch")

        with chart_right:
            st.plotly_chart(_build_topology_figure(snap, dec, raw), width="stretch")

        # Sensor trust table & Explainable Alert log
        left, right = st.columns([1.2, 1.0])
        with left:
            st.subheader("Sensor Trust Table")
            st.caption("Compare `Raw` sensor readings vs sanitized `Twin Input` (substituted when quarantined).")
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
            st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True, height=360)

        with right:
            st.subheader("Explainable Alert Log")
            st.caption("Every alert names the sensor, zone, triggering layer(s), numeric deviation, and action taken.")
            alerts = list(reversed(monitor.explainer.alerts))
            if not alerts:
                st.info("No alerts raised. All 20 sensors consistent with physical twin.")
            else:
                alert_rows = [
                    {
                        "Time": _format_sim_time(a.minute),
                        "Severity": a.severity,
                        "Sensors": ", ".join(a.sensors),
                        "Zones": ", ".join(a.zones),
                        "Layers": ", ".join(a.layers),
                        "Details": a.details,
                        "Action": a.action_taken,
                    }
                    for a in alerts[:25]
                ]
                st.dataframe(pd.DataFrame(alert_rows), width="stretch", hide_index=True, height=360)

    with tab_principles:
        _render_working_principles_tab()

    with tab_bench:
        _render_benchmark_tab()


if __name__ == "__main__":
    main()
