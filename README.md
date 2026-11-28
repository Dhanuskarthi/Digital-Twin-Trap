# TwinGuard — A Trust Layer for Digital Twins

**TwinGuard** sits between physical water-network sensors and a city digital twin. When an attacker manipulates telemetry (spikes, stealth slow-drift, coordinated fakes, or flatline/replay), TwinGuard detects the divergence across four explainable layers, computes per-sensor and global trust scores, and gates automated twin decisions with graceful quarantine, neighbor substitution, and safe fallback.

---

## Architecture

```text
  [Water Network Simulator (20 sensors: F-*, P-*, L-*)]
                         │
                         ▼
         [Attack Injector (spike/drift/coord/flatline/replay)]
                         │
        ┌────────────────┼────────────────┬────────────────┐
        ▼                ▼                ▼                ▼
  [Layer 1: Stat]  [Layer 2: Spatial] [Layer 3: Physics] [Layer 4: Pred]
  Rolling Z-score   Neighbor median    Zone mass-balance  Diurnal baseline
  IsolationForest   pairwise Ridge     inflow = out+cons  + two-sided CUSUM
  Flatline std~0    consensus          + <3% leakage      & EWMA residuals
        │                │                │                │
        └────────────────┴────────┬───────┴────────────────┘
                                  ▼
         [Trust Engine: weighted fusion + EMA smoothing + N-step recovery]
                                  │
                                  ▼
         [Decision Gate: TRUSTED (>0.8) | DEGRADED (0.5-0.8) | UNTRUSTED (<0.5)]
          ├─ TRUSTED   -> pass raw readings, automated decisions allowed
          ├─ DEGRADED  -> quarantine bad sensors, substitute neighbor estimates
          └─ UNTRUSTED -> block automated control, fall back to last-known-good
                                  │
                                  ▼
         [Alert Explainer + Audit Logs + CLI Demo + Streamlit Dashboard]
```

---

## Setup

```bash
pip install -r requirements.txt
```

Run offline anytime (no external APIs or databases required):

```bash
# 1. Run full unit & acceptance test suite
python -m pytest -v

# 2. Run 25-scenario benchmark and generate results.csv
python -m evaluation.benchmark

# 3. Run terminal CLI demo (normal -> slow drift -> recovery -> coordinated fake -> recovery)
python run_demo.py

# 4. Launch minimal Streamlit dashboard
streamlit run app/dashboard.py
```

---

## 60-Second Demo Script

1. **Baseline Trust (`0–10s`)**: Run `streamlit run app/dashboard.py` (or `python run_demo.py`). Show global trust holding steady above `0.95` in `TRUSTED` state across all 20 sensors despite diurnal peaks and noise.
2. **Stealth Slow Drift (`10–25s`)**: Click **Inject Slow Drift** on `P-Z2-B`. Point out that a static threshold misses small gradual bias, while Layer 4 (**CUSUM**) + Layer 2 (**Spatial**) drive trust into **DEGRADED**, quarantine `P-Z2-B`, and substitute its neighbor estimate.
3. **Coordinated Fake (`25–40s`)**: Click **Inject Coordinated Fake** on zone `Z2`. Show that even when consumer sensors shift together consistently, Layer 3 (**Physics mass balance**) flags ~20%+ zone imbalance, dropping the gate to **UNTRUSTED** and **blocking automated decisions** with fallback to last-known-good state.
4. **Explainability & Recovery (`40–60s`)**: Read the alert log (`sensor/zone`, `layer`, exact `%` deviation, `action taken`), click **Advance Clean (+12 min)** to show N-step recovery hysteresis back to `TRUSTED`, and scroll to the **25-scenario benchmark table** (`results.csv`).
