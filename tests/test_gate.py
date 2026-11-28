"""Tests for DecisionGate tiered policy and AlertExplainer."""

from __future__ import annotations

from decision.gate import DecisionGate, STATE_DEGRADED, STATE_TRUSTED, STATE_UNTRUSTED
from detection import LayerResult
from explain.explainer import AlertExplainer
from trust.engine import TrustSnapshot


def _snapshot(minute: int, global_trust: float, sensor_trust: dict, quarantined: list[str], reason: str = ""):
    layers = {}
    for sid in sensor_trust:
        sc = sensor_trust[sid]
        layers[sid] = {
            "statistical": LayerResult(score=sc, reason=reason if sc < 0.7 else "Normal"),
            "spatial": LayerResult(score=sc, reason=reason if sc < 0.7 else "Normal"),
            "physics": LayerResult(score=1.0, reason="Normal"),
            "prediction": LayerResult(score=sc, reason=reason if sc < 0.7 else "Normal"),
        }
    return TrustSnapshot(
        minute=minute,
        global_trust=global_trust,
        sensor_trust=sensor_trust,
        raw_sensor_scores=sensor_trust,
        layer_scores=layers,
        quarantined_sensors=quarantined,
    )


def test_decision_gate_transitions_and_actions() -> None:
    sids = ["P-Z2-A", "P-Z2-B"]
    gate = DecisionGate(sids, neighbor_estimator=lambda sid, r: 3.5)
    explainer = AlertExplainer()

    raw = {"P-Z2-A": 3.8, "P-Z2-B": 3.5}
    d1 = gate.evaluate(_snapshot(1, 0.95, {"P-Z2-A": 0.95, "P-Z2-B": 0.95}, []), raw)
    assert d1.state == STATE_TRUSTED
    assert d1.automated_decisions_allowed is True
    assert d1.effective_readings["P-Z2-B"] == 3.5

    # DEGRADED: P-Z2-B quarantined and substituted by neighbor estimate (3.5 instead of spoofed 9.0)
    raw_bad = {"P-Z2-A": 3.8, "P-Z2-B": 9.0}
    snap2 = _snapshot(
        2, 0.65, {"P-Z2-A": 0.96, "P-Z2-B": 0.30}, ["P-Z2-B"],
        reason="Sensor P-Z2-B reads 157.0% above neighbor estimate",
    )
    d2 = gate.evaluate(snap2, raw_bad)
    alerts2 = explainer.explain_step(snap2, d2)
    assert d2.state == STATE_DEGRADED
    assert d2.automated_decisions_allowed is True
    assert d2.effective_readings["P-Z2-B"] == 3.5
    assert len(gate.transitions) == 1
    assert len(alerts2) == 1
    assert "P-Z2-B" in alerts2[0].message
    assert "DEGRADED" in alerts2[0].message

    # UNTRUSTED: automated decisions blocked, fallback to last-known-good (3.8, 3.5)
    snap3 = _snapshot(3, 0.35, {"P-Z2-A": 0.30, "P-Z2-B": 0.20}, ["P-Z2-A", "P-Z2-B"], reason="Severe anomaly")
    d3 = gate.evaluate(snap3, {"P-Z2-A": 9.9, "P-Z2-B": 9.9})
    alerts3 = explainer.explain_step(snap3, d3)
    assert d3.state == STATE_UNTRUSTED
    assert d3.automated_decisions_allowed is False
    assert d3.effective_readings == {"P-Z2-A": 3.8, "P-Z2-B": 3.5}
    assert len(gate.transitions) == 2
    assert "BLOCKED" in alerts3[0].message
