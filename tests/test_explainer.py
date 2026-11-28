"""Unit tests for AlertExplainer numeric explanations."""

from __future__ import annotations

from decision.gate import GateDecision, STATE_DEGRADED, STATE_TRUSTED, StateTransition
from detection import LayerResult
from explain.explainer import AlertExplainer
from trust.engine import TrustSnapshot


def test_explainer_includes_sensor_zone_layer_numbers_and_action() -> None:
    explainer = AlertExplainer()
    snap = TrustSnapshot(
        minute=120,
        global_trust=0.64,
        sensor_trust={"P-Z2-B": 0.35, "F-Z2-C1": 0.96},
        raw_sensor_scores={"P-Z2-B": 0.25, "F-Z2-C1": 0.96},
        layer_scores={
            "P-Z2-B": {
                "statistical": LayerResult(0.15, "Statistical anomaly on P-Z2-B (z=6.10, IF_score=0.20)", 6.1),
                "spatial": LayerResult(0.10, "Sensor P-Z2-B reads 38.0% above neighbor estimate (actual=5.10, expected=3.70)", 38.0, 3.7),
                "physics": LayerResult(1.0, "Normal", 0.0),
                "prediction": LayerResult(0.20, "Prediction drift/residual on P-Z2-B (CUSUM=9.5, residual=+38.0% vs forecast 3.70)", 9.5, 3.7),
            },
            "F-Z2-C1": {
                "statistical": LayerResult(0.95, "Normal"),
                "spatial": LayerResult(0.98, "Normal"),
                "physics": LayerResult(1.0, "Normal"),
                "prediction": LayerResult(0.97, "Normal"),
            },
        },
        quarantined_sensors=["P-Z2-B"],
    )
    dec = GateDecision(
        minute=120,
        state=STATE_DEGRADED,
        global_trust=0.64,
        automated_decisions_allowed=True,
        quarantined_sensors=["P-Z2-B"],
        substituted_sensors={"P-Z2-B": 3.70},
        effective_readings={"P-Z2-B": 3.70, "F-Z2-C1": 160.0},
        action_summary="DEGRADED: Quarantined 1 sensor(s) (P-Z2-B); substituted neighbor estimates.",
        transition=StateTransition(120, STATE_TRUSTED, STATE_DEGRADED, 0.64, "Trust dropped"),
    )

    alerts = explainer.explain_step(snap, dec)
    assert len(alerts) == 1
    alert = alerts[0]
    assert "P-Z2-B" in alert.sensors
    assert "Z2" in alert.zones
    assert "spatial" in alert.layers
    assert "38.0%" in alert.message
    assert "DEGRADED" in alert.message
