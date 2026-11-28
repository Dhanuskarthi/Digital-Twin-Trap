"""Tests for TrustEngine fusion, smoothing, and recovery hysteresis."""

from __future__ import annotations

from config import TwinGuardConfig
from detection import LayerResult
from trust.engine import TrustEngine


def _make_uniform_layers(sensor_ids, score: float = 1.0, reason: str = "Normal"):
    return {sid: LayerResult(score=score, reason=reason) for sid in sensor_ids}


def test_single_blip_does_not_cause_panic() -> None:
    sids = ["S1", "S2", "S3", "S4"]
    engine = TrustEngine(sids, TwinGuardConfig(trust_ema_alpha=0.35))

    # One bad statistical reading on S1 for 1 minute only
    stat = _make_uniform_layers(sids, 1.0)
    stat["S1"] = LayerResult(score=0.0, reason="Blip")
    spat = _make_uniform_layers(sids, 1.0)
    phys = _make_uniform_layers(sids, 1.0)
    pred = _make_uniform_layers(sids, 1.0)

    snap = engine.update(0, stat, spat, phys, pred)
    assert snap.sensor_trust["S1"] > 0.72  # not quarantined on single blip
    assert snap.global_trust > 0.80


def test_quarantine_and_n_step_recovery() -> None:
    sids = ["S1", "S2", "S3", "S4"]
    cfg = TwinGuardConfig(trust_ema_alpha=0.45, recovery_steps=5, quarantine_threshold=0.72, healthy_threshold=0.85)
    engine = TrustEngine(sids, cfg)

    # Sustained attack on S1 for 6 steps
    for t in range(6):
        bad = _make_uniform_layers(sids, 1.0)
        bad["S1"] = LayerResult(score=0.0, reason="Attack")
        snap = engine.update(t, bad, bad, bad, bad)

    assert "S1" in snap.quarantined_sensors
    assert snap.sensor_trust["S1"] < 0.72

    # Clean readings for 4 steps (< 5 required): S1 must remain quarantined
    clean = _make_uniform_layers(sids, 1.0)
    for t in range(6, 10):
        snap = engine.update(t, clean, clean, clean, clean)
        assert "S1" in snap.quarantined_sensors

    # 5th clean step lifts quarantine; subsequent steps raise trust gradually
    snap = engine.update(10, clean, clean, clean, clean)
    assert "S1" not in snap.quarantined_sensors
    for t in range(11, 18):
        snap = engine.update(t, clean, clean, clean, clean)
    assert snap.sensor_trust["S1"] > 0.90
