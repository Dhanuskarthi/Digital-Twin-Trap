"""Alert explanation generator naming sensor/zone, layer, numbers, and gate action."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set

from decision.gate import GateDecision, STATE_TRUSTED
from simulator.network import SENSOR_SPECS
from trust.engine import TrustSnapshot


@dataclass(frozen=True)
class AlertRecord:
    """Human-readable alert explaining a trust anomaly or gate transition."""

    minute: int
    severity: str       # "INFO", "WARNING", "CRITICAL"
    sensors: List[str]
    zones: List[str]
    layers: List[str]
    details: str
    action_taken: str
    message: str


class AlertExplainer:
    """Converts trust snapshots and gate decisions into concise, numeric alert logs."""

    def __init__(self, layer_alert_threshold: float = 0.78) -> None:
        self.layer_alert_threshold = layer_alert_threshold
        self.alerts: List[AlertRecord] = []
        self._active_flagged: Set[str] = set()

    def reset(self) -> None:
        self.alerts.clear()
        self._active_flagged.clear()

    def explain_step(self, snapshot: TrustSnapshot, decision: GateDecision) -> List[AlertRecord]:
        """Emit structured alerts on state transitions, new quarantines, or recovery."""
        emitted: List[AlertRecord] = []
        currently_flagged = set(decision.quarantined_sensors)

        # Find all sensors with low trust or anomalous layer scores
        suspicious_sensors = sorted(
            currently_flagged
            | {
                sid
                for sid, t in snapshot.sensor_trust.items()
                if t < 0.80
            }
        )

        # Collect layer explanations for suspicious sensors (or worst sensors if UNTRUSTED)
        if decision.state != STATE_TRUSTED and not suspicious_sensors:
            suspicious_sensors = [
                min(snapshot.sensor_trust, key=lambda k: snapshot.sensor_trust[k])
            ]

        reason_snippets: List[str] = []
        triggered_layers: Set[str] = set()
        affected_zones: Set[str] = set()

        for sid in suspicious_sensors:
            affected_zones.add(SENSOR_SPECS[sid].zone)
            layers = snapshot.layer_scores.get(sid, {})
            # Pick layers below threshold, ordered worst-first
            bad = sorted(
                ((lname, res) for lname, res in layers.items() if res.score < self.layer_alert_threshold),
                key=lambda item: item[1].score,
            )
            if not bad and layers:
                worst_name, worst_res = min(layers.items(), key=lambda item: item[1].score)
                if worst_res.score < 0.92:
                    bad = [(worst_name, worst_res)]

            for lname, res in bad:
                triggered_layers.add(lname)
                if res.reason and res.reason != "Normal" and res.reason not in reason_snippets:
                    reason_snippets.append(f"[{lname}] {res.reason}")

        newly_flagged = currently_flagged - self._active_flagged
        cleared = self._active_flagged - currently_flagged
        self._active_flagged = currently_flagged

        should_emit = (
            decision.transition is not None
            or len(newly_flagged) > 0
            or (len(cleared) > 0 and decision.state == STATE_TRUSTED)
        )

        if should_emit:
            if decision.state == "UNTRUSTED":
                severity = "CRITICAL"
            elif decision.state == "DEGRADED" or newly_flagged:
                severity = "WARNING"
            else:
                severity = "INFO"

            if decision.transition is not None and decision.transition.to_state == STATE_TRUSTED:
                details = (
                    f"Recovered to TRUSTED (global trust={snapshot.global_trust:.2f}); "
                    "all sensors consistent."
                )
            elif reason_snippets:
                details = "; ".join(reason_snippets[:4])
            else:
                details = f"Global trust={snapshot.global_trust:.2f}."

            zones_list = sorted(affected_zones)
            layers_list = sorted(triggered_layers)
            sensors_list = suspicious_sensors

            msg = (
                f"t={snapshot.minute:04d}m [{severity}] "
                f"State={decision.state} (trust={snapshot.global_trust:.2f}) | "
                f"Sensors={sensors_list or ['NONE']} Zones={zones_list or ['ALL']} "
                f"Layers={layers_list or ['none']} | {details} | Action: {decision.action_summary}"
            )
            rec = AlertRecord(
                minute=snapshot.minute,
                severity=severity,
                sensors=sensors_list,
                zones=zones_list,
                layers=layers_list,
                details=details,
                action_taken=decision.action_summary,
                message=msg,
            )
            self.alerts.append(rec)
            emitted.append(rec)

        return emitted
