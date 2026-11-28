"""Tiered Trust Decision Gate (TRUSTED / DEGRADED / UNTRUSTED) with fallback & substitution."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

from config import TwinGuardConfig
from trust.engine import TrustSnapshot


STATE_TRUSTED = "TRUSTED"
STATE_DEGRADED = "DEGRADED"
STATE_UNTRUSTED = "UNTRUSTED"


@dataclass(frozen=True)
class StateTransition:
    """Immutable audit log entry for a gate state change."""

    minute: int
    from_state: str
    to_state: str
    global_trust: float
    reason: str


@dataclass
class GateDecision:
    """Output of the Decision Gate for one simulated minute."""

    minute: int
    state: str
    global_trust: float
    automated_decisions_allowed: bool
    quarantined_sensors: List[str]
    substituted_sensors: Dict[str, float]  # sensor_id -> substituted value
    effective_readings: Dict[str, float]   # sanitized readings passed to twin
    action_summary: str
    transition: Optional[StateTransition] = None


class DecisionGate:
    """Enforces TRUSTED / DEGRADED / UNTRUSTED actions and logs every transition."""

    def __init__(
        self,
        sensor_ids: List[str],
        config: TwinGuardConfig | None = None,
        neighbor_estimator: Optional[Callable[[str, Dict[str, float]], float]] = None,
    ) -> None:
        self.sensor_ids = list(sensor_ids)
        self.config = config or TwinGuardConfig()
        self.neighbor_estimator = neighbor_estimator

        self.current_state: str = STATE_TRUSTED
        self.transitions: List[StateTransition] = []
        self.last_known_good: Dict[str, float] = {}
        self.safe_defaults: Dict[str, float] = {}

    def reset(self, safe_defaults: Optional[Dict[str, float]] = None) -> None:
        """Reset gate state, transition log, and fallback state."""
        self.current_state = STATE_TRUSTED
        self.transitions.clear()
        self.last_known_good.clear()
        self.safe_defaults = dict(safe_defaults or {})

    def _classify(self, global_trust: float) -> str:
        if global_trust > self.config.trusted_threshold:
            return STATE_TRUSTED
        if global_trust >= self.config.degraded_threshold:
            return STATE_DEGRADED
        return STATE_UNTRUSTED

    def evaluate(
        self,
        snapshot: TrustSnapshot,
        raw_readings: Dict[str, float],
        transition_reason: str = "",
    ) -> GateDecision:
        """Determine gate tier, sanitize/substitute readings, and log transitions."""
        new_state = self._classify(snapshot.global_trust)
        transition: Optional[StateTransition] = None

        if new_state != self.current_state:
            reason = transition_reason or (
                f"Global trust changed from {self.current_state} to {new_state} "
                f"(score={snapshot.global_trust:.3f})"
            )
            transition = StateTransition(
                minute=snapshot.minute,
                from_state=self.current_state,
                to_state=new_state,
                global_trust=snapshot.global_trust,
                reason=reason,
            )
            self.transitions.append(transition)
            self.current_state = new_state

        quarantined = list(snapshot.quarantined_sensors)
        substituted: Dict[str, float] = {}
        effective: Dict[str, float] = {}

        if new_state == STATE_TRUSTED:
            for sid in self.sensor_ids:
                val = float(raw_readings[sid])
                effective[sid] = val
                self.last_known_good[sid] = val
            allowed = True
            action = "Normal operation: automated twin decisions allowed."

        elif new_state == STATE_DEGRADED:
            # Quarantine suspicious sensors (both explicitly quarantined and any below threshold)
            suspicious = set(quarantined) | {
                sid for sid, t in snapshot.sensor_trust.items() if t < self.config.trusted_threshold
            }
            quarantined = sorted(suspicious)
            for sid in self.sensor_ids:
                if sid in suspicious:
                    if self.neighbor_estimator is not None:
                        est = float(self.neighbor_estimator(sid, raw_readings))
                    elif sid in self.last_known_good:
                        est = self.last_known_good[sid]
                    else:
                        est = float(raw_readings[sid])
                    effective[sid] = est
                    substituted[sid] = est
                else:
                    val = float(raw_readings[sid])
                    effective[sid] = val
                    self.last_known_good[sid] = val
            allowed = True
            action = (
                f"DEGRADED: Quarantined {len(quarantined)} sensor(s) ({', '.join(quarantined)}); "
                "substituted neighbor estimates and flagged for review."
            )

        else:  # STATE_UNTRUSTED
            for sid in self.sensor_ids:
                if sid in self.last_known_good:
                    effective[sid] = self.last_known_good[sid]
                elif sid in self.safe_defaults:
                    effective[sid] = self.safe_defaults[sid]
                else:
                    effective[sid] = float(raw_readings[sid])
                substituted[sid] = effective[sid]
            allowed = False
            action = (
                "UNTRUSTED: Automated decisions BLOCKED; fell back to last-known-good state "
                "and escalated alert."
            )

        return GateDecision(
            minute=snapshot.minute,
            state=new_state,
            global_trust=snapshot.global_trust,
            automated_decisions_allowed=allowed,
            quarantined_sensors=quarantined,
            substituted_sensors=substituted,
            effective_readings=effective,
            action_summary=action,
            transition=transition,
        )
