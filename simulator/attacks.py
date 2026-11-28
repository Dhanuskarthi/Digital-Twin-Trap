"""Triggerable cyber-physical attack injector for water network telemetry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import pandas as pd

from simulator.network import SENSOR_SPECS, ZONE_BALANCES


VALID_ATTACK_TYPES = ("spike", "slow_drift", "coordinated_fake", "flatline", "replay")


@dataclass
class AttackEvent:
    """Definition of a single triggerable sensor manipulation attack."""

    attack_type: str
    target: str  # primary sensor_id (or zone_id for coordinated_fake)
    start_time: int
    duration: int
    magnitude: float = 0.35       # relative fraction (e.g. 0.35 = +35%) or drift/step scale
    drift_rate: float = 0.012     # relative bias added per minute for slow_drift
    extra_targets: Tuple[str, ...] = ()
    replay_lag: int = 180         # minutes back to replay for replay attacks
    label: str = ""

    def __post_init__(self) -> None:
        if self.attack_type not in VALID_ATTACK_TYPES:
            raise ValueError(f"Unsupported attack_type={self.attack_type!r}; expected one of {VALID_ATTACK_TYPES}")
        if self.duration <= 0:
            raise ValueError("duration must be positive")

    @property
    def end_time(self) -> int:
        return self.start_time + self.duration

    def is_active(self, minute: int) -> bool:
        return self.start_time <= minute < self.end_time

    def affected_sensors(self) -> List[str]:
        """Return all sensors directly modified by this attack."""
        if self.attack_type == "coordinated_fake":
            if self.extra_targets:
                return [self.target, *self.extra_targets]
            zone_id = self.target if self.target in ZONE_BALANCES else SENSOR_SPECS[self.target].zone
            z = ZONE_BALANCES[zone_id]
            # Alter outflows + consumptions consistently while leaving inflows untouched
            # so local consumer/pressure siblings agree while mass balance breaks.
            targets = list(z.outflows) + list(z.consumptions)
            if not targets:
                targets = list(z.inflows)
            return targets
        return [self.target, *self.extra_targets]


class AttackInjector:
    """Applies scheduled attacks onto clean telemetry streams or DataFrames."""

    def __init__(self, events: Optional[Sequence[AttackEvent]] = None) -> None:
        self.events: List[AttackEvent] = list(events or [])
        self._frozen_values: Dict[Tuple[int, str], float] = {}
        self._history: Dict[int, Dict[str, float]] = {}

    def add_event(self, event: AttackEvent) -> None:
        self.events.append(event)

    def clear(self) -> None:
        self.events.clear()
        self._frozen_values.clear()
        self._history.clear()

    def reset_state(self) -> None:
        self._frozen_values.clear()
        self._history.clear()

    def active_events(self, minute: int) -> List[AttackEvent]:
        return [ev for ev in self.events if ev.is_active(minute)]

    def apply_step(self, minute: int, clean_reading: Dict[str, float]) -> Dict[str, float]:
        """Apply any active attacks to a single-minute reading dictionary."""
        # Record clean baseline reading for freeze/replay reference before mutating
        self._history[minute] = dict(clean_reading)
        attacked = dict(clean_reading)

        for idx, ev in enumerate(self.events):
            if not ev.is_active(minute):
                continue
            elapsed = minute - ev.start_time + 1
            targets = ev.affected_sensors()

            for sid in targets:
                if sid not in attacked:
                    continue
                base_val = attacked[sid]

                if ev.attack_type == "spike":
                    attacked[sid] = max(0.0, base_val * (1.0 + ev.magnitude))

                elif ev.attack_type == "slow_drift":
                    attacked[sid] = max(0.0, base_val * (1.0 + ev.drift_rate * elapsed))

                elif ev.attack_type == "coordinated_fake":
                    # Apply identical relative bias across coordinated targets
                    attacked[sid] = max(0.0, base_val * (1.0 + ev.magnitude))

                elif ev.attack_type == "flatline":
                    key = (idx, sid)
                    if key not in self._frozen_values:
                        prev_min = minute - 1
                        if prev_min in self._history and sid in self._history[prev_min]:
                            self._frozen_values[key] = self._history[prev_min][sid]
                        else:
                            self._frozen_values[key] = base_val
                    attacked[sid] = self._frozen_values[key]

                elif ev.attack_type == "replay":
                    replay_min = minute - ev.replay_lag
                    if replay_min in self._history and sid in self._history[replay_min]:
                        attacked[sid] = self._history[replay_min][sid]
                    else:
                        # Fallback to earliest available reading offset
                        avail = sorted(self._history.keys())
                        ref_min = avail[elapsed % len(avail)] if avail else minute
                        attacked[sid] = self._history[ref_min][sid]

        return attacked

    def apply_dataframe(self, clean_df: pd.DataFrame) -> pd.DataFrame:
        """Apply scheduled attacks across a simulated telemetry DataFrame."""
        self.reset_state()
        sensor_cols = [c for c in clean_df.columns if c != "minute"]
        out_rows = []
        for _, row in clean_df.iterrows():
            minute = int(row["minute"])
            reading = {c: float(row[c]) for c in sensor_cols}
            mod = self.apply_step(minute, reading)
            mod["minute"] = minute
            out_rows.append(mod)
        return pd.DataFrame(out_rows)[list(clean_df.columns)]
