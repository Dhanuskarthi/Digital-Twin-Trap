"""Four-layer anomaly and manipulation detection modules."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class LayerResult:
    """Output of a single detection layer for one sensor or zone at time t."""

    score: float  # 0.0 (anomalous) .. 1.0 (fully consistent)
    reason: str
    metric_value: float = 0.0
    expected_value: Optional[float] = None
