"""Data models for external camera analytics providers."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum


class AnalyticsModeEnum(str, Enum):
    """Operating mode for external camera analytics."""

    frigate = "frigate"
    verify = "verify"
    propose = "propose"
    camera = "camera"
    gate = "gate"


@dataclass(frozen=True, slots=True)
class ProviderCapabilities:
    """Declares what signals a camera analytics provider can emit."""

    supports_boxes: bool = False
    supports_scores: bool = False
    supports_events: bool = False
    supports_motion: bool = False
    supports_attributes: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ExternalDetection:
    """Normalized object, attribute, or motion bounding box reported by a camera."""

    frame_time: float
    label: str
    score: float
    box: tuple[float, float, float, float]
    source: str
    raw_type: str | int
    is_attribute: bool = False
    is_motion: bool = False


@dataclass(frozen=True, slots=True)
class ExternalEvent:
    """Boolean analytics event emitted by a camera without a bounding box."""

    timestamp: float
    kind: str
    active: bool
    source: str
    raw_topic: str = ""


@dataclass(slots=True)
class ProviderStats:
    """Runtime health and throughput telemetry for a camera analytics provider."""

    provider: str
    connected: bool = False
    detections_per_s: float = 0.0
    events_received: int = 0
    last_seen: float | None = None
    lag_ms: float | None = None
    reconnects: int = 0
    last_error: str | None = None
    extra: dict[str, str | int | float | bool] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        """Serialize stats for /api/stats exposure."""
        return {
            "provider": self.provider,
            "connected": self.connected,
            "detections_per_s": round(self.detections_per_s, 2),
            "events_received": self.events_received,
            "last_seen": self.last_seen,
            "lag_ms": round(self.lag_ms, 1) if self.lag_ms is not None else None,
            "reconnects": self.reconnects,
            "last_error": self.last_error,
        }
