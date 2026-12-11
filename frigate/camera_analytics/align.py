"""Timestamp alignment buffer and gate-window state machine."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from .types import ExternalDetection, ExternalEvent


@dataclass(slots=True)
class _DetectionBatch:
    timestamp: float
    detections: list[ExternalDetection]


class DetectionBuffer:
    """Time-indexed ring buffer for matching camera boxes to Frigate frame_time.

    Camera analytics streams run on an independent RTSP/event session, so
    their timestamps are matched against Frigate's wall-clock ``frame_time``
    within a configurable tolerance window. When the camera temporarily stops
    emitting boxes between frames, ``hold_time`` keeps the most recent boxes
    alive to avoid flickering regions in ``propose`` mode.
    """

    def __init__(
        self,
        max_age_s: float = 10.0,
        tolerance_s: float = 0.25,
        hold_time_s: float = 0.0,
        group_window_s: float = 0.02,
    ) -> None:
        self.max_age_s = max_age_s
        self.tolerance_s = tolerance_s
        self.hold_time_s = hold_time_s
        self.group_window_s = group_window_s
        self._batches: deque[_DetectionBatch] = deque()
        self._lag_samples: deque[float] = deque(maxlen=50)

    def add(self, detection: ExternalDetection) -> None:
        """Append a detection, grouping boxes that belong to the same frame."""
        ts = detection.frame_time
        if (
            self._batches
            and abs(ts - self._batches[-1].timestamp) <= self.group_window_s
        ):
            self._batches[-1].detections.append(detection)
        else:
            self._batches.append(_DetectionBatch(timestamp=ts, detections=[detection]))
        self._prune(ts)

    def add_batch(self, timestamp: float, detections: list[ExternalDetection]) -> None:
        """Record an explicit frame snapshot (including empty lists to clear boxes)."""
        self._batches.append(
            _DetectionBatch(timestamp=timestamp, detections=list(detections))
        )
        self._prune(timestamp)

    def lookup(self, frame_time: float) -> list[ExternalDetection]:
        """Return detections closest to frame_time within tolerance or hold_time."""
        if not self._batches:
            return []

        best_batch: _DetectionBatch | None = None
        best_delta = float("inf")

        for batch in self._batches:
            delta = abs(batch.timestamp - frame_time)
            if delta < best_delta:
                best_delta = delta
                best_batch = batch

        if best_batch is not None and best_delta <= self.tolerance_s:
            self._lag_samples.append((frame_time - best_batch.timestamp) * 1000.0)
            if best_batch.detections or self.hold_time_s <= 0.0:
                return list(best_batch.detections)

        # Fallback: if hold_time_s > 0, return the latest non-empty batch within hold_time
        if self.hold_time_s > 0.0:
            for batch in reversed(self._batches):
                age = frame_time - batch.timestamp
                if age < -self.tolerance_s:
                    continue
                if age > self.hold_time_s:
                    break
                if batch.detections:
                    return list(batch.detections)

        return []

    @property
    def avg_lag_ms(self) -> float | None:
        """Average signed lag (frame_time - detection_time) in milliseconds."""
        if not self._lag_samples:
            return None
        return sum(self._lag_samples) / len(self._lag_samples)

    def _prune(self, now: float) -> None:
        cutoff = now - self.max_age_s
        while self._batches and self._batches[0].timestamp < cutoff:
            self._batches.popleft()


class GateController:
    """Manages active detection windows driven by boolean camera events.

    Used by ``gate`` mode (for ONVIF-only cameras like Tapo C200). Only
    configured object trigger kinds open the gate; raw camera motion never
    opens the gate (it is tracked separately for ``motion_source: camera``).
    Includes stuck-state timeout protection against cameras that fail to send
    an explicit ``active=False`` transition.
    """

    def __init__(
        self,
        trigger_kinds: set[str] | None = None,
        post_roll_s: float = 10.0,
        debounce_hold_s: float = 5.0,
        stuck_timeout_s: float = 300.0,
    ) -> None:
        self.trigger_kinds = (
            set(trigger_kinds)
            if trigger_kinds is not None
            else {"person", "vehicle", "animal", "package"}
        )
        self.post_roll_s = post_roll_s
        self.debounce_hold_s = debounce_hold_s
        self.stuck_timeout_s = stuck_timeout_s

        # kind -> timestamp when it became active (or last refreshed)
        self._active_triggers: dict[str, float] = {}
        self._gate_open_until: float = 0.0
        self._motion_active: bool = False
        self._motion_last_seen: float = 0.0

    def update(self, event: ExternalEvent) -> None:
        """Ingest a camera ExternalEvent and update gate/motion state."""
        ts = event.timestamp
        if event.kind == "motion":
            self._motion_active = event.active
            if event.active:
                self._motion_last_seen = ts
            return

        if event.kind not in self.trigger_kinds:
            return

        if event.active:
            self._active_triggers[event.kind] = ts
            self._gate_open_until = max(
                self._gate_open_until, ts + max(self.debounce_hold_s, self.post_roll_s)
            )
        else:
            if event.kind in self._active_triggers:
                del self._active_triggers[event.kind]
            self._gate_open_until = max(self._gate_open_until, ts + self.post_roll_s)

    def is_gate_open(self, now: float) -> bool:
        """Return True if Frigate object detection should run at timestamp now."""
        # Expire triggers that appear stuck in the active state
        expired = [
            kind
            for kind, started_at in self._active_triggers.items()
            if (now - started_at) > self.stuck_timeout_s
        ]
        for kind in expired:
            del self._active_triggers[kind]

        if self._active_triggers:
            return True
        return now <= self._gate_open_until

    def is_motion_active(self, now: float, hold_s: float = 5.0) -> bool:
        """Return True if camera-reported motion is active (for recording markers)."""
        if self._motion_active and (now - self._motion_last_seen) <= self.stuck_timeout_s:
            return True
        return (now - self._motion_last_seen) <= hold_s if self._motion_last_seen > 0 else False

    def clear_stuck(self) -> None:
        """Manually clear all active trigger states."""
        self._active_triggers.clear()
        self._motion_active = False
