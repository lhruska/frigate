"""Per-camera runtime manager for external camera analytics providers."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections import deque
from typing import TYPE_CHECKING, Any

from .align import DetectionBuffer, GateController
from .provider import AnalyticsProvider, create_provider
from .types import ExternalDetection, ExternalEvent

if TYPE_CHECKING:
    from frigate.config import CameraConfig
    from frigate.config.camera.analytics import CameraAnalyticsConfig

logger = logging.getLogger(__name__)


def _resolve_provider_config(
    camera_config: CameraConfig, analytics_config: CameraAnalyticsConfig
) -> dict[str, Any]:
    """Resolve provider settings with automatic fallbacks from CameraConfig."""
    prov = analytics_config.provider
    resolved: dict[str, Any] = {
        "type": prov.type,
        "labels": dict(analytics_config.labels),
        "default_score": analytics_config.default_score,
        "transport": prov.transport.value,
    }

    if prov.input:
        resolved["input"] = prov.input
    else:
        # Default to the camera's detect role input (typically local go2rtc restream)
        for cam_input in camera_config.ffmpeg.inputs:
            roles = [getattr(r, "value", str(r)) for r in cam_input.roles]
            if "detect" in roles:
                resolved["input"] = cam_input.path
                break

    resolved["host"] = prov.host or camera_config.onvif.host or ""
    resolved["port"] = prov.port or camera_config.onvif.port or 2020
    resolved["user"] = prov.user if prov.user is not None else camera_config.onvif.user
    resolved["password"] = (
        prov.password if prov.password is not None else camera_config.onvif.password
    )
    return resolved


class CameraAnalyticsManager:
    """Runs an async AnalyticsProvider in a background thread per camera.

    Designed to live inside each camera's ``CameraTracker`` process so frame
    lookups remain lock-protected in-memory reads with zero IPC overhead on the
    hot path, while all network I/O stays fully async in a dedicated event loop.
    """

    def __init__(
        self,
        camera_config: CameraConfig,
        camera_metrics: Any | None = None,
    ) -> None:
        self.camera_name = camera_config.name or ""
        self._camera_config = camera_config
        self._config: CameraAnalyticsConfig = camera_config.camera_analytics
        self._camera_metrics = camera_metrics

        self._lock = threading.Lock()
        self._buffer = self._make_buffer(self._config)
        self._gate = self._make_gate(self._config)
        self._recent_events: deque[tuple[float, str]] = deque(maxlen=32)
        self._detection_timestamps: deque[float] = deque(maxlen=120)

        self._provider: AnalyticsProvider | None = None
        self._provider_signature: tuple[Any, ...] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_async: asyncio.Event | None = None
        self._thread: threading.Thread | None = None
        self._last_stats_publish: float = 0.0

        if self._config.enabled:
            self.start()

    @staticmethod
    def _make_buffer(cfg: CameraAnalyticsConfig) -> DetectionBuffer:
        return DetectionBuffer(
            tolerance_s=cfg.tolerance_ms / 1000.0,
            hold_time_s=cfg.hold_time,
        )

    @staticmethod
    def _make_gate(cfg: CameraAnalyticsConfig) -> GateController:
        enabled_triggers = {
            kind for kind, t_cfg in cfg.triggers.items() if t_cfg.enabled
        }
        return GateController(
            trigger_kinds=enabled_triggers,
            post_roll_s=cfg.gate.post_roll,
            debounce_hold_s=cfg.gate.debounce_hold,
            stuck_timeout_s=cfg.gate.stuck_timeout,
        )

    def _compute_signature(
        self, camera_config: CameraConfig, cfg: CameraAnalyticsConfig
    ) -> tuple[Any, ...]:
        resolved = _resolve_provider_config(camera_config, cfg)
        return (
            resolved["type"],
            resolved.get("input"),
            resolved.get("host"),
            resolved.get("port"),
            resolved.get("user"),
            resolved.get("password"),
            resolved.get("transport"),
            tuple(sorted(resolved["labels"].items())),
            resolved["default_score"],
        )

    def start(self) -> None:
        """Start the background asyncio provider thread if not already running."""
        if self._thread is not None and self._thread.is_alive():
            return

        resolved = _resolve_provider_config(self._camera_config, self._config)
        self._provider = create_provider(
            resolved["type"], camera_name=self.camera_name, config=resolved
        )
        self._provider_signature = self._compute_signature(
            self._camera_config, self._config
        )

        self._thread = threading.Thread(
            target=self._run_loop,
            name=f"camera_analytics:{self.camera_name}",
            daemon=True,
        )
        self._thread.start()
        logger.info(
            "Started camera_analytics manager for %s (provider=%s, mode=%s)",
            self.camera_name,
            resolved["type"],
            self._config.mode.value,
        )

    def stop(self) -> None:
        """Stop the background provider loop cleanly."""
        loop = self._loop
        stop_async = self._stop_async
        if loop is not None and stop_async is not None and loop.is_running():
            loop.call_soon_threadsafe(stop_async.set)

        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)

        self._thread = None
        self._loop = None
        self._stop_async = None
        self._provider = None
        self._provider_signature = None

    def update_config(
        self, camera_config: CameraConfig, new_config: CameraAnalyticsConfig
    ) -> None:
        """Apply a live camera_analytics config update without restarting Frigate."""
        self._camera_config = camera_config
        self._config = new_config

        with self._lock:
            self._buffer.tolerance_s = new_config.tolerance_ms / 1000.0
            self._buffer.hold_time_s = new_config.hold_time
            self._gate.trigger_kinds = {
                kind for kind, t_cfg in new_config.triggers.items() if t_cfg.enabled
            }
            self._gate.post_roll_s = new_config.gate.post_roll
            self._gate.debounce_hold_s = new_config.gate.debounce_hold
            self._gate.stuck_timeout_s = new_config.gate.stuck_timeout

        if not new_config.enabled:
            self.stop()
            self._publish_stats(force=True)
            return

        new_sig = self._compute_signature(camera_config, new_config)
        if self._thread is None or not self._thread.is_alive():
            self.start()
        elif new_sig != self._provider_signature:
            logger.info(
                "Restarting camera_analytics provider for %s after provider config change",
                self.camera_name,
            )
            self.stop()
            self.start()

        self._publish_stats(force=True)

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        stop_async = asyncio.Event()
        self._loop = loop
        self._stop_async = stop_async

        provider = self._provider
        if provider is None:
            loop.close()
            return

        try:
            loop.run_until_complete(
                provider.run(self._on_detection, self._on_event, stop_async)
            )
        except Exception as err:
            provider.stats.connected = False
            provider.stats.last_error = f"{type(err).__name__}: {err}"
            self._publish_stats(force=True)
            logger.exception(
                "Unhandled error in camera_analytics loop for %s", self.camera_name
            )
        finally:
            provider.stats.connected = False
            self._publish_stats(force=True)
            try:
                pending = asyncio.all_tasks(loop)
                for task in pending:
                    task.cancel()
                if pending:
                    loop.run_until_complete(
                        asyncio.gather(*pending, return_exceptions=True)
                    )
            finally:
                loop.close()

    def _on_detection(self, detection: ExternalDetection) -> None:
        now = time.monotonic()
        with self._lock:
            self._buffer.add(detection)
            self._detection_timestamps.append(now)

    def _on_event(self, event: ExternalEvent) -> None:
        with self._lock:
            self._gate.update(event)
            if event.active and event.kind in ("linecross", "intrusion", "area"):
                self._recent_events.append((event.timestamp, event.kind))

    def lookup(self, frame_time: float) -> list[ExternalDetection]:
        """Return camera detections aligned to frame_time."""
        with self._lock:
            return self._buffer.lookup(frame_time)

    def is_gate_open(self, frame_time: float) -> bool:
        """Return True if gate mode currently allows Frigate detection."""
        with self._lock:
            return self._gate.is_gate_open(frame_time)

    def is_motion_active(self, frame_time: float) -> bool:
        """Return True if camera motion is active (for motion_source: camera)."""
        with self._lock:
            return self._gate.is_motion_active(frame_time)

    def get_recent_camera_events(
        self, frame_time: float, window_s: float = 5.0
    ) -> list[str]:
        """Return deduplicated non-motion camera event kinds seen recently."""
        cutoff = frame_time - window_s
        with self._lock:
            while self._recent_events and self._recent_events[0][0] < cutoff:
                self._recent_events.popleft()
            return sorted({kind for _, kind in self._recent_events})

    def publish_stats_if_due(self, now_frame_time: float) -> None:
        """Publish provider telemetry to CameraMetrics at ~1 Hz."""
        now_mono = time.monotonic()
        if now_mono - self._last_stats_publish >= 1.0:
            self._publish_stats(now_frame_time=now_frame_time)

    def _publish_stats(
        self, force: bool = False, now_frame_time: float | None = None
    ) -> None:
        if self._camera_metrics is None:
            return
        metrics_dict = getattr(self._camera_metrics, "camera_analytics_stats", None)
        if metrics_dict is None:
            return

        now_mono = time.monotonic()
        if not force and (now_mono - self._last_stats_publish) < 1.0:
            return
        self._last_stats_publish = now_mono

        ts = now_frame_time if now_frame_time is not None else time.time()
        with self._lock:
            cutoff = now_mono - 10.0
            while self._detection_timestamps and self._detection_timestamps[0] < cutoff:
                self._detection_timestamps.popleft()
            det_per_s = len(self._detection_timestamps) / 10.0
            lag_ms = self._buffer.avg_lag_ms
            gate_open = self._gate.is_gate_open(ts)

        provider = self._provider
        if provider is not None:
            provider.stats.detections_per_s = det_per_s
            provider.stats.lag_ms = lag_ms
            stats_payload = provider.stats.to_dict()
        else:
            stats_payload = {
                "provider": self._config.provider.type,
                "connected": False,
                "detections_per_s": 0.0,
                "events_received": 0,
                "last_seen": None,
                "lag_ms": None,
                "reconnects": 0,
                "last_error": None,
            }

        stats_payload["enabled"] = self._config.enabled
        stats_payload["mode"] = self._config.mode.value
        stats_payload["gate_open"] = gate_open
        # Update keys in place without clear() so DictProxy readers never see missing keys
        metrics_dict.update(stats_payload)
