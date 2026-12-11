"""Pydantic configuration models for external camera analytics."""

from __future__ import annotations

from enum import Enum

from pydantic import Field, model_validator

from frigate.camera_analytics.types import AnalyticsModeEnum

from ..base import FrigateBaseModel

__all__ = [
    "CameraAnalyticsConfig",
    "CameraAnalyticsGateConfig",
    "CameraAnalyticsMotionSourceEnum",
    "CameraAnalyticsProviderConfig",
    "CameraAnalyticsTriggerConfig",
    "OnvifTransportEnum",
]


class OnvifTransportEnum(str, Enum):
    """Transport mechanism for ONVIF event subscriptions."""

    pullpoint = "pullpoint"
    push = "push"


class CameraAnalyticsMotionSourceEnum(str, Enum):
    """Source of recording motion metadata when camera analytics is enabled."""

    frigate = "frigate"
    camera = "camera"


class CameraAnalyticsProviderConfig(FrigateBaseModel):
    """Configuration for a camera analytics provider plugin."""

    type: str = Field(
        default="onvif_events",
        title="Provider type",
        description="Registered camera analytics provider plugin key (for example: onvif_events, tapo_sei).",
    )
    input: str | None = Field(
        default=None,
        title="Stream input URL",
        description="RTSP stream URL for video-embedded analytics providers such as tapo_sei. Defaults to the camera detect input when omitted.",
    )
    host: str | None = Field(
        default=None,
        title="Camera host",
        description="Hostname or IP address for event providers such as onvif_events. Defaults to the camera onvif.host when omitted.",
    )
    port: int | None = Field(
        default=None,
        title="Camera port",
        description="Port for event providers such as onvif_events. Defaults to the camera onvif.port when omitted.",
        ge=1,
        le=65535,
    )
    user: str | None = Field(
        default=None,
        title="Username",
        description="Username for authenticating with the camera analytics endpoint. Defaults to onvif.user when omitted.",
    )
    password: str | None = Field(
        default=None,
        title="Password",
        description="Password for authenticating with the camera analytics endpoint. Defaults to onvif.password when omitted.",
    )
    transport: OnvifTransportEnum = Field(
        default=OnvifTransportEnum.pullpoint,
        title="ONVIF transport",
        description="ONVIF event delivery mode: pullpoint or push webhook.",
    )


class CameraAnalyticsGateConfig(FrigateBaseModel):
    """Timing configuration for gate mode."""

    pre_roll: float = Field(
        default=2.0,
        title="Pre-roll seconds",
        description="Seconds of buffered context to keep before a gate trigger activates.",
        ge=0.0,
        le=30.0,
    )
    post_roll: float = Field(
        default=10.0,
        title="Post-roll seconds",
        description="Seconds to keep Frigate detection active after the camera clears its trigger.",
        ge=0.0,
        le=120.0,
    )
    debounce_hold: float = Field(
        default=5.0,
        title="Debounce hold seconds",
        description="Minimum seconds to keep a pulsing camera trigger active.",
        ge=0.0,
        le=60.0,
    )
    stuck_timeout: float = Field(
        default=300.0,
        title="Stuck trigger timeout seconds",
        description="Maximum seconds a trigger may remain continuously active before being reset as stuck.",
        ge=10.0,
        le=3600.0,
    )


class CameraAnalyticsTriggerConfig(FrigateBaseModel):
    """Per-category trigger toggle for gate mode."""

    enabled: bool = Field(
        default=True,
        title="Trigger enabled",
        description="Whether this camera detection category opens the Frigate detection gate.",
    )


def _default_triggers() -> dict[str, CameraAnalyticsTriggerConfig]:
    return {
        "person": CameraAnalyticsTriggerConfig(enabled=True),
        "vehicle": CameraAnalyticsTriggerConfig(enabled=True),
        "animal": CameraAnalyticsTriggerConfig(enabled=False),
        "package": CameraAnalyticsTriggerConfig(enabled=True),
        "smart_event": CameraAnalyticsTriggerConfig(enabled=True),
    }


def _default_labels() -> dict[str, str]:
    return {
        "people": "person",
        "vehicle": "car",
        "pet": "dog",
        "animal": "dog",
        "package": "package",
        "face": "face",
    }


class CameraAnalyticsConfig(FrigateBaseModel):
    """Configuration for integrating on-camera object detections and events."""

    enabled: bool = Field(
        default=False,
        title="Enable camera analytics",
        description="Enable external on-camera analytics integration for this camera.",
    )
    mode: AnalyticsModeEnum = Field(
        default=AnalyticsModeEnum.frigate,
        title="Analytics mode",
        description="How camera analytics interacts with Frigate detection: frigate, verify, propose, camera, or gate.",
    )
    provider: CameraAnalyticsProviderConfig = Field(
        default_factory=CameraAnalyticsProviderConfig,
        title="Analytics provider",
        description="Provider plugin settings used to receive detections or events from the camera.",
    )
    labels: dict[str, str] = Field(
        default_factory=_default_labels,
        title="Label mapping",
        description="Maps provider-native detection types to Frigate object or attribute labels.",
    )
    default_score: float = Field(
        default=0.8,
        title="Default confidence score",
        description="Confidence score assigned when the camera reports a box without a numeric score.",
        gt=0.0,
        le=1.0,
    )
    hold_time: float = Field(
        default=2.0,
        title="Box hold time seconds",
        description="Seconds to keep the last camera bounding box alive after the camera stops reporting it.",
        ge=0.0,
        le=30.0,
    )
    tolerance_ms: int = Field(
        default=200,
        title="Timestamp alignment tolerance (ms)",
        description="Maximum time difference in milliseconds when matching camera detections to a Frigate video frame.",
        ge=20,
        le=2000,
    )
    gate: CameraAnalyticsGateConfig = Field(
        default_factory=CameraAnalyticsGateConfig,
        title="Gate mode timing",
        description="Window timing settings when mode is set to gate.",
    )
    triggers: dict[str, CameraAnalyticsTriggerConfig] = Field(
        default_factory=_default_triggers,
        title="Gate triggers",
        description="Camera event categories that open the Frigate detection gate. Raw camera motion never opens the gate.",
    )
    motion_source: CameraAnalyticsMotionSourceEnum = Field(
        default=CameraAnalyticsMotionSourceEnum.frigate,
        title="Recording motion source",
        description="Whether recording motion metadata comes from Frigate motion detection or camera motion events.",
    )

    @model_validator(mode="after")
    def validate_mode_and_provider(self) -> CameraAnalyticsConfig:
        """Verify that configured provider exists and supports the selected mode."""
        if not self.enabled:
            return self

        from frigate.camera_analytics.provider import get_provider_class

        provider_cls = get_provider_class(self.provider.type)
        caps = provider_cls.capabilities

        if (
            self.mode
            in (
                AnalyticsModeEnum.propose,
                AnalyticsModeEnum.camera,
            )
            and not caps.supports_boxes
        ):
            raise ValueError(
                f"camera_analytics mode '{self.mode.value}' requires a provider that "
                f"supports bounding boxes, but '{self.provider.type}' does not"
            )

        if self.mode == AnalyticsModeEnum.gate and not caps.supports_events:
            raise ValueError(
                f"camera_analytics mode 'gate' requires a provider that supports "
                f"boolean events, but '{self.provider.type}' does not"
            )

        return self
