"""External camera analytics provider framework for Frigate."""

from .align import DetectionBuffer, GateController
from .provider import (
    AnalyticsProvider,
    create_provider,
    get_provider_class,
    list_provider_types,
)
from .types import (
    AnalyticsModeEnum,
    ExternalDetection,
    ExternalEvent,
    ProviderCapabilities,
    ProviderStats,
)

__all__ = [
    "AnalyticsModeEnum",
    "AnalyticsProvider",
    "DetectionBuffer",
    "ExternalDetection",
    "ExternalEvent",
    "GateController",
    "ProviderCapabilities",
    "ProviderStats",
    "create_provider",
    "get_provider_class",
    "list_provider_types",
]
