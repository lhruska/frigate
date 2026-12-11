"""Abstract base interface and plugin registry for camera analytics providers."""

from __future__ import annotations

import asyncio
import importlib
import logging
import pkgutil
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, ClassVar

from .types import ExternalDetection, ExternalEvent, ProviderCapabilities, ProviderStats

logger = logging.getLogger(__name__)

DetectionCallback = Callable[[ExternalDetection], None]
EventCallback = Callable[[ExternalEvent], None]


class AnalyticsProvider(ABC):
    """Base class for camera-side object detection and event providers.

    Subclasses placed in ``frigate.camera_analytics.plugins`` are discovered
    automatically by ``type_key``, following the same plugin pattern as
    ``frigate.detectors.plugins``.
    """

    type_key: ClassVar[str]
    capabilities: ClassVar[ProviderCapabilities] = ProviderCapabilities()

    def __init__(self, camera_name: str, config: Any) -> None:
        self.camera_name = camera_name
        self.config = config
        self.stats = ProviderStats(provider=self.type_key)

    @abstractmethod
    async def run(
        self,
        on_detection: DetectionCallback,
        on_event: EventCallback,
        stop_event: asyncio.Event,
    ) -> None:
        """Stream detections and events from the camera until stop_event is set.

        Implementations must perform all network I/O asynchronously, reconnect
        with backoff on transient errors, and release camera subscriptions or
        streams cleanly on cancellation or shutdown.
        """


_registry_loaded = False
_provider_registry: dict[str, type[AnalyticsProvider]] = {}


def _discover_plugins() -> None:
    """Import all plugin modules under frigate.camera_analytics.plugins."""
    global _registry_loaded
    if _registry_loaded:
        return

    from . import plugins

    for _, module_name, _ in pkgutil.iter_modules(
        plugins.__path__, f"{plugins.__name__}."
    ):
        try:
            importlib.import_module(module_name)
        except ImportError as err:
            logger.error(
                "Error importing camera analytics plugin %s: %s", module_name, err
            )

    def _collect_subclasses(cls: type[AnalyticsProvider]) -> None:
        for sub in cls.__subclasses__():
            type_key = getattr(sub, "type_key", None)
            if type_key:
                _provider_registry[type_key] = sub
            _collect_subclasses(sub)

    _collect_subclasses(AnalyticsProvider)
    _registry_loaded = True


def list_provider_types() -> list[str]:
    """Return sorted list of registered camera analytics provider keys."""
    _discover_plugins()
    return sorted(_provider_registry.keys())


def get_provider_class(type_key: str) -> type[AnalyticsProvider]:
    """Look up a provider class by its configuration type key."""
    _discover_plugins()
    provider_cls = _provider_registry.get(type_key)
    if provider_cls is None:
        available = ", ".join(sorted(_provider_registry.keys()))
        raise ValueError(
            f"Unknown camera analytics provider '{type_key}' (available: {available})"
        )
    return provider_cls


def create_provider(
    type_key: str, camera_name: str, config: Any
) -> AnalyticsProvider:
    """Instantiate a registered camera analytics provider."""
    provider_cls = get_provider_class(type_key)
    return provider_cls(camera_name=camera_name, config=config)
