"""Standalone CLI for debugging camera analytics providers.

Usage:
    python3 -m frigate.camera_analytics.cli tapo_sei rtsp://camera.example:554/stream2
    python3 -m frigate.camera_analytics.cli onvif_events --host 192.0.2.10 --port 2020
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys

from .provider import create_provider, list_provider_types
from .types import ExternalDetection, ExternalEvent

logger = logging.getLogger(__name__)


async def _run_cli(args: argparse.Namespace) -> int:
    config: dict[str, object] = {}
    if args.provider == "tapo_sei":
        config["input"] = args.target or ""
    elif args.provider == "onvif_events":
        config["host"] = args.host or args.target or ""
        config["port"] = args.port
        config["user"] = args.user
        config["password"] = args.password
        config["transport"] = args.transport

    provider = create_provider(args.provider, camera_name="cli", config=config)
    stop_event = asyncio.Event()

    def on_detection(det: ExternalDetection) -> None:
        print(
            json.dumps(
                {
                    "type": "detection",
                    "frame_time": round(det.frame_time, 3),
                    "label": det.label,
                    "score": round(det.score, 3),
                    "box": [round(v, 4) for v in det.box],
                    "is_attribute": det.is_attribute,
                    "source": det.source,
                }
            ),
            flush=True,
        )

    def on_event(ev: ExternalEvent) -> None:
        print(
            json.dumps(
                {
                    "type": "event",
                    "timestamp": round(ev.timestamp, 3),
                    "kind": ev.kind,
                    "active": ev.active,
                    "source": ev.source,
                    "raw_topic": ev.raw_topic,
                }
            ),
            flush=True,
        )

    task = asyncio.create_task(provider.run(on_detection, on_event, stop_event))
    try:
        if args.duration > 0:
            await asyncio.sleep(args.duration)
            stop_event.set()
        await task
    except KeyboardInterrupt:
        stop_event.set()
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass
    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(
        description="Debug CLI for Frigate camera analytics providers"
    )
    parser.add_argument(
        "provider",
        choices=list_provider_types(),
        help="Provider plugin key",
    )
    parser.add_argument(
        "target",
        nargs="?",
        help="RTSP URL (tapo_sei) or camera host (onvif_events)",
    )
    parser.add_argument("--host", help="Camera host (onvif_events)")
    parser.add_argument("--port", type=int, default=2020, help="ONVIF port")
    parser.add_argument("--user", help="ONVIF username")
    parser.add_argument("--password", help="ONVIF password")
    parser.add_argument(
        "--transport", choices=("pullpoint", "push"), default="pullpoint"
    )
    parser.add_argument(
        "--duration", type=float, default=30.0, help="Run duration in seconds (0=forever)"
    )
    args = parser.parse_args()
    return asyncio.run(_run_cli(args))


if __name__ == "__main__":
    sys.exit(main())
