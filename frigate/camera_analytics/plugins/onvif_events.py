"""Generic ONVIF Events camera analytics provider (PullPoint and Push).

Works with ONVIF Profile S/T cameras including TP-Link Tapo C200, C560WS, and
VIGI C350. Emits normalized boolean ``ExternalEvent`` updates for ``gate`` mode
and ``motion_source: camera``.
"""

from __future__ import annotations

import asyncio
import base64
import datetime as dt
import hashlib
import logging
import os
import socket
import time
import xml.etree.ElementTree as ET
from typing import Any, ClassVar

from ..provider import AnalyticsProvider, DetectionCallback, EventCallback
from ..types import ExternalEvent, ProviderCapabilities

logger = logging.getLogger(__name__)

SOAP_ENV = "http://www.w3.org/2003/05/soap-envelope"
WSSE_NS = "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-secext-1.0.xsd"
WSU_NS = "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-wssecurity-utility-1.0.xsd"
PWD_DIGEST_TYPE = (
    "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-username-token-profile-1.0#PasswordDigest"
)
B64_ENC_TYPE = (
    "http://docs.oasis-open.org/wss/2004/01/oasis-200401-wss-soap-message-security-1.0#Base64Binary"
)

# Normalized mapping from ONVIF SimpleItem data key -> Frigate ExternalEvent kind
SIMPLE_ITEM_KIND_MAP: dict[str, str] = {
    "IsPeople": "person",
    "IsHuman": "person",
    "IsVehicle": "vehicle",
    "IsCar": "vehicle",
    "IsPet": "animal",
    "IsAnimal": "animal",
    "IsPackageDeliver": "package",
    "IsPackagePickup": "package",
    "IsTPSmartEvent": "smart_event",
    "IsMotion": "motion",
    "State": "motion",
    "IsTamper": "tamper",
    "IsLineCross": "linecross",
    "IsIntrusion": "intrusion",
}

TOPIC_KIND_FALLBACK: tuple[tuple[str, str], ...] = (
    ("PeopleDetector/People", "person"),
    ("TPSmartEventDetector/TPSmartEvent", "smart_event"),
    ("LineCrossDetector", "linecross"),
    ("IntrusionDetector", "intrusion"),
    ("TamperDetector", "tamper"),
    ("CellMotionDetector", "motion"),
    ("MotionAlarm", "motion"),
)


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1] if "}" in tag else tag


def _xml_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&apos;")
    )


def build_soap_envelope(
    body_xml: str, username: str | None, password: str | None
) -> bytes:
    """Wrap SOAP body XML with optional WS-Security UsernameToken digest."""
    header = ""
    if username and password is not None:
        nonce = os.urandom(16)
        created = dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
        digest = hashlib.sha1(
            nonce + created.encode("utf-8") + password.encode("utf-8")
        ).digest()
        nonce_b64 = base64.b64encode(nonce).decode("ascii")
        digest_b64 = base64.b64encode(digest).decode("ascii")
        header = (
            "<s:Header>"
            f'<wsse:Security s:mustUnderstand="1" xmlns:wsse="{WSSE_NS}" xmlns:wsu="{WSU_NS}">'
            "<wsse:UsernameToken>"
            f"<wsse:Username>{_xml_escape(username)}</wsse:Username>"
            f'<wsse:Password Type="{PWD_DIGEST_TYPE}">{digest_b64}</wsse:Password>'
            f'<wsse:Nonce EncodingType="{B64_ENC_TYPE}">{nonce_b64}</wsse:Nonce>'
            f"<wsu:Created>{created}</wsu:Created>"
            "</wsse:UsernameToken>"
            "</wsse:Security>"
            "</s:Header>"
        )

    xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        f'<s:Envelope xmlns:s="{SOAP_ENV}">'
        f"{header}"
        f"<s:Body>{body_xml}</s:Body>"
        "</s:Envelope>"
    )
    return xml.encode("utf-8")


def _parse_bool(value: str) -> bool | None:
    lowered = value.strip().lower()
    if lowered in ("true", "1", "yes", "on"):
        return True
    if lowered in ("false", "0", "no", "off"):
        return False
    return None


def parse_onvif_notifications(
    xml_bytes: bytes,
    source_name: str = "onvif_events",
    now: float | None = None,
) -> list[ExternalEvent]:
    """Parse ONVIF NotificationMessage payloads into ExternalEvent objects.

    Handles arbitrary XML attribute ordering (e.g. Tapo puts ``Value`` before
    ``Name`` on ``SimpleItem`` elements).
    """
    timestamp = now if now is not None else time.time()
    try:
        root = ET.fromstring(xml_bytes)
    except ET.ParseError:
        return []

    events: list[ExternalEvent] = []
    for elem in root.iter():
        if _local_name(elem.tag) != "NotificationMessage":
            continue

        topic = ""
        data_items: dict[str, str] = {}

        for child in elem.iter():
            lname = _local_name(child.tag)
            if lname == "Topic" and child.text:
                topic = child.text.strip()
            elif lname == "Data":
                for item in child:
                    if _local_name(item.tag) == "SimpleItem":
                        name = item.attrib.get("Name")
                        val = item.attrib.get("Value")
                        if name is not None and val is not None:
                            data_items[name] = val

        for item_name, raw_val in data_items.items():
            active = _parse_bool(raw_val)
            if active is None:
                continue

            kind = SIMPLE_ITEM_KIND_MAP.get(item_name)
            if kind is None or item_name == "State":
                for suffix, mapped_kind in TOPIC_KIND_FALLBACK:
                    if suffix in topic:
                        kind = mapped_kind
                        break

            if kind is None:
                continue

            events.append(
                ExternalEvent(
                    timestamp=timestamp,
                    kind=kind,
                    active=active,
                    source=source_name,
                    raw_topic=f"{topic}:{item_name}",
                )
            )

    return events


class OnvifEventsProvider(AnalyticsProvider):
    """Async ONVIF PullPoint / Push event provider."""

    type_key: ClassVar[str] = "onvif_events"
    capabilities: ClassVar[ProviderCapabilities] = ProviderCapabilities(
        supports_boxes=False,
        supports_scores=False,
        supports_events=True,
        supports_motion=True,
    )

    def __init__(self, camera_name: str, config: Any) -> None:
        super().__init__(camera_name, config)
        self._host: str = self._cfg("host", "")
        self._port: int = int(self._cfg("port", 2020))
        self._username: str | None = self._cfg("user", None)
        self._password: str | None = self._cfg("password", None)
        self._transport: str = str(self._cfg("transport", "pullpoint")).lower()
        self._last_state: dict[tuple[str, str], bool] = {}

    def _cfg(self, key: str, default: Any) -> Any:
        if isinstance(self.config, dict):
            return self.config.get(key, default)
        return getattr(self.config, key, default)

    def filter_state_changes(
        self, events: list[ExternalEvent]
    ) -> list[ExternalEvent]:
        """Deduplicate repeated ONVIF batch notifications by state transition."""
        changed: list[ExternalEvent] = []
        for event in events:
            key = (event.kind, event.raw_topic)
            if self._last_state.get(key) == event.active:
                continue
            self._last_state[key] = event.active
            changed.append(event)
        return changed

    async def run(
        self,
        on_detection: DetectionCallback,
        on_event: EventCallback,
        stop_event: asyncio.Event,
    ) -> None:
        """Subscribe to ONVIF events with automatic reconnect and backoff."""
        if not self._host:
            logger.error(
                "Camera %s onvif_events provider has no host configured",
                self.camera_name,
            )
            return

        import aiohttp

        backoff_s = 1.0
        # Tapo cameras close TCP sockets after SOAP responses, so force_close
        # prevents aiohttp from trying to reuse stale keep-alive connections.
        timeout = aiohttp.ClientTimeout(total=25.0, sock_connect=6.0, sock_read=15.0)
        connector = aiohttp.TCPConnector(force_close=True)

        async with aiohttp.ClientSession(
            timeout=timeout, connector=connector
        ) as session:
            while not stop_event.is_set():
                connected_at: float | None = None
                try:
                    events_url = await self._discover_events_url(session)
                    connected_at = time.monotonic()
                    if self._transport == "push":
                        await self._run_push(session, events_url, on_event, stop_event)
                    else:
                        await self._run_pullpoint(
                            session, events_url, on_event, stop_event
                        )
                    backoff_s = 1.0
                except asyncio.CancelledError:
                    raise
                except (aiohttp.ClientError, OSError, asyncio.TimeoutError, RuntimeError) as err:
                    # Reset backoff if the session had been healthy for >20s so a
                    # sporadic Tapo socket timeout reconnects in 1s instead of 30s.
                    if (
                        self.stats.connected
                        and connected_at is not None
                        and (time.monotonic() - connected_at) >= 20.0
                    ):
                        backoff_s = 1.0
                    self.stats.connected = False
                    self.stats.reconnects += 1
                    self.stats.last_error = f"{type(err).__name__}: {err}"
                    logger.warning(
                        "Camera %s onvif_events error (%s), retrying in %.1fs",
                        self.camera_name,
                        self.stats.last_error,
                        backoff_s,
                    )
                    try:
                        await asyncio.wait_for(stop_event.wait(), timeout=backoff_s)
                    except asyncio.TimeoutError:
                        pass
                    backoff_s = min(backoff_s * 2.0, 30.0)

        self.stats.connected = False

    async def _soap_post(
        self,
        session: Any,
        url: str,
        body_xml: str,
        timeout: Any | None = None,
    ) -> bytes:
        payload = build_soap_envelope(body_xml, self._username, self._password)
        headers = {
            "Content-Type": "application/soap+xml; charset=utf-8",
            "Connection": "close",
        }
        kwargs: dict[str, Any] = {"data": payload, "headers": headers}
        if timeout is not None:
            kwargs["timeout"] = timeout
        async with session.post(url, **kwargs) as resp:
            raw = await resp.read()
            if resp.status >= 400:
                raise RuntimeError(f"ONVIF HTTP {resp.status}")
            return raw

    async def _discover_events_url(self, session: Any) -> str:
        device_url = f"http://{self._host}:{self._port}/onvif/device_service"
        try:
            raw = await self._soap_post(
                session,
                device_url,
                '<tds:GetCapabilities xmlns:tds="http://www.onvif.org/ver10/device/wsdl">'
                "<tds:Category>Events</tds:Category></tds:GetCapabilities>",
            )
            root = ET.fromstring(raw)
            for elem in root.iter():
                if _local_name(elem.tag) == "Events":
                    for sub in elem.iter():
                        if _local_name(sub.tag) == "XAddr" and sub.text:
                            return sub.text.strip()
        except (ET.ParseError, RuntimeError, OSError):
            pass
        return f"http://{self._host}:{self._port}/onvif/service"

    async def _run_pullpoint(
        self,
        session: Any,
        events_url: str,
        on_event: EventCallback,
        stop_event: asyncio.Event,
    ) -> None:
        raw = await self._soap_post(
            session,
            events_url,
            '<tev:CreatePullPointSubscription xmlns:tev="http://www.onvif.org/ver10/events/wsdl">'
            "<tev:InitialTerminationTime>PT120S</tev:InitialTerminationTime>"
            "</tev:CreatePullPointSubscription>",
        )
        root = ET.fromstring(raw)
        sub_addr = _find_address(root)
        if not sub_addr:
            raise RuntimeError("Missing PullPoint SubscriptionReference Address")

        self.stats.connected = True
        self.stats.last_error = None
        last_renew = time.monotonic()
        consecutive_timeouts = 0

        try:
            while not stop_event.is_set():
                if time.monotonic() - last_renew >= 45.0:
                    try:
                        await self._soap_post(
                            session,
                            sub_addr,
                            '<wsnt:Renew xmlns:wsnt="http://docs.oasis-open.org/wsn/b-2">'
                            "<wsnt:TerminationTime>PT120S</wsnt:TerminationTime>"
                            "</wsnt:Renew>",
                        )
                        last_renew = time.monotonic()
                        consecutive_timeouts = 0
                    except asyncio.TimeoutError:
                        consecutive_timeouts += 1
                        logger.debug(
                            "Camera %s ONVIF Renew timed out (%d/3)",
                            self.camera_name,
                            consecutive_timeouts,
                        )
                        if consecutive_timeouts >= 3:
                            raise
                        continue

                try:
                    pull_raw = await self._soap_post(
                        session,
                        sub_addr,
                        '<tev:PullMessages xmlns:tev="http://www.onvif.org/ver10/events/wsdl">'
                        "<tev:Timeout>PT5S</tev:Timeout>"
                        "<tev:MessageLimit>50</tev:MessageLimit>"
                        "</tev:PullMessages>",
                    )
                    consecutive_timeouts = 0
                except asyncio.TimeoutError:
                    # Quiet cameras on weak WiFi or certain Tapo firmware builds
                    # occasionally delay empty PullMessages replies beyond sock_read;
                    # absorb transient quiet timeouts before recreating the subscription.
                    consecutive_timeouts += 1
                    logger.debug(
                        "Camera %s ONVIF PullMessages timed out (%d/3)",
                        self.camera_name,
                        consecutive_timeouts,
                    )
                    if consecutive_timeouts >= 3:
                        raise
                    continue

                parsed = parse_onvif_notifications(pull_raw, source_name=self.type_key)
                for ev in self.filter_state_changes(parsed):
                    self.stats.events_received += 1
                    self.stats.last_seen = ev.timestamp
                    on_event(ev)
        finally:
            import aiohttp

            try:
                await self._soap_post(
                    session,
                    sub_addr,
                    '<wsnt:Unsubscribe xmlns:wsnt="http://docs.oasis-open.org/wsn/b-2"/>',
                    timeout=aiohttp.ClientTimeout(total=3.0),
                )
            except (aiohttp.ClientError, asyncio.TimeoutError, RuntimeError, OSError):
                pass

    async def _run_push(
        self,
        session: Any,
        events_url: str,
        on_event: EventCallback,
        stop_event: asyncio.Event,
    ) -> None:
        from aiohttp import web

        async def handle_notify(request: web.Request) -> web.Response:
            body = await request.read()
            parsed = parse_onvif_notifications(body, source_name=self.type_key)
            for ev in self.filter_state_changes(parsed):
                self.stats.events_received += 1
                self.stats.last_seen = ev.timestamp
                on_event(ev)
            return web.Response(status=200)

        app = web.Application()
        app.router.add_post("/onvif/notify", handle_notify)
        runner = web.AppRunner(app)
        await runner.setup()

        local_ip = _local_ip_for(self._host)
        site = web.TCPSite(runner, host=local_ip, port=0)
        await site.start()
        sockets = site._server.sockets if site._server else []
        bound_port = sockets[0].getsockname()[1]
        callback_url = f"http://{local_ip}:{bound_port}/onvif/notify"

        sub_addr: str | None = None
        try:
            raw = await self._soap_post(
                session,
                events_url,
                '<wsnt:Subscribe xmlns:wsnt="http://docs.oasis-open.org/wsn/b-2" '
                'xmlns:wsa="http://www.w3.org/2005/08/addressing">'
                "<wsnt:ConsumerReference>"
                f"<wsa:Address>{_xml_escape(callback_url)}</wsa:Address>"
                "</wsnt:ConsumerReference>"
                "<wsnt:InitialTerminationTime>PT120S</wsnt:InitialTerminationTime>"
                "</wsnt:Subscribe>",
            )
            sub_addr = _find_address(ET.fromstring(raw))
            if not sub_addr:
                raise RuntimeError("Missing Push SubscriptionReference Address")

            self.stats.connected = True
            self.stats.last_error = None
            while not stop_event.is_set():
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=45.0)
                    break
                except asyncio.TimeoutError:
                    await self._soap_post(
                        session,
                        sub_addr,
                        '<wsnt:Renew xmlns:wsnt="http://docs.oasis-open.org/wsn/b-2">'
                        "<wsnt:TerminationTime>PT120S</wsnt:TerminationTime>"
                        "</wsnt:Renew>",
                    )
        finally:
            if sub_addr:
                try:
                    await self._soap_post(
                        session,
                        sub_addr,
                        '<wsnt:Unsubscribe xmlns:wsnt="http://docs.oasis-open.org/wsn/b-2"/>',
                    )
                except (RuntimeError, OSError):
                    pass
            await runner.cleanup()


def _find_address(root: ET.Element) -> str | None:
    for elem in root.iter():
        if _local_name(elem.tag) == "Address" and elem.text:
            return elem.text.strip()
    return None


def _local_ip_for(target_host: str) -> str:
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.connect((target_host, 80))
        return str(sock.getsockname()[0])
