"""TP-Link Tapo H.264/H.265 SEI camera analytics provider.

Extracts on-camera bounding boxes directly from RTSP RTP video packets without
decoding video frames. Supports:
- SEI payloadType 5 (user_data_unregistered) UUID ``TPLINKMARKERBOX.``
- SEI payloadType 764 UUID ``IPC-DETECTED-BOX``
- Both H.264 (RFC 6184) and H.265 (RFC 7798) over interleaved RTSP TCP
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import os
import re
import struct
import time
import urllib.parse
from dataclasses import dataclass
from typing import Any, ClassVar

from ..provider import AnalyticsProvider, DetectionCallback, EventCallback
from ..types import ExternalDetection, ExternalEvent, ProviderCapabilities

logger = logging.getLogger(__name__)

UUID_TPLINK_MARKER_BOX = b"TPLINKMARKERBOX."
UUID_IPC_DETECTED_BOX = b"IPC-DETECTED-BOX"

TAPO_BOX_TYPES: dict[int, str] = {
    1: "motion",
    2: "linecross",
    3: "area",
    4: "people",
    5: "pet",
    6: "vehicle",
    7: "package",
    8: "visitor",
    9: "baby",
    10: "aipip",
    11: "animal",
    12: "face",
}

DEFAULT_TAPO_LABELS: dict[str, str] = {
    "people": "person",
    "vehicle": "car",
    "pet": "dog",
    "animal": "dog",
    "package": "package",
    "face": "face",
}

EVENT_ONLY_TAPO_TYPES: set[str] = {"motion", "linecross", "area"}
ATTRIBUTE_LABELS: set[str] = {"face", "license_plate"}


@dataclass(frozen=True, slots=True)
class TapoSeiBox:
    """Raw bounding box decoded from a Tapo SEI NAL unit."""

    source_uuid: str
    raw_type: int | None
    type_name: str
    x1: float
    y1: float
    x2: float
    y2: float
    score: float | None = None


@dataclass(frozen=True, slots=True)
class TapoSeiMessage:
    """Single SEI message parsed from an H.264 or H.265 SEI NAL unit."""

    payload_type: int
    payload_size: int
    uuid: str | None = None
    boxes: tuple[TapoSeiBox, ...] = ()
    is_empty_marker: bool = False
    is_heartbeat: bool = False


def remove_emulation_prevention(data: bytes) -> bytes:
    """Remove RBSP emulation-prevention bytes (00 00 03 -> 00 00)."""
    out = bytearray()
    i = 0
    length = len(data)
    while i < length:
        if i + 2 < length and data[i] == 0 and data[i + 1] == 0 and data[i + 2] == 3:
            out.extend((0, 0))
            i += 3
        else:
            out.append(data[i])
            i += 1
    return bytes(out)


def _parse_tplink_marker_box(body: bytes) -> tuple[tuple[TapoSeiBox, ...], bool]:
    """Parse payload following the 16-byte TPLINKMARKERBOX. UUID."""
    if len(body) < 2 or body[0] != 0x01:
        return (), False

    count = body[1]
    if count == 0:
        return (), True

    boxes: list[TapoSeiBox] = []
    offset = 4
    for _ in range(count):
        if offset + 9 > len(body):
            break
        raw_type, x1, y1, x2, y2 = struct.unpack_from(">BHHHH", body, offset)
        boxes.append(
            TapoSeiBox(
                source_uuid="TPLINKMARKERBOX.",
                raw_type=raw_type,
                type_name=TAPO_BOX_TYPES.get(raw_type, f"unknown_{raw_type}"),
                x1=x1 / 10000.0,
                y1=y1 / 10000.0,
                x2=x2 / 10000.0,
                y2=y2 / 10000.0,
            )
        )
        offset += 9
    return tuple(boxes), False


def _parse_ipc_detected_box(body: bytes) -> tuple[tuple[TapoSeiBox, ...], bool]:
    """Parse payload following the 16-byte IPC-DETECTED-BOX UUID."""
    if len(body) >= 34 and body[0] == 0x01 and body[1] == 0x01:
        x1, y1, x2, y2 = struct.unpack_from(">HHHH", body, 19)
        (score,) = struct.unpack_from(">f", body, 27)
        box = TapoSeiBox(
            source_uuid="IPC-DETECTED-BOX",
            raw_type=None,
            type_name="detected",
            x1=x1 / 10000.0,
            y1=y1 / 10000.0,
            x2=x2 / 10000.0,
            y2=y2 / 10000.0,
            score=score,
        )
        return (box,), False

    if len(body) == 18:
        return (), True

    return (), False


def is_sei_nal(nal_unit: bytes, codec: str) -> bool:
    """Return True if nal_unit is an SEI NAL unit for the specified codec."""
    if not nal_unit:
        return False
    if codec == "h264":
        return (nal_unit[0] & 0x1F) == 6
    if codec == "h265":
        return ((nal_unit[0] >> 1) & 0x3F) in (39, 40)
    return False


def parse_sei_nal(nal_unit: bytes, codec: str) -> list[TapoSeiMessage]:
    """Parse all Tapo SEI messages contained in a single H.264/H.265 SEI NAL."""
    if codec == "h264":
        if len(nal_unit) < 2 or (nal_unit[0] & 0x1F) != 6:
            return []
        rbsp = remove_emulation_prevention(nal_unit[1:])
    elif codec == "h265":
        if len(nal_unit) < 3 or ((nal_unit[0] >> 1) & 0x3F) not in (39, 40):
            return []
        rbsp = remove_emulation_prevention(nal_unit[2:])
    else:
        return []

    messages: list[TapoSeiMessage] = []
    pos = 0
    length = len(rbsp)

    while pos < length:
        if rbsp[pos] == 0x80 and pos == length - 1:
            break

        payload_type = 0
        while pos < length and rbsp[pos] == 0xFF:
            payload_type += 255
            pos += 1
        if pos >= length:
            break
        payload_type += rbsp[pos]
        pos += 1

        payload_size = 0
        while pos < length and rbsp[pos] == 0xFF:
            payload_size += 255
            pos += 1
        if pos >= length:
            break
        payload_size += rbsp[pos]
        pos += 1

        if payload_size == 0 or pos + payload_size > length:
            payload = rbsp[pos : min(length, pos + payload_size)]
            pos = length
        else:
            payload = rbsp[pos : pos + payload_size]
            pos += payload_size

        uuid_str: str | None = None
        boxes: tuple[TapoSeiBox, ...] = ()
        is_empty = False
        is_heartbeat = False

        if len(payload) >= 16:
            uuid_bytes = payload[:16]
            body = payload[16:]
            if uuid_bytes == UUID_TPLINK_MARKER_BOX:
                uuid_str = "TPLINKMARKERBOX."
                boxes, is_empty = _parse_tplink_marker_box(body)
            elif uuid_bytes == UUID_IPC_DETECTED_BOX:
                uuid_str = "IPC-DETECTED-BOX"
                boxes, is_heartbeat = _parse_ipc_detected_box(body)

        messages.append(
            TapoSeiMessage(
                payload_type=payload_type,
                payload_size=payload_size,
                uuid=uuid_str,
                boxes=boxes,
                is_empty_marker=is_empty,
                is_heartbeat=is_heartbeat,
            )
        )

    return messages


class RtpNalDepacketizer:
    """Depacketize RFC 6184 (H.264) and RFC 7798 (H.265) RTP payloads into NALs."""

    def __init__(self, codec: str) -> None:
        self.codec = codec
        self._fu_buf = bytearray()
        self._fu_active = False

    def feed(self, payload: bytes) -> list[bytes]:
        """Feed one RTP payload and return zero or more complete NAL units."""
        if not payload:
            return []
        if self.codec == "h264":
            return self._feed_h264(payload)
        if self.codec == "h265":
            return self._feed_h265(payload)
        return []

    def _feed_h264(self, payload: bytes) -> list[bytes]:
        nal_type = payload[0] & 0x1F
        if 1 <= nal_type <= 23:
            self._fu_active = False
            return [payload]
        if nal_type == 24:  # STAP-A
            self._fu_active = False
            nals: list[bytes] = []
            pos = 1
            while pos + 2 <= len(payload):
                size = struct.unpack_from(">H", payload, pos)[0]
                pos += 2
                if size > 0 and pos + size <= len(payload):
                    nals.append(payload[pos : pos + size])
                pos += size
            return nals
        if nal_type == 28 and len(payload) >= 2:  # FU-A
            fu_ind, fu_hdr = payload[0], payload[1]
            start = bool(fu_hdr & 0x80)
            end = bool(fu_hdr & 0x40)
            orig_type = fu_hdr & 0x1F
            if start:
                self._fu_buf = bytearray([(fu_ind & 0xE0) | orig_type])
                self._fu_buf.extend(payload[2:])
                self._fu_active = True
            elif self._fu_active:
                self._fu_buf.extend(payload[2:])
            if end and self._fu_active:
                self._fu_active = False
                return [bytes(self._fu_buf)]
        return []

    def _feed_h265(self, payload: bytes) -> list[bytes]:
        if len(payload) < 2:
            return []
        nal_type = (payload[0] >> 1) & 0x3F
        if nal_type < 48:
            self._fu_active = False
            return [payload]
        if nal_type == 48:  # AP
            self._fu_active = False
            nals: list[bytes] = []
            pos = 2
            while pos + 2 <= len(payload):
                size = struct.unpack_from(">H", payload, pos)[0]
                pos += 2
                if size > 0 and pos + size <= len(payload):
                    nals.append(payload[pos : pos + size])
                pos += size
            return nals
        if nal_type == 49 and len(payload) >= 3:  # FU
            fu_hdr = payload[2]
            start = bool(fu_hdr & 0x80)
            end = bool(fu_hdr & 0x40)
            orig_type = fu_hdr & 0x3F
            if start:
                hdr0 = (payload[0] & 0x81) | (orig_type << 1)
                self._fu_buf = bytearray([hdr0, payload[1]])
                self._fu_buf.extend(payload[3:])
                self._fu_active = True
            elif self._fu_active:
                self._fu_buf.extend(payload[3:])
            if end and self._fu_active:
                self._fu_active = False
                return [bytes(self._fu_buf)]
        return []


def _parse_www_authenticate(header: str) -> tuple[str, dict[str, str]]:
    header = header.strip()
    if header.lower().startswith("basic"):
        return "basic", {}
    if header.lower().startswith("digest"):
        params: dict[str, str] = {}
        for match in re.finditer(r'([a-zA-Z0-9_-]+)=("([^"]*)"|([^,\s]*))', header[6:]):
            key = match.group(1).lower()
            val = match.group(3) if match.group(3) is not None else match.group(4)
            params[key] = val
        return "digest", params
    return "", {}


def _build_auth_header(
    scheme: str,
    params: dict[str, str],
    username: str,
    password: str,
    method: str,
    uri: str,
) -> str:
    if scheme == "basic":
        token = base64.b64encode(f"{username}:{password}".encode()).decode("ascii")
        return f"Basic {token}"
    if scheme == "digest":
        realm = params.get("realm", "")
        nonce = params.get("nonce", "")
        algo = params.get("algorithm", "MD5").upper()
        qop = params.get("qop", "")
        hash_fn = hashlib.sha256 if "256" in algo else hashlib.md5

        def digest_hex(text: str) -> str:
            return hash_fn(text.encode()).hexdigest()

        ha1 = digest_hex(f"{username}:{realm}:{password}")
        ha2 = digest_hex(f"{method}:{uri}")
        if qop:
            nc = "00000001"
            cnonce = os.urandom(8).hex()
            qop_val = "auth" if "auth" in qop.split(",") else qop.split(",")[0]
            resp = digest_hex(f"{ha1}:{nonce}:{nc}:{cnonce}:{qop_val}:{ha2}")
            return (
                f'Digest username="{username}", realm="{realm}", nonce="{nonce}", '
                f'uri="{uri}", qop={qop_val}, nc={nc}, cnonce="{cnonce}", '
                f'response="{resp}"'
            )
        resp = digest_hex(f"{ha1}:{nonce}:{ha2}")
        return (
            f'Digest username="{username}", realm="{realm}", nonce="{nonce}", '
            f'uri="{uri}", response="{resp}"'
        )
    return ""


class TapoSeiProvider(AnalyticsProvider):
    """Async RTSP/RTP SEI provider for TP-Link Tapo cameras."""

    type_key: ClassVar[str] = "tapo_sei"
    capabilities: ClassVar[ProviderCapabilities] = ProviderCapabilities(
        supports_boxes=True,
        supports_scores=True,
        supports_events=True,
        supports_motion=True,
        supports_attributes=("face",),
    )

    def __init__(self, camera_name: str, config: Any) -> None:
        super().__init__(camera_name, config)
        self._input_url: str = getattr(config, "input", "") or (
            config.get("input", "") if isinstance(config, dict) else ""
        )
        raw_labels = getattr(config, "labels", None)
        if raw_labels is None and isinstance(config, dict):
            raw_labels = config.get("labels")
        self._label_map: dict[str, str] = {
            **DEFAULT_TAPO_LABELS,
            **(raw_labels or {}),
        }
        self._default_score: float = float(
            getattr(config, "default_score", None)
            if not isinstance(config, dict)
            else config.get("default_score", 0.8)
            or 0.8
        )
        self._keepalive_interval_s: float = 25.0
        self._io_timeout_s: float = 10.0

    def map_sei_messages(
        self,
        messages: list[TapoSeiMessage],
        frame_time: float,
    ) -> tuple[list[ExternalDetection], list[ExternalEvent]]:
        """Convert parsed Tapo SEI messages into Frigate detections and events."""
        detections: list[ExternalDetection] = []
        events: list[ExternalEvent] = []

        for msg in messages:
            if msg.uuid != "TPLINKMARKERBOX.":
                continue
            for box in msg.boxes:
                if box.type_name in EVENT_ONLY_TAPO_TYPES:
                    events.append(
                        ExternalEvent(
                            timestamp=frame_time,
                            kind=box.type_name,
                            active=True,
                            source=self.type_key,
                            raw_topic=f"tapo_sei:{box.type_name}",
                        )
                    )
                    if box.type_name == "motion":
                        detections.append(
                            ExternalDetection(
                                frame_time=frame_time,
                                label="motion",
                                score=1.0,
                                box=(box.x1, box.y1, box.x2, box.y2),
                                source=self.type_key,
                                raw_type=(
                                    box.raw_type if box.raw_type is not None else 1
                                ),
                                is_motion=True,
                            )
                        )
                    continue

                mapped_label = self._label_map.get(box.type_name)
                if not mapped_label:
                    continue

                score = box.score if box.score is not None else self._default_score
                detections.append(
                    ExternalDetection(
                        frame_time=frame_time,
                        label=mapped_label,
                        score=score,
                        box=(box.x1, box.y1, box.x2, box.y2),
                        source=self.type_key,
                        raw_type=box.raw_type if box.raw_type is not None else box.type_name,
                        is_attribute=mapped_label in ATTRIBUTE_LABELS,
                    )
                )

        return detections, events

    async def run(
        self,
        on_detection: DetectionCallback,
        on_event: EventCallback,
        stop_event: asyncio.Event,
    ) -> None:
        """Maintain an async RTSP-over-TCP connection and emit SEI detections."""
        if not self._input_url:
            logger.error(
                "Camera %s tapo_sei provider has no input URL configured",
                self.camera_name,
            )
            return

        backoff_s = 1.0
        while not stop_event.is_set():
            try:
                await self._stream_once(on_detection, on_event, stop_event)
                backoff_s = 1.0
            except asyncio.CancelledError:
                raise
            except (
                OSError,
                asyncio.TimeoutError,
                asyncio.IncompleteReadError,
                asyncio.LimitOverrunError,
                EOFError,
                RuntimeError,
            ) as err:
                self.stats.connected = False
                self.stats.reconnects += 1
                self.stats.last_error = f"{type(err).__name__}: {err}"
                logger.warning(
                    "Camera %s tapo_sei stream error (%s), retrying in %.1fs",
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

    async def _stream_once(
        self,
        on_detection: DetectionCallback,
        on_event: EventCallback,
        stop_event: asyncio.Event,
    ) -> None:
        parsed = urllib.parse.urlparse(self._input_url)
        host = parsed.hostname or ""
        port = parsed.port or 554
        username = urllib.parse.unquote(parsed.username) if parsed.username else ""
        password = urllib.parse.unquote(parsed.password) if parsed.password else ""
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        clean_url = f"rtsp://{host}:{port}{path}"

        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(host, port, limit=1024 * 1024),
            timeout=self._io_timeout_s,
        )
        cseq = 0
        session_id = ""
        auth_scheme = ""
        auth_params: dict[str, str] = {}

        async def rtsp_request(
            method: str,
            uri: str,
            extra_headers: dict[str, str] | None = None,
            retry_auth: bool = True,
        ) -> tuple[int, dict[str, str], bytes]:
            nonlocal cseq, session_id, auth_scheme, auth_params
            cseq += 1
            lines = [
                f"{method} {uri} RTSP/1.0",
                f"CSeq: {cseq}",
                "User-Agent: FrigateCameraAnalytics/1.0",
            ]
            if session_id:
                lines.append(f"Session: {session_id}")
            if auth_scheme and username:
                auth_val = _build_auth_header(
                    auth_scheme, auth_params, username, password, method, uri
                )
                if auth_val:
                    lines.append(f"Authorization: {auth_val}")
            if extra_headers:
                for key, val in extra_headers.items():
                    lines.append(f"{key}: {val}")
            writer.write(("\r\n".join(lines) + "\r\n\r\n").encode("latin-1"))
            await asyncio.wait_for(writer.drain(), timeout=self._io_timeout_s)

            header_bytes = await asyncio.wait_for(
                reader.readuntil(b"\r\n\r\n"), timeout=self._io_timeout_s
            )
            header_lines = header_bytes[:-4].decode("latin-1").split("\r\n")
            status_parts = header_lines[0].split(" ", 2)
            status_code = int(status_parts[1]) if len(status_parts) >= 2 else 0
            headers: dict[str, str] = {}
            for line in header_lines[1:]:
                if ":" in line:
                    k, v = line.split(":", 1)
                    headers[k.strip().lower()] = v.strip()

            content_len = int(headers.get("content-length", "0"))
            body = (
                await asyncio.wait_for(
                    reader.readexactly(content_len), timeout=self._io_timeout_s
                )
                if content_len > 0
                else b""
            )

            if (
                status_code == 401
                and retry_auth
                and username
                and "www-authenticate" in headers
            ):
                auth_scheme, auth_params = _parse_www_authenticate(
                    headers["www-authenticate"]
                )
                return await rtsp_request(
                    method, uri, extra_headers=extra_headers, retry_auth=False
                )

            if "session" in headers:
                session_id = headers["session"].split(";", 1)[0].strip()

            return status_code, headers, body

        try:
            status, headers, sdp_bytes = await rtsp_request(
                "DESCRIBE", clean_url, extra_headers={"Accept": "application/sdp"}
            )
            if status != 200:
                raise RuntimeError(f"RTSP DESCRIBE returned status {status}")

            codec, video_pt, video_control = _parse_sdp(
                sdp_bytes.decode("latin-1", errors="replace"),
                headers.get("content-base") or headers.get("content-location") or clean_url,
            )

            status, headers, _ = await rtsp_request(
                "SETUP",
                video_control,
                extra_headers={"Transport": "RTP/AVP/TCP;unicast;interleaved=0-1"},
            )
            if status != 200:
                raise RuntimeError(f"RTSP SETUP returned status {status}")

            video_channel = 0
            match = re.search(r"interleaved=(\d+)-(\d+)", headers.get("transport", ""))
            if match:
                video_channel = int(match.group(1))

            status, _, _ = await rtsp_request(
                "PLAY", clean_url, extra_headers={"Range": "npt=0.000-"}
            )
            if status != 200:
                raise RuntimeError(f"RTSP PLAY returned status {status}")

            self.stats.connected = True
            self.stats.last_error = None
            logger.info(
                "Camera %s tapo_sei connected (codec=%s)", self.camera_name, codec
            )

            depacketizer = RtpNalDepacketizer(codec)
            last_keepalive = time.monotonic()

            while not stop_event.is_set():
                now_mono = time.monotonic()
                if now_mono - last_keepalive >= self._keepalive_interval_s:
                    cseq += 1
                    ka_lines = [
                        f"OPTIONS {clean_url} RTSP/1.0",
                        f"CSeq: {cseq}",
                        f"Session: {session_id}",
                    ]
                    if auth_scheme and username:
                        auth_val = _build_auth_header(
                            auth_scheme, auth_params, username, password, "OPTIONS", clean_url
                        )
                        if auth_val:
                            ka_lines.append(f"Authorization: {auth_val}")
                    writer.write(("\r\n".join(ka_lines) + "\r\n\r\n").encode("latin-1"))
                    await writer.drain()
                    last_keepalive = now_mono

                prefix = await asyncio.wait_for(
                    reader.readexactly(1), timeout=self._io_timeout_s
                )
                if prefix != b"$":
                    if prefix == b"R":
                        # Drain complete inline RTSP response (e.g. OPTIONS 200 OK)
                        # including any optional body so '$' RTP framing stays aligned.
                        resp_hdr = await asyncio.wait_for(
                            reader.readuntil(b"\r\n\r\n"), timeout=self._io_timeout_s
                        )
                        hdr_text = (prefix + resp_hdr[:-4]).decode(
                            "latin-1", errors="replace"
                        )
                        content_len = 0
                        for line in hdr_text.split("\r\n")[1:]:
                            if ":" in line:
                                k, v = line.split(":", 1)
                                if k.strip().lower() == "content-length":
                                    try:
                                        content_len = int(v.strip())
                                    except ValueError:
                                        content_len = 0
                        if content_len > 0:
                            await asyncio.wait_for(
                                reader.readexactly(content_len),
                                timeout=self._io_timeout_s,
                            )
                        continue
                    raise RuntimeError(
                        f"RTSP interleaved framing desynchronized (byte=0x{prefix[0]:02x})"
                    )

                chan_len = await asyncio.wait_for(
                    reader.readexactly(3), timeout=self._io_timeout_s
                )
                channel = chan_len[0]
                pkt_len = struct.unpack_from(">H", chan_len, 1)[0]
                frame = await asyncio.wait_for(
                    reader.readexactly(pkt_len), timeout=self._io_timeout_s
                )

                if channel != video_channel or len(frame) < 12:
                    continue

                rtp_payload = _extract_rtp_payload(frame, video_pt)
                if rtp_payload is None:
                    continue

                for nal in depacketizer.feed(rtp_payload):
                    if not is_sei_nal(nal, codec):
                        continue
                    wall_ts = time.time()
                    sei_msgs = parse_sei_nal(nal, codec)
                    detections, events = self.map_sei_messages(sei_msgs, wall_ts)
                    if detections or events:
                        self.stats.last_seen = wall_ts
                    for det in detections:
                        self.stats.events_received += 1
                        on_detection(det)
                    for ev in events:
                        self.stats.events_received += 1
                        on_event(ev)
        finally:
            try:
                if session_id:
                    cseq += 1
                    writer.write(
                        (
                            f"TEARDOWN {clean_url} RTSP/1.0\r\n"
                            f"CSeq: {cseq}\r\nSession: {session_id}\r\n\r\n"
                        ).encode("latin-1")
                    )
                    await asyncio.wait_for(writer.drain(), timeout=0.5)
            except (OSError, asyncio.TimeoutError):
                pass
            writer.close()
            try:
                await asyncio.wait_for(writer.wait_closed(), timeout=1.0)
            except (OSError, asyncio.TimeoutError):
                pass


def _parse_sdp(sdp_text: str, base_url: str) -> tuple[str, int, str]:
    codec = "h264"
    video_pt = -1
    video_control = ""
    in_video = False

    for raw_line in sdp_text.splitlines():
        line = raw_line.strip()
        if line.startswith("m="):
            in_video = line.startswith("m=video ")
            if in_video:
                parts = line.split()
                if len(parts) >= 4 and parts[3].isdigit():
                    video_pt = int(parts[3])
        elif in_video:
            if line.startswith("a=rtpmap:"):
                match = re.match(r"a=rtpmap:(\d+)\s+([A-Za-z0-9_-]+)/", line)
                if match:
                    pt = int(match.group(1))
                    enc = match.group(2).lower()
                    if enc in ("h264", "avc"):
                        video_pt = pt
                        codec = "h264"
                    elif enc in ("h265", "hevc"):
                        video_pt = pt
                        codec = "h265"
            elif line.startswith("a=control:"):
                video_control = line.split(":", 1)[1].strip()

    clean_base = base_url.rstrip("/")
    if video_control.startswith("rtsp://"):
        control_url = video_control
    elif video_control:
        control_url = f"{clean_base}/{video_control.lstrip('/')}"
    else:
        control_url = clean_base

    return codec, video_pt, control_url


def _extract_rtp_payload(frame: bytes, expected_pt: int) -> bytes | None:
    b0, b1 = frame[0], frame[1]
    pt = b1 & 0x7F
    if expected_pt != -1 and pt != expected_pt:
        return None
    csrc_count = b0 & 0x0F
    has_ext = bool(b0 & 0x10)
    has_pad = bool(b0 & 0x20)

    offset = 12 + csrc_count * 4
    if has_ext:
        if offset + 4 > len(frame):
            return None
        ext_len = struct.unpack_from(">H", frame, offset + 2)[0]
        offset += 4 + ext_len * 4

    end = len(frame)
    if has_pad and end > offset:
        end = max(offset, end - frame[-1])

    return frame[offset:end] if offset < end else None
