"""Unit tests for Tapo SEI parser, ONVIF events parser, and analytics config."""

from __future__ import annotations

import struct
import unittest
from pathlib import Path

from frigate.camera_analytics.plugins.onvif_events import (
    OnvifEventsProvider,
    parse_onvif_notifications,
)
from frigate.camera_analytics.plugins.tapo_sei import (
    UUID_IPC_DETECTED_BOX,
    UUID_TPLINK_MARKER_BOX,
    RtpNalDepacketizer,
    TapoSeiProvider,
    is_sei_nal,
    parse_sei_nal,
    remove_emulation_prevention,
)
from frigate.camera_analytics.types import AnalyticsModeEnum
from frigate.config.camera.analytics import (
    CameraAnalyticsConfig,
    CameraAnalyticsProviderConfig,
)
from frigate.config.camera.profile import CameraProfileConfig
from frigate.config.camera.updater import CameraConfigUpdateEnum

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"


def _iter_annexb(data: bytes) -> list[bytes]:
    parts = data.split(b"\x00\x00\x00\x01")
    return [p for p in parts if p]


def _encode_sei_size(value: int) -> bytes:
    out = bytearray()
    while value >= 255:
        out.append(0xFF)
        value -= 255
    out.append(value)
    return bytes(out)


def _add_epb(rbsp: bytes) -> bytes:
    out = bytearray()
    zeros = 0
    for byte in rbsp:
        if zeros == 2 and byte in (0, 1, 2, 3):
            out.append(3)
            zeros = 0
        out.append(byte)
        zeros = zeros + 1 if byte == 0 else 0
    return bytes(out)


class TestTapoSeiProvider(unittest.TestCase):
    def test_real_tapo_c560ws_sei_fixture(self) -> None:
        fixture_path = FIXTURES_DIR / "tapo_c560ws_sei_only.h264"
        nals = _iter_annexb(fixture_path.read_bytes())
        self.assertEqual(len(nals), 12)

        empty_count = 0
        people_count = 0
        motion_count = 0

        provider = TapoSeiProvider(camera_name="yard", config={"default_score": 0.82})

        for nal in nals:
            self.assertTrue(is_sei_nal(nal, "h264"))
            msgs = parse_sei_nal(nal, "h264")
            self.assertEqual(len(msgs), 1)
            msg = msgs[0]
            self.assertEqual(msg.uuid, "TPLINKMARKERBOX.")
            if msg.is_empty_marker:
                empty_count += 1
            else:
                dets, events = provider.map_sei_messages(msgs, frame_time=1000.0)
                for det in dets:
                    self.assertLess(det.box[0], det.box[2])
                    self.assertLess(det.box[1], det.box[3])
                    if det.is_motion:
                        self.assertEqual(det.label, "motion")
                        continue
                    self.assertEqual(det.label, "person")
                    self.assertAlmostEqual(det.score, 0.82)
                    self.assertFalse(det.is_attribute)
                    people_count += 1
                for ev in events:
                    self.assertEqual(ev.kind, "motion")
                    motion_count += 1

        self.assertEqual(empty_count, 2)
        self.assertEqual(people_count, 10)
        self.assertGreaterEqual(motion_count, 1)

    def test_face_box_mapped_as_attribute(self) -> None:
        entry_person = struct.pack(">BHHHH", 4, 1000, 1000, 5000, 9000)
        entry_face = struct.pack(">BHHHH", 12, 2000, 1500, 3200, 3000)
        payload = UUID_TPLINK_MARKER_BOX + bytes([1, 2, 0, 0]) + entry_person + entry_face
        nal = bytes([0x06]) + _add_epb(
            _encode_sei_size(5) + _encode_sei_size(len(payload)) + payload + b"\x80"
        )

        msgs = parse_sei_nal(nal, "h264")
        provider = TapoSeiProvider(camera_name="front", config={})
        dets, events = provider.map_sei_messages(msgs, frame_time=50.0)

        self.assertEqual(events, [])
        self.assertEqual(len(dets), 2)
        self.assertEqual(dets[0].label, "person")
        self.assertFalse(dets[0].is_attribute)
        self.assertEqual(dets[1].label, "face")
        self.assertTrue(dets[1].is_attribute)

    def test_h265_ipc_detected_box_764(self) -> None:
        body = bytearray(34)
        body[0] = 0x01
        body[1] = 0x01
        struct.pack_into(">HHHH", body, 19, 1000, 2000, 4000, 6000)
        struct.pack_into(">f", body, 27, 0.93)
        payload = UUID_IPC_DETECTED_BOX + bytes(body)
        rbsp = _encode_sei_size(764) + _encode_sei_size(len(payload)) + payload + b"\x80"
        nal = bytes([0x4E, 0x01]) + _add_epb(rbsp)

        msgs = parse_sei_nal(nal, "h265")
        self.assertEqual(len(msgs), 1)
        self.assertEqual(msgs[0].payload_type, 764)
        self.assertEqual(len(msgs[0].boxes), 1)
        self.assertAlmostEqual(msgs[0].boxes[0].score or 0.0, 0.93, places=3)

    def test_rtp_fua_reassembly(self) -> None:
        depack = RtpNalDepacketizer("h264")
        # FU-A start (NAL type 6) + end
        self.assertEqual(depack.feed(bytes([0x1C, 0x86, 0xAA, 0xBB])), [])
        out = depack.feed(bytes([0x1C, 0x46, 0xCC, 0xDD]))
        self.assertEqual(out, [bytes([0x06, 0xAA, 0xBB, 0xCC, 0xDD])])

    def test_emulation_prevention_strip(self) -> None:
        self.assertEqual(
            remove_emulation_prevention(b"\x00\x00\x03\x01\x00\x00\x03\x00"),
            b"\x00\x00\x01\x00\x00\x00",
        )


class TestOnvifEventsProvider(unittest.TestCase):
    def test_parses_tapo_value_before_name_and_deduplicates(self) -> None:
        xml = b"""<?xml version="1.0" encoding="UTF-8"?>
        <SOAP-ENV:Envelope xmlns:SOAP-ENV="http://www.w3.org/2003/05/soap-envelope"
                           xmlns:wsnt="http://docs.oasis-open.org/wsn/b-2"
                           xmlns:tt="http://www.onvif.org/ver10/schema">
          <SOAP-ENV:Body>
            <wsnt:Notify>
              <wsnt:NotificationMessage>
                <wsnt:Topic>tns1:RuleEngine/PeopleDetector/People</wsnt:Topic>
                <wsnt:Message><tt:Message><tt:Data>
                  <tt:SimpleItem Value="true" Name="IsPeople"/>
                </tt:Data></tt:Message></wsnt:Message>
              </wsnt:NotificationMessage>
              <wsnt:NotificationMessage>
                <wsnt:Topic>tns1:RuleEngine/PeopleDetector/People</wsnt:Topic>
                <wsnt:Message><tt:Message><tt:Data>
                  <tt:SimpleItem Value="true" Name="IsPeople"/>
                </tt:Data></tt:Message></wsnt:Message>
              </wsnt:NotificationMessage>
              <wsnt:NotificationMessage>
                <wsnt:Topic>tns1:RuleEngine/TPSmartEventDetector/TPSmartEvent</wsnt:Topic>
                <wsnt:Message><tt:Message><tt:Data>
                  <tt:SimpleItem Value="true" Name="IsPackageDeliver"/>
                </tt:Data></tt:Message></wsnt:Message>
              </wsnt:NotificationMessage>
            </wsnt:Notify>
          </SOAP-ENV:Body>
        </SOAP-ENV:Envelope>"""

        events = parse_onvif_notifications(xml, now=123.4)
        self.assertEqual(len(events), 3)

        provider = OnvifEventsProvider(camera_name="kitchen", config={})
        deduped = provider.filter_state_changes(events)
        self.assertEqual(len(deduped), 2)
        self.assertEqual(deduped[0].kind, "person")
        self.assertTrue(deduped[0].active)
        self.assertEqual(deduped[1].kind, "package")
        self.assertTrue(deduped[1].active)

    def test_parses_vigi_tp_smart_event_and_specific_item_priority(self) -> None:
        xml = b"""<?xml version="1.0" encoding="UTF-8"?>
        <SOAP-ENV:Envelope xmlns:SOAP-ENV="http://www.w3.org/2003/05/soap-envelope"
                           xmlns:wsnt="http://docs.oasis-open.org/wsn/b-2"
                           xmlns:tt="http://www.onvif.org/ver10/schema">
          <SOAP-ENV:Body>
            <wsnt:Notify>
              <wsnt:NotificationMessage>
                <wsnt:Topic>tns1:RuleEngine/TPSmartEventDetector/TPSmartEvent</wsnt:Topic>
                <wsnt:Message><tt:Message><tt:Data>
                  <tt:SimpleItem Name="IsTPSmartEvent" Value="true"/>
                </tt:Data></tt:Message></wsnt:Message>
              </wsnt:NotificationMessage>
              <wsnt:NotificationMessage>
                <wsnt:Topic>tns1:RuleEngine/TPSmartEventDetector/TPSmartEvent</wsnt:Topic>
                <wsnt:Message><tt:Message><tt:Data>
                  <tt:SimpleItem Name="IsVehicle" Value="true"/>
                </tt:Data></tt:Message></wsnt:Message>
              </wsnt:NotificationMessage>
            </wsnt:Notify>
          </SOAP-ENV:Body>
        </SOAP-ENV:Envelope>"""

        events = parse_onvif_notifications(xml, now=200.0)
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0].kind, "smart_event")
        self.assertTrue(events[0].active)
        self.assertEqual(events[1].kind, "vehicle")
        self.assertTrue(events[1].active)


class TestCameraAnalyticsConfig(unittest.TestCase):
    def test_disabled_by_default(self) -> None:
        cfg = CameraAnalyticsConfig()
        self.assertFalse(cfg.enabled)
        self.assertEqual(cfg.mode, AnalyticsModeEnum.frigate)

    def test_valid_tapo_sei_propose_config(self) -> None:
        cfg = CameraAnalyticsConfig(
            enabled=True,
            mode=AnalyticsModeEnum.propose,
            provider=CameraAnalyticsProviderConfig(
                type="tapo_sei",
                input="rtsp://127.0.0.1:8554/front_sub",
            ),
        )
        self.assertTrue(cfg.enabled)
        self.assertEqual(cfg.mode, AnalyticsModeEnum.propose)

    def test_rejects_box_mode_with_event_only_provider(self) -> None:
        with self.assertRaises(ValueError):
            CameraAnalyticsConfig(
                enabled=True,
                mode=AnalyticsModeEnum.camera,
                provider=CameraAnalyticsProviderConfig(type="onvif_events"),
            )

    def test_rejects_unknown_provider_when_enabled(self) -> None:
        with self.assertRaises(ValueError):
            CameraAnalyticsConfig(
                enabled=True,
                mode=AnalyticsModeEnum.gate,
                provider=CameraAnalyticsProviderConfig(type="does_not_exist"),
            )

    def test_profile_and_updater_support(self) -> None:
        profile = CameraProfileConfig(
            camera_analytics=CameraAnalyticsConfig(
                enabled=True,
                mode=AnalyticsModeEnum.gate,
                provider=CameraAnalyticsProviderConfig(type="onvif_events"),
            )
        )
        self.assertIsNotNone(profile.camera_analytics)
        self.assertEqual(
            CameraConfigUpdateEnum.camera_analytics.value, "camera_analytics"
        )


if __name__ == "__main__":
    unittest.main()
