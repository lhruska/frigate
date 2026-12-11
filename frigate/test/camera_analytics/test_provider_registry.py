"""Unit tests for camera analytics provider registry and alignment helpers."""

from __future__ import annotations

import unittest

from frigate.camera_analytics import (
    DetectionBuffer,
    ExternalDetection,
    ExternalEvent,
    GateController,
    create_provider,
    get_provider_class,
    list_provider_types,
)


class TestProviderRegistry(unittest.TestCase):
    def test_builtin_providers_discovered(self) -> None:
        providers = list_provider_types()
        self.assertIn("tapo_sei", providers)
        self.assertIn("onvif_events", providers)

    def test_create_known_provider(self) -> None:
        provider = create_provider("tapo_sei", camera_name="front", config={})
        self.assertEqual(provider.type_key, "tapo_sei")
        self.assertTrue(provider.capabilities.supports_boxes)

    def test_unknown_provider_raises(self) -> None:
        with self.assertRaises(ValueError):
            get_provider_class("nonexistent_provider")


class TestDetectionBuffer(unittest.TestCase):
    def test_lookup_matches_within_tolerance_and_tracks_lag(self) -> None:
        buf = DetectionBuffer(tolerance_s=0.2, hold_time_s=0.0)
        det = ExternalDetection(
            frame_time=100.0,
            label="person",
            score=0.85,
            box=(0.1, 0.2, 0.4, 0.8),
            source="tapo_sei",
            raw_type=4,
        )
        buf.add(det)

        hit = buf.lookup(100.05)
        self.assertEqual(len(hit), 1)
        self.assertEqual(hit[0].label, "person")
        self.assertIsNotNone(buf.avg_lag_ms)
        self.assertAlmostEqual(buf.avg_lag_ms or 0.0, 50.0, places=1)

        # Outside tolerance with hold_time=0 returns empty
        self.assertEqual(buf.lookup(100.5), [])

    def test_hold_time_preserves_recent_boxes(self) -> None:
        buf = DetectionBuffer(tolerance_s=0.15, hold_time_s=2.0)
        det = ExternalDetection(
            frame_time=200.0,
            label="car",
            score=0.8,
            box=(0.2, 0.3, 0.6, 0.7),
            source="tapo_sei",
            raw_type=6,
        )
        buf.add(det)
        buf.add_batch(200.5, [])

        # Still within hold_time=2.0s
        self.assertEqual(len(buf.lookup(201.0)), 1)
        # Past hold_time=2.0s
        self.assertEqual(buf.lookup(202.5), [])


class TestGateController(unittest.TestCase):
    def test_motion_never_opens_gate(self) -> None:
        gate = GateController(trigger_kinds={"person"}, post_roll_s=10.0)
        gate.update(
            ExternalEvent(
                timestamp=1000.0, kind="motion", active=True, source="onvif_events"
            )
        )
        self.assertFalse(gate.is_gate_open(1000.5))
        self.assertTrue(gate.is_motion_active(1000.5))

    def test_person_trigger_opens_and_honors_post_roll(self) -> None:
        gate = GateController(
            trigger_kinds={"person"}, post_roll_s=10.0, debounce_hold_s=5.0
        )
        gate.update(
            ExternalEvent(
                timestamp=1000.0, kind="person", active=True, source="onvif_events"
            )
        )
        self.assertTrue(gate.is_gate_open(1002.0))

        # Camera pulses false immediately, gate stays open through post_roll
        gate.update(
            ExternalEvent(
                timestamp=1001.0, kind="person", active=False, source="onvif_events"
            )
        )
        self.assertTrue(gate.is_gate_open(1010.5))
        self.assertFalse(gate.is_gate_open(1011.5))

    def test_unconfigured_trigger_ignored(self) -> None:
        gate = GateController(trigger_kinds={"person"}, post_roll_s=10.0)
        gate.update(
            ExternalEvent(
                timestamp=1000.0, kind="animal", active=True, source="onvif_events"
            )
        )
        self.assertFalse(gate.is_gate_open(1000.1))

    def test_stuck_trigger_expires_after_timeout(self) -> None:
        gate = GateController(
            trigger_kinds={"person"}, post_roll_s=5.0, stuck_timeout_s=60.0
        )
        gate.update(
            ExternalEvent(
                timestamp=1000.0, kind="person", active=True, source="onvif_events"
            )
        )
        self.assertTrue(gate.is_gate_open(1050.0))
        self.assertFalse(gate.is_gate_open(1065.0))


if __name__ == "__main__":
    unittest.main()
