"""Unit and end-to-end process_frames() tests for camera analytics modes."""

from __future__ import annotations

import multiprocessing as mp
import queue
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

from frigate.camera import PTZMetrics
from frigate.camera_analytics.pipeline import (
    PreRollFrameBuffer,
    annotate_tracked_objects,
    box_iou,
    external_detections_to_frigate,
    propose_regions_from_detections,
)
from frigate.camera_analytics.types import (
    AnalyticsModeEnum,
    ExternalDetection,
)
from frigate.config import FrigateConfig
from frigate.config.camera.analytics import (
    CameraAnalyticsConfig,
    CameraAnalyticsGateConfig,
    CameraAnalyticsMotionSourceEnum,
    CameraAnalyticsProviderConfig,
)
from frigate.track.norfair_tracker import NorfairTracker
from frigate.video.detect import process_frames


def _make_config(analytics_cfg: CameraAnalyticsConfig) -> FrigateConfig:
    raw = {
        "mqtt": {"enabled": False},
        "cameras": {
            "yard": {
                "ffmpeg": {
                    "inputs": [
                        {
                            "path": "rtsp://127.0.0.1:8554/yard_sub",
                            "roles": ["detect"],
                        }
                    ]
                },
                "detect": {"enabled": True, "width": 1280, "height": 720, "fps": 5},
                "objects": {"track": ["person", "car"]},
                "camera_analytics": analytics_cfg.model_dump(mode="json"),
            }
        },
    }
    return FrigateConfig(**raw)


class _StubAnalyticsManager:
    """Deterministic stub for testing process_frames() without network I/O."""

    def __init__(
        self,
        detections: list[ExternalDetection] | None = None,
        gate_open: bool = False,
        motion_active: bool = False,
        camera_events: list[str] | None = None,
    ) -> None:
        self._detections = detections or []
        self._gate_open = gate_open
        self._motion_active = motion_active
        self._camera_events = camera_events or []
        self.stats_published = 0

    def lookup(self, frame_time: float) -> list[ExternalDetection]:
        return list(self._detections)

    def is_gate_open(self, frame_time: float) -> bool:
        return self._gate_open

    def is_motion_active(self, frame_time: float) -> bool:
        return self._motion_active

    def get_recent_camera_events(self, frame_time: float) -> list[str]:
        return list(self._camera_events)

    def publish_stats_if_due(self, now_frame_time: float) -> None:
        self.stats_published += 1

    def update_config(self, camera_config, new_config) -> None:
        pass

    def stop(self) -> None:
        pass


class _StubFrameManager:
    def __init__(self, frame: np.ndarray) -> None:
        self._frame = frame

    def get(self, name: str, shape: tuple[int, int]) -> np.ndarray:
        return self._frame

    def close(self, name: str) -> None:
        pass

    def delete(self, name: str) -> None:
        pass


class TestPipelineHelpers(unittest.TestCase):
    def test_box_iou_and_annotation(self) -> None:
        self.assertAlmostEqual(box_iou((0, 0, 100, 100), (0, 0, 100, 100)), 1.0)
        self.assertEqual(box_iou((0, 0, 50, 50), (100, 100, 150, 150)), 0.0)

        detections = {
            "obj1": {"label": "person", "box": (100, 100, 300, 500), "score": 0.9},
            "obj2": {"label": "car", "box": (800, 100, 1000, 300), "score": 0.8},
        }
        ext = [
            ExternalDetection(
                frame_time=1.0,
                label="person",
                score=0.82,
                box=(100 / 1280, 100 / 720, 300 / 1280, 500 / 720),
                source="tapo_sei",
                raw_type=4,
            )
        ]
        annotate_tracked_objects(
            detections,
            ext,
            AnalyticsModeEnum.verify,
            (720, 1280),
            recent_camera_events=["linecross"],
        )
        self.assertEqual(detections["obj1"]["source"], "both")
        self.assertTrue(detections["obj1"]["camera_verified"])
        self.assertAlmostEqual(detections["obj1"]["camera_score"], 0.82)
        self.assertEqual(detections["obj1"]["camera_events"], ["linecross"])

        self.assertEqual(detections["obj2"]["source"], "frigate")
        self.assertFalse(detections["obj2"]["camera_verified"])

    def test_annotate_sticky_latch_and_eviction(self) -> None:
        verified: dict[str, float] = {}
        ext = [
            ExternalDetection(
                frame_time=1.0,
                label="person",
                score=0.82,
                box=(100 / 1280, 100 / 720, 300 / 1280, 500 / 720),
                source="tapo_sei",
                raw_type=4,
            )
        ]

        # Frame 1: matched with camera box -> latched
        det_frame1 = {
            "obj1": {"label": "person", "box": (100, 100, 300, 500), "score": 0.9}
        }
        annotate_tracked_objects(
            det_frame1,
            ext,
            AnalyticsModeEnum.propose,
            (720, 1280),
            verified_objects=verified,
        )
        self.assertTrue(det_frame1["obj1"]["camera_verified"])
        self.assertEqual(det_frame1["obj1"]["source"], "both")
        self.assertAlmostEqual(det_frame1["obj1"]["camera_score"], 0.82)
        self.assertIn("obj1", verified)

        # Frame 2: camera stops emitting box (trailing disappeared frame) -> latch preserved
        det_frame2 = {
            "obj1": {"label": "person", "box": (105, 100, 305, 500), "score": 0.9}
        }
        annotate_tracked_objects(
            det_frame2,
            [],
            AnalyticsModeEnum.propose,
            (720, 1280),
            verified_objects=verified,
        )
        self.assertTrue(det_frame2["obj1"]["camera_verified"])
        self.assertEqual(det_frame2["obj1"]["source"], "both")
        self.assertAlmostEqual(det_frame2["obj1"]["camera_score"], 0.82)

        # Frame 3: track ended -> evicted from latch dict
        annotate_tracked_objects(
            {},
            [],
            AnalyticsModeEnum.propose,
            (720, 1280),
            verified_objects=verified,
        )
        self.assertEqual(verified, {})

    def test_propose_regions_creates_square_regions(self) -> None:
        ext = [
            ExternalDetection(
                frame_time=1.0,
                label="person",
                score=0.8,
                box=(0.4, 0.3, 0.5, 0.6),
                source="tapo_sei",
                raw_type=4,
            )
        ]
        regions = propose_regions_from_detections(ext, (720, 1280), 300, [])
        self.assertEqual(len(regions), 1)
        x1, y1, x2, y2 = regions[0]
        self.assertEqual(x2 - x1, y2 - y1)
        self.assertGreaterEqual(x2 - x1, 300)

    def test_external_detections_separates_attributes(self) -> None:
        ext = [
            ExternalDetection(1.0, "person", 0.85, (0.2, 0.2, 0.4, 0.8), "tapo_sei", 4),
            ExternalDetection(
                1.0,
                "face",
                0.85,
                (0.25, 0.25, 0.35, 0.4),
                "tapo_sei",
                12,
                is_attribute=True,
            ),
        ]
        objs, attrs = external_detections_to_frigate(
            ext, (720, 1280), ["person"], {}, ["face"]
        )
        self.assertEqual(len(objs), 1)
        self.assertEqual(objs[0][0], "person")
        self.assertEqual(len(attrs), 1)
        self.assertEqual(attrs[0][0], "face")

    def test_pre_roll_buffer_disabled_and_subsampling(self) -> None:
        disabled = PreRollFrameBuffer(max_frames=0)
        frame = np.zeros((4, 4), dtype=np.uint8)
        disabled.push(1.0, frame)
        self.assertEqual(len(disabled), 0)
        self.assertEqual(disabled.drain(), [])

        buf = PreRollFrameBuffer(max_frames=10)
        for i in range(12):
            buf.push(100.0 + i * 0.2, np.full((2, 2), i, dtype=np.uint8))
        self.assertEqual(len(buf), 10)
        replayed = buf.drain(max_replay_frames=5)
        self.assertEqual(len(buf), 0)
        self.assertEqual(len(replayed), 5)
        # Oldest retained (i=2) and newest (i=11) are preserved in order
        self.assertAlmostEqual(replayed[0][0], 100.4)
        self.assertAlmostEqual(replayed[-1][0], 102.2)


class TestProcessFramesAnalyticsModes(unittest.TestCase):
    def _run_frames(
        self,
        analytics_cfg: CameraAnalyticsConfig,
        stub_manager: _StubAnalyticsManager,
        detector_outputs: list[tuple[str, float, tuple[float, float, float, float]]] | None = None,
        num_frames: int = 2,
    ) -> tuple[list[tuple], MagicMock, MagicMock]:
        config = _make_config(analytics_cfg)
        cam_cfg = config.cameras["yard"]
        model_cfg = list(config.detectors.values())[0].model

        frame_queue: queue.Queue = queue.Queue()
        detected_queue: queue.Queue = queue.Queue()
        for idx in range(num_frames):
            frame_queue.put((f"frame_{idx}", 1000.0 + idx * 0.2))

        yuv_frame = np.zeros((720 * 3 // 2, 1280), dtype=np.uint8)
        frame_manager = _StubFrameManager(yuv_frame)

        motion_detector = MagicMock()
        motion_detector.detect.return_value = []
        motion_detector.is_calibrating.return_value = False

        object_detector = MagicMock()
        object_detector.detect.return_value = detector_outputs or []
        object_detector.fps.eps.return_value = 0.0

        ptz_metrics = PTZMetrics(autotracker_enabled=False)
        tracker = NorfairTracker(cam_cfg, ptz_metrics)
        camera_metrics = MagicMock()
        camera_metrics.frame_queue = frame_queue
        stop_event = mp.Event()
        requestor = MagicMock()

        region_grid = [
            [{"box": (0, 0, 640, 360), "sizes": []}, {"box": (640, 0, 1280, 360), "sizes": []}],
            [{"box": (0, 360, 640, 720), "sizes": []}, {"box": (640, 360, 1280, 720), "sizes": []}],
        ]

        with patch(
            "frigate.video.detect.CameraConfigUpdateSubscriber"
        ) as mock_sub_cls:
            mock_sub_cls.return_value.check_for_updates.return_value = {}
            process_frames(
                requestor=requestor,
                frame_queue=frame_queue,
                frame_shape=(720, 1280),
                model_config=model_cfg,
                camera_config=cam_cfg,
                frame_manager=frame_manager,
                motion_detector=motion_detector,
                object_detector=object_detector,
                object_tracker=tracker,
                detected_objects_queue=detected_queue,
                camera_metrics=camera_metrics,
                stop_event=stop_event,
                ptz_metrics=ptz_metrics,
                region_grid=region_grid,
                exit_on_empty=True,
                analytics_manager=stub_manager,  # type: ignore[arg-type]
            )

        outputs = []
        while not detected_queue.empty():
            outputs.append(detected_queue.get_nowait())
        return outputs, motion_detector, object_detector

    def test_camera_mode_skips_motion_and_detector_and_tracks_person_with_face(
        self,
    ) -> None:
        cfg = CameraAnalyticsConfig(
            enabled=True,
            mode=AnalyticsModeEnum.camera,
            provider=CameraAnalyticsProviderConfig(type="tapo_sei"),
        )
        stub = _StubAnalyticsManager(
            detections=[
                ExternalDetection(
                    1000.0, "person", 0.85, (0.3, 0.2, 0.5, 0.8), "tapo_sei", 4
                ),
                ExternalDetection(
                    1000.0,
                    "face",
                    0.85,
                    (0.35, 0.22, 0.45, 0.36),
                    "tapo_sei",
                    12,
                    is_attribute=True,
                ),
            ]
        )

        outputs, motion_det, obj_det = self._run_frames(cfg, stub, num_frames=4)
        self.assertEqual(motion_det.detect.call_count, 0)
        self.assertEqual(obj_det.detect.call_count, 0)
        self.assertEqual(len(outputs), 4)

        _, _, _, detections, _, _ = outputs[-1]
        self.assertEqual(len(detections), 1)
        tracked = next(iter(detections.values()))
        self.assertEqual(tracked["label"], "person")
        self.assertEqual(tracked["source"], "camera")
        self.assertTrue(tracked["camera_verified"])
        self.assertEqual(len(tracked["attributes"]), 1)
        self.assertEqual(tracked["attributes"][0]["label"], "face")

    def test_propose_mode_skips_motion_and_runs_detector_only_on_camera_region(
        self,
    ) -> None:
        cfg = CameraAnalyticsConfig(
            enabled=True,
            mode=AnalyticsModeEnum.propose,
            provider=CameraAnalyticsProviderConfig(type="tapo_sei"),
        )
        stub = _StubAnalyticsManager(
            detections=[
                ExternalDetection(
                    1000.0, "person", 0.8, (0.35, 0.25, 0.5, 0.75), "tapo_sei", 4
                ),
            ]
        )
        # Detector returns a normalized person box inside the proposed region (y1, x1, y2, x2)
        outputs, motion_det, obj_det = self._run_frames(
            cfg,
            stub,
            detector_outputs=[("person", 0.92, (0.15, 0.2, 0.85, 0.75))],
            num_frames=4,
        )
        self.assertEqual(motion_det.detect.call_count, 0)
        self.assertGreaterEqual(obj_det.detect.call_count, 1)

        _, _, _, detections, _, regions = outputs[-1]
        self.assertGreaterEqual(len(regions), 1)
        self.assertEqual(len(detections), 1)
        tracked = next(iter(detections.values()))
        self.assertEqual(tracked["source"], "both")
        self.assertTrue(tracked["camera_verified"])

    def test_propose_mode_preserves_camera_verified_after_camera_box_disappears(
        self,
    ) -> None:
        cfg = CameraAnalyticsConfig(
            enabled=True,
            mode=AnalyticsModeEnum.propose,
            provider=CameraAnalyticsProviderConfig(type="tapo_sei"),
        )

        class _DisappearingSeiStub(_StubAnalyticsManager):
            def lookup(self, frame_time: float) -> list[ExternalDetection]:
                # Camera emits SEI box on first 2 frames, then stops while Frigate
                # keeps tracking the object through its disappeared window.
                if frame_time <= 1000.25:
                    return [
                        ExternalDetection(
                            frame_time,
                            "person",
                            0.84,
                            (0.35, 0.25, 0.5, 0.75),
                            "tapo_sei",
                            4,
                        )
                    ]
                return []

        stub = _DisappearingSeiStub()
        outputs, motion_det, _ = self._run_frames(
            cfg,
            stub,
            detector_outputs=[("person", 0.91, (0.15, 0.2, 0.85, 0.75))],
            num_frames=5,
        )
        self.assertEqual(motion_det.detect.call_count, 0)
        # Last frame has no SEI boxes, yet the tracked object must retain verification
        _, _, _, detections, _, _ = outputs[-1]
        self.assertEqual(len(detections), 1)
        tracked = next(iter(detections.values()))
        self.assertEqual(tracked["source"], "both")
        self.assertTrue(tracked["camera_verified"])
        self.assertAlmostEqual(tracked["camera_score"], 0.84)

    def test_propose_mode_forwards_camera_motion_boxes_without_running_detector(
        self,
    ) -> None:
        cfg = CameraAnalyticsConfig(
            enabled=True,
            mode=AnalyticsModeEnum.propose,
            provider=CameraAnalyticsProviderConfig(type="tapo_sei"),
        )
        stub = _StubAnalyticsManager(
            detections=[
                ExternalDetection(
                    1000.0,
                    "motion",
                    1.0,
                    (0.1, 0.2, 0.4, 0.6),
                    "tapo_sei",
                    1,
                    is_motion=True,
                ),
            ]
        )
        outputs, motion_det, obj_det = self._run_frames(cfg, stub, num_frames=2)
        self.assertEqual(motion_det.detect.call_count, 0)
        self.assertEqual(obj_det.detect.call_count, 0)
        _, _, _, detections, motion_boxes, regions = outputs[-1]
        self.assertEqual(detections, {})
        self.assertEqual(regions, [])
        self.assertEqual(len(motion_boxes), 1)
        self.assertEqual(motion_boxes[0], (128, 144, 512, 432))

    def test_gate_mode_closed_skips_motion_and_detector_with_camera_motion_marker(
        self,
    ) -> None:
        cfg = CameraAnalyticsConfig(
            enabled=True,
            mode=AnalyticsModeEnum.gate,
            provider=CameraAnalyticsProviderConfig(type="onvif_events"),
            motion_source=CameraAnalyticsMotionSourceEnum.camera,
        )
        stub = _StubAnalyticsManager(gate_open=False, motion_active=True)
        outputs, motion_det, obj_det = self._run_frames(cfg, stub, num_frames=2)

        self.assertEqual(motion_det.detect.call_count, 0)
        self.assertEqual(obj_det.detect.call_count, 0)
        _, _, _, detections, motion_boxes, _ = outputs[-1]
        self.assertEqual(detections, {})
        self.assertEqual(motion_boxes, [(0, 0, 1, 1)])

    def test_gate_mode_open_runs_frigate_detection(self) -> None:
        cfg = CameraAnalyticsConfig(
            enabled=True,
            mode=AnalyticsModeEnum.gate,
            provider=CameraAnalyticsProviderConfig(type="onvif_events"),
        )
        stub = _StubAnalyticsManager(gate_open=True)
        _, motion_det, obj_det = self._run_frames(cfg, stub, num_frames=2)

        self.assertEqual(motion_det.detect.call_count, 2)
        self.assertGreaterEqual(obj_det.detect.call_count, 1)

    def test_gate_mode_pre_roll_initializes_tracker_on_first_open_frame(self) -> None:
        cfg = CameraAnalyticsConfig(
            enabled=True,
            mode=AnalyticsModeEnum.gate,
            provider=CameraAnalyticsProviderConfig(type="onvif_events"),
            gate=CameraAnalyticsGateConfig(pre_roll=2.0, post_roll=10.0),
        )

        class _DelayedOpenStub(_StubAnalyticsManager):
            def is_gate_open(self, frame_time: float) -> bool:
                # Closed for first 3 frames (1000.0, 1000.2, 1000.4), opens on frame #4 (1000.6)
                return frame_time >= 1000.6

        stub = _DelayedOpenStub()
        outputs, motion_det, obj_det = self._run_frames(
            cfg,
            stub,
            detector_outputs=[("person", 0.9, (0.2, 0.2, 0.8, 0.6))],
            num_frames=4,
        )
        # During the 3 closed frames no objects existed; on the VERY FIRST open frame (#4),
        # replayed pre-roll frames have already initialized the NorfairTracker!
        self.assertEqual(outputs[2][3], {})
        _, _, _, detections, _, _ = outputs[3]
        self.assertGreaterEqual(len(detections), 1)
        self.assertTrue(all(d["label"] == "person" for d in detections.values()))
        self.assertTrue(all(d.get("source") == "both" for d in detections.values()))
        self.assertTrue(all(d.get("camera_verified") is True for d in detections.values()))
        # motion_detector warmed up on 3 pre-roll frames + 1 live open frame = 4 calls
        self.assertEqual(motion_det.detect.call_count, 4)
        self.assertGreaterEqual(obj_det.detect.call_count, 4)


if __name__ == "__main__":
    unittest.main()
