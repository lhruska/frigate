"""Pipeline helpers connecting camera analytics to Frigate's frame loop."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from frigate.camera import CameraMetrics
from frigate.config import CameraConfig
from frigate.config.camera.analytics import CameraAnalyticsMotionSourceEnum
from frigate.util.object import (
    get_cluster_candidates,
    get_cluster_region,
    inside_any,
    is_object_filtered,
    reduce_detections,
)

from .manager import CameraAnalyticsManager
from .types import AnalyticsModeEnum, ExternalDetection


def box_iou(
    box_a: tuple[int, int, int, int], box_b: tuple[int, int, int, int]
) -> float:
    """Compute Intersection-over-Union for two (x1, y1, x2, y2) pixel boxes."""
    ix1 = max(box_a[0], box_b[0])
    iy1 = max(box_a[1], box_b[1])
    ix2 = min(box_a[2], box_b[2])
    iy2 = min(box_a[3], box_b[3])

    inter_w = max(0, ix2 - ix1)
    inter_h = max(0, iy2 - iy1)
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0

    area_a = max(0, box_a[2] - box_a[0]) * max(0, box_a[3] - box_a[1])
    area_b = max(0, box_b[2] - box_b[0]) * max(0, box_b[3] - box_b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def normalized_to_pixel_box(
    box: tuple[float, float, float, float],
    frame_shape: tuple[int, int],
) -> tuple[int, int, int, int] | None:
    """Convert normalized (x1, y1, x2, y2) to clamped pixel coordinates."""
    frame_h, frame_w = frame_shape
    x_min = int(max(0, min(frame_w - 1, round(box[0] * frame_w))))
    y_min = int(max(0, min(frame_h - 1, round(box[1] * frame_h))))
    x_max = int(max(0, min(frame_w - 1, round(box[2] * frame_w))))
    y_max = int(max(0, min(frame_h - 1, round(box[3] * frame_h))))
    if x_max <= x_min or y_max <= y_min:
        return None
    return (x_min, y_min, x_max, y_max)


def extract_motion_boxes(
    ext_detections: list[ExternalDetection],
    frame_shape: tuple[int, int],
) -> list[tuple[int, int, int, int]]:
    """Extract pixel-space motion boxes reported by a camera (for classifiers/recordings)."""
    boxes: list[tuple[int, int, int, int]] = []
    for ext in ext_detections:
        if not ext.is_motion:
            continue
        px_box = normalized_to_pixel_box(ext.box, frame_shape)
        if px_box is not None:
            boxes.append(px_box)
    return boxes


def external_detections_to_frigate(
    ext_detections: list[ExternalDetection],
    frame_shape: tuple[int, int],
    objects_to_track: list[str],
    object_filters: dict[str, Any],
    all_attributes: list[str],
) -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
    """Convert ExternalDetection list into Frigate 6-tuple detections.

    Returns ``(object_detections, attribute_detections)`` where each item has
    Frigate's exact shape ``(label, score, box_px, area, ratio, region)``.
    """
    frame_h, frame_w = frame_shape
    full_region = (0, 0, frame_w, frame_h)
    object_detections: list[tuple[Any, ...]] = []
    attribute_detections: list[tuple[Any, ...]] = []

    for ext in ext_detections:
        if ext.is_motion:
            continue
        px_box = normalized_to_pixel_box(ext.box, frame_shape)
        if px_box is None:
            continue

        width = px_box[2] - px_box[0]
        height = px_box[3] - px_box[1]
        area = width * height
        ratio = width / max(1, height)
        det = (ext.label, float(ext.score), px_box, area, ratio, full_region)

        if ext.is_attribute or ext.label in all_attributes:
            attribute_detections.append(det)
            continue

        if is_object_filtered(det, objects_to_track, object_filters):
            continue
        object_detections.append(det)

    return object_detections, attribute_detections


def propose_regions_from_detections(
    ext_detections: list[ExternalDetection],
    frame_shape: tuple[int, int],
    region_min_size: int,
    existing_regions: list[tuple[int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    """Build Frigate square detection regions around external camera boxes."""
    candidate_boxes: list[tuple[int, int, int, int]] = []
    for ext in ext_detections:
        if ext.is_attribute or ext.is_motion:
            continue
        px_box = normalized_to_pixel_box(ext.box, frame_shape)
        if px_box is not None and not inside_any(px_box, existing_regions):
            candidate_boxes.append(px_box)

    if not candidate_boxes:
        return []

    clusters = get_cluster_candidates(frame_shape, region_min_size, candidate_boxes)
    return [
        get_cluster_region(frame_shape, region_min_size, candidate, candidate_boxes)
        for candidate in clusters
    ]


def annotate_tracked_objects(
    detections: dict[str, dict[str, Any]],
    ext_detections: list[ExternalDetection],
    mode: AnalyticsModeEnum,
    frame_shape: tuple[int, int],
    recent_camera_events: list[str] | None = None,
    iou_threshold: float = 0.3,
    verified_objects: dict[str, float] | None = None,
) -> None:
    """Attach source, camera_verified, camera_score, and camera_events to objects.

    When ``verified_objects`` is provided, verification is latched per tracked
    object ID for the lifetime of the track so trailing frames after a camera
    stops emitting boxes (e.g. during Frigate's ``max_disappeared`` grace
    window) do not overwrite ``camera_verified`` back to ``False``.
    """
    if verified_objects is not None:
        for stale_id in [oid for oid in verified_objects if oid not in detections]:
            del verified_objects[stale_id]

    if mode == AnalyticsModeEnum.frigate:
        return

    ext_px: list[tuple[ExternalDetection, tuple[int, int, int, int]]] = []
    for ext in ext_detections:
        if ext.is_attribute or ext.is_motion:
            continue
        px_box = normalized_to_pixel_box(ext.box, frame_shape)
        if px_box is not None:
            ext_px.append((ext, px_box))

    for obj_id, obj in detections.items():
        obj_box = obj.get("box")
        obj_label = obj.get("label")

        if mode == AnalyticsModeEnum.camera:
            obj["source"] = "camera"
            obj["camera_verified"] = True
            obj["camera_score"] = round(float(obj.get("score", 0.0)), 4)
        elif mode == AnalyticsModeEnum.gate:
            obj["source"] = "both"
            obj["camera_verified"] = True
        else:
            best_score: float | None = None
            best_iou = 0.0
            if obj_box is not None:
                px_obj = (
                    int(obj_box[0]),
                    int(obj_box[1]),
                    int(obj_box[2]),
                    int(obj_box[3]),
                )
                for ext, px_ext in ext_px:
                    if ext.label != obj_label:
                        continue
                    iou = box_iou(px_obj, px_ext)
                    if iou >= iou_threshold and iou > best_iou:
                        best_iou = iou
                        best_score = float(ext.score)

            if best_score is not None:
                if verified_objects is not None:
                    best_score = max(best_score, verified_objects.get(obj_id, 0.0))
                    verified_objects[obj_id] = best_score
                obj["source"] = "both"
                obj["camera_verified"] = True
                obj["camera_score"] = round(best_score, 4)
            elif verified_objects is not None and obj_id in verified_objects:
                obj["source"] = "both"
                obj["camera_verified"] = True
                obj["camera_score"] = round(verified_objects[obj_id], 4)
            else:
                obj["source"] = "frigate"
                obj["camera_verified"] = False

        if recent_camera_events:
            obj["camera_events"] = list(recent_camera_events)


class PreRollFrameBuffer:
    """Bounded ring buffer of YUV frames captured while gate mode is closed.

    When a camera trigger opens the gate after an ONVIF latency delay (typically
    1-2 seconds), replaying buffered frames warms up Frigate's motion background
    model and pre-initializes NorfairTracker so the object is active on the very
    first live frame. Setting ``max_frames=0`` disables buffering with zero RAM
    overhead.
    """

    def __init__(self, max_frames: int = 0) -> None:
        self._max_frames = max(0, max_frames)
        self._frames: deque[tuple[float, np.ndarray]] = deque(
            maxlen=self._max_frames if self._max_frames > 0 else None
        )

    @property
    def max_frames(self) -> int:
        return self._max_frames

    def set_capacity(self, max_frames: int) -> None:
        """Resize or disable the ring buffer dynamically on live config updates."""
        new_max = max(0, max_frames)
        if new_max == self._max_frames:
            return
        self._max_frames = new_max
        if new_max == 0:
            self._frames = deque()
        else:
            existing = list(self._frames)[-new_max:]
            self._frames = deque(existing, maxlen=new_max)

    def push(self, frame_time: float, frame: np.ndarray) -> None:
        """Store a copy of frame when buffering is enabled."""
        if self._max_frames <= 0:
            return
        self._frames.append((frame_time, frame.copy()))

    def clear(self) -> None:
        """Release all buffered frames."""
        if self._frames:
            self._frames.clear()

    def drain(self, max_replay_frames: int = 5) -> list[tuple[float, np.ndarray]]:
        """Drain buffered frames in chronological order, subsampling if needed."""
        if not self._frames:
            return []
        items = list(self._frames)
        self._frames.clear()
        if max_replay_frames <= 0 or len(items) <= max_replay_frames:
            return items
        # Uniformly subsample while always keeping the oldest and newest frames
        step = (len(items) - 1) / (max_replay_frames - 1)
        indices = sorted({round(i * step) for i in range(max_replay_frames)})
        return [items[i] for i in indices]

    def __len__(self) -> int:
        return len(self._frames)


@dataclass(slots=True)
class FrameAnalyticsContext:
    """Per-frame camera analytics state returned to ``process_frames``."""

    mode: AnalyticsModeEnum
    active: bool
    gate_open: bool
    gate_just_opened: bool
    ext_detections: list[ExternalDetection]
    motion_boxes: list[tuple[int, int, int, int]]

    @property
    def skip_detection(self) -> bool:
        return self.mode == AnalyticsModeEnum.gate and not self.gate_open

    @property
    def camera_only(self) -> bool:
        return self.mode == AnalyticsModeEnum.camera

    @property
    def propose_only(self) -> bool:
        return self.mode == AnalyticsModeEnum.propose


class CameraAnalyticsPipeline:
    """Thin coordinator encapsulating camera analytics hooks for ``detect.py``."""

    def __init__(
        self,
        camera_config: CameraConfig,
        camera_metrics: CameraMetrics,
        frame_shape: tuple[int, int],
        region_min_size: int,
        all_attributes: list[str],
        analytics_manager: CameraAnalyticsManager | None = None,
    ) -> None:
        self._camera_config = camera_config
        self._frame_shape = frame_shape
        self._region_min_size = region_min_size
        self._all_attributes = all_attributes
        self._owns_manager = analytics_manager is None
        self._manager = (
            CameraAnalyticsManager(camera_config, camera_metrics)
            if analytics_manager is None
            else analytics_manager
        )
        self._prev_gate_open = False
        self._pre_roll = PreRollFrameBuffer(
            max_frames=self._compute_pre_roll_capacity(camera_config)
        )
        self._verified_objects: dict[str, float] = {}
        self._recent_ext_detections: deque[tuple[float, list[ExternalDetection]]] = (
            deque(maxlen=25)
        )

    @staticmethod
    def _compute_pre_roll_capacity(camera_config: CameraConfig) -> int:
        cfg = camera_config.camera_analytics
        if cfg.enabled and cfg.mode == AnalyticsModeEnum.gate:
            return int(round(cfg.gate.pre_roll * camera_config.detect.fps))
        return 0

    def _square_fallback_regions(self) -> list[tuple[int, int, int, int]]:
        frame_h, frame_w = self._frame_shape
        size = min(frame_h, frame_w)
        regions = [(0, 0, size, size)]
        if frame_w > size:
            regions.append((frame_w - size, 0, frame_w, size))
        return regions

    def update_config(self, camera_config: CameraConfig) -> None:
        """Apply live camera_analytics config updates."""
        self._camera_config = camera_config
        self._manager.update_config(camera_config, camera_config.camera_analytics)
        self._pre_roll.set_capacity(self._compute_pre_roll_capacity(camera_config))

    def prepare_frame(
        self,
        frame_time: float,
        frame: np.ndarray,
        motion_detector: Any,
        object_tracker: Any,
        detect_fn: Callable[[np.ndarray, tuple[int, int, int, int]], list[Any]],
    ) -> FrameAnalyticsContext:
        """Evaluate gate/provider state, replay pre-roll if due, and compute motion."""
        cfg = self._camera_config.camera_analytics
        active = cfg.enabled and cfg.mode != AnalyticsModeEnum.frigate
        mode = cfg.mode if active else AnalyticsModeEnum.frigate

        if cfg.enabled:
            self._manager.publish_stats_if_due(frame_time)

        gate_open = True
        gate_just_opened = False
        if mode == AnalyticsModeEnum.gate:
            gate_open = self._manager.is_gate_open(frame_time)
            if gate_open and not self._prev_gate_open:
                gate_just_opened = True
            self._prev_gate_open = gate_open
        else:
            self._prev_gate_open = False
            self._pre_roll.clear()

        if (
            gate_just_opened
            and len(self._pre_roll) > 0
            and self._camera_config.detect.enabled
        ):
            self._replay_pre_roll(motion_detector, object_tracker, detect_fn)

        ext_detections = (
            self._manager.lookup(frame_time)
            if mode
            in (
                AnalyticsModeEnum.verify,
                AnalyticsModeEnum.propose,
                AnalyticsModeEnum.camera,
            )
            else []
        )

        if mode in (AnalyticsModeEnum.frigate, AnalyticsModeEnum.verify) or (
            mode == AnalyticsModeEnum.gate and gate_open
        ):
            motion_boxes = motion_detector.detect(frame)
        elif mode in (AnalyticsModeEnum.propose, AnalyticsModeEnum.camera):
            motion_boxes = extract_motion_boxes(ext_detections, self._frame_shape)
        elif (
            mode == AnalyticsModeEnum.gate
            and not gate_open
            and cfg.motion_source == CameraAnalyticsMotionSourceEnum.camera
            and self._manager.is_motion_active(frame_time)
        ):
            motion_boxes = [(0, 0, 1, 1)]
        else:
            motion_boxes = []

        obj_ext = [d for d in ext_detections if not d.is_motion and not d.is_attribute]
        if obj_ext:
            self._recent_ext_detections.append((frame_time, obj_ext))
        elif self._recent_ext_detections:
            cutoff = frame_time - 2.0
            while (
                self._recent_ext_detections
                and self._recent_ext_detections[0][0] < cutoff
            ):
                self._recent_ext_detections.popleft()

        return FrameAnalyticsContext(
            mode=mode,
            active=active,
            gate_open=gate_open,
            gate_just_opened=gate_just_opened,
            ext_detections=ext_detections,
            motion_boxes=motion_boxes,
        )

    def _replay_pre_roll(
        self,
        motion_detector: Any,
        object_tracker: Any,
        detect_fn: Callable[[np.ndarray, tuple[int, int, int, int]], list[Any]],
    ) -> None:
        pre_frames = self._pre_roll.drain(max_replay_frames=5)
        fallback_regions = self._square_fallback_regions()
        for pre_time, pre_frame in pre_frames:
            pre_motion = motion_detector.detect(pre_frame)
            pre_regions: list[tuple[int, int, int, int]] = []
            if pre_motion and not motion_detector.is_calibrating():
                pre_clusters = get_cluster_candidates(
                    self._frame_shape, self._region_min_size, pre_motion
                )
                pre_regions = [
                    get_cluster_region(
                        self._frame_shape, self._region_min_size, candidate, pre_motion
                    )
                    for candidate in pre_clusters
                ]
            if not pre_regions:
                pre_regions = list(fallback_regions)
            pre_dets: list[Any] = []
            for pre_region in pre_regions:
                pre_dets.extend(detect_fn(pre_frame, pre_region))
            pre_consolidated = reduce_detections(self._frame_shape, pre_dets)
            pre_tracked = [
                d for d in pre_consolidated if d[0] not in self._all_attributes
            ]
            object_tracker.match_and_update(
                f"{self._camera_config.name}_preroll", pre_time, pre_tracked
            )

    def on_detection_skipped(
        self, ctx: FrameAnalyticsContext, frame_time: float, frame: np.ndarray
    ) -> None:
        """Buffer frames while gate mode is closed and detection is enabled."""
        if ctx.skip_detection and self._camera_config.detect.enabled:
            self._pre_roll.push(frame_time, frame)

    def track_camera_detections(
        self,
        ctx: FrameAnalyticsContext,
        frame_name: str,
        frame_time: float,
        object_tracker: Any,
    ) -> list[tuple[Any, ...]]:
        """Feed camera-only detections directly into Frigate's object tracker."""
        ext_obj_dets, ext_attr_dets = external_detections_to_frigate(
            ctx.ext_detections,
            self._frame_shape,
            self._camera_config.objects.track,
            self._camera_config.objects.filters,
            self._all_attributes,
        )
        consolidated = reduce_detections(
            self._frame_shape, ext_obj_dets + ext_attr_dets
        )
        tracked = [d for d in consolidated if d[0] not in self._all_attributes]
        object_tracker.match_and_update(frame_name, frame_time, tracked)
        return consolidated

    def propose_regions(
        self,
        ctx: FrameAnalyticsContext,
        existing_regions: list[tuple[int, int, int, int]],
    ) -> list[tuple[int, int, int, int]]:
        """Build detection regions from camera detections in propose mode."""
        return propose_regions_from_detections(
            ctx.ext_detections,
            self._frame_shape,
            self._region_min_size,
            existing_regions,
        )

    def fallback_startup_regions(
        self,
        ctx: FrameAnalyticsContext,
        current_regions: list[tuple[int, int, int, int]],
    ) -> list[tuple[int, int, int, int]]:
        """Ensure at least one full-frame square region when gate opens cleanly."""
        if ctx.gate_just_opened and not current_regions:
            return self._square_fallback_regions()
        return []

    def extract_proposed_attributes(
        self, ctx: FrameAnalyticsContext
    ) -> list[tuple[Any, ...]]:
        """Extract camera-reported attribute detections (e.g. face) in propose mode."""
        if not ctx.propose_only or not ctx.ext_detections:
            return []
        _, ext_attr_dets = external_detections_to_frigate(
            ctx.ext_detections,
            self._frame_shape,
            self._camera_config.objects.track,
            self._camera_config.objects.filters,
            self._all_attributes,
        )
        return ext_attr_dets

    def annotate(
        self,
        ctx: FrameAnalyticsContext,
        detections: dict[str, dict[str, Any]],
        frame_time: float,
    ) -> None:
        """Annotate tracked objects with sticky verification metadata."""
        if not ctx.active:
            self._verified_objects.clear()
            self._recent_ext_detections.clear()
            return
        if not detections:
            self._verified_objects.clear()
            return
        ext_for_match = ctx.ext_detections
        if (
            ctx.mode == AnalyticsModeEnum.propose
            and not any(not d.is_motion and not d.is_attribute for d in ext_for_match)
            and self._recent_ext_detections
        ):
            cutoff = frame_time - 2.0
            ext_for_match = [
                det
                for ts, dets in self._recent_ext_detections
                if ts >= cutoff
                for det in dets
            ]
        annotate_tracked_objects(
            detections,
            ext_for_match,
            ctx.mode,
            self._frame_shape,
            recent_camera_events=self._manager.get_recent_camera_events(frame_time),
            iou_threshold=0.15 if ctx.mode == AnalyticsModeEnum.propose else 0.3,
            verified_objects=self._verified_objects,
        )

    def stop(self) -> None:
        """Release owned analytics manager resources."""
        if self._owns_manager:
            self._manager.stop()
