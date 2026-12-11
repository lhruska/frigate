"""Pipeline helpers connecting camera analytics to Frigate's frame loop."""

from __future__ import annotations

from collections import deque
from typing import Any

import numpy as np

from frigate.util.object import (
    get_cluster_candidates,
    get_cluster_region,
    inside_any,
    is_object_filtered,
)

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
) -> None:
    """Attach source, camera_verified, camera_score, and camera_events to objects."""
    if mode == AnalyticsModeEnum.frigate:
        return

    ext_px: list[tuple[ExternalDetection, tuple[int, int, int, int]]] = []
    for ext in ext_detections:
        if ext.is_attribute or ext.is_motion:
            continue
        px_box = normalized_to_pixel_box(ext.box, frame_shape)
        if px_box is not None:
            ext_px.append((ext, px_box))

    for obj in detections.values():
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
                obj["source"] = "both"
                obj["camera_verified"] = True
                obj["camera_score"] = round(best_score, 4)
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
