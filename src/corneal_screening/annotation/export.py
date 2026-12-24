"""Export annotation records as segmentation masks at original resolution."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from .models import AnnotationRecord, ObjectKind

_SHIFT = 4


def _points(obj) -> np.ndarray:
    return (
        np.round(np.asarray(obj.points, float) * (1 << _SHIFT))
        .astype(np.int32)
        .reshape(-1, 1, 2)
    )


def render_masks(record: AnnotationRecord) -> dict[str, np.ndarray]:
    """Masks: centreline (uint8), instance (uint16 ring label), boundary,
    occluded and uncertain (uint8)."""

    shape = (record.image_height, record.image_width)
    centreline = np.zeros(shape, np.uint8)
    instance = np.zeros(shape, np.uint16)
    boundary = np.zeros(shape, np.uint8)
    occluded = np.zeros(shape, np.uint8)
    uncertain = np.zeros(shape, np.uint8)
    for obj in record.objects:
        pts = _points(obj)
        if obj.kind is ObjectKind.RING_CENTRELINE:
            cv2.polylines(centreline, [pts], obj.closed, 1, 1, cv2.LINE_8, _SHIFT)
            cv2.polylines(
                instance,
                [pts],
                obj.closed,
                int(obj.ring_label or 0),
                1,
                cv2.LINE_8,
                _SHIFT,
            )
        elif obj.kind is ObjectKind.RING_BOUNDARY:
            cv2.polylines(boundary, [pts], obj.closed, 1, 1, cv2.LINE_8, _SHIFT)
        elif obj.kind is ObjectKind.OCCLUDED_REGION:
            cv2.fillPoly(occluded, [pts], 1, cv2.LINE_8, _SHIFT)
        elif obj.kind is ObjectKind.UNCERTAIN_REGION:
            cv2.fillPoly(uncertain, [pts], 1, cv2.LINE_8, _SHIFT)
    return {
        "centreline": centreline,
        "instance": instance,
        "boundary": boundary,
        "occluded": occluded,
        "uncertain": uncertain,
    }


def export_masks(record: AnnotationRecord, directory: Path) -> list[str]:
    directory.mkdir(parents=True, exist_ok=True)
    written = []
    for name, mask in render_masks(record).items():
        path = directory / f"{record.image_id}_{name}.png"
        # Binary masks are saved as 0/255 for viewing; instance keeps labels.
        data = mask if name == "instance" else mask * 255
        cv2.imwrite(str(path), data)
        written.append(path.name)
    return written
