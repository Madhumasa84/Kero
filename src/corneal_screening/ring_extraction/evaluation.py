"""Ground-truth metrics for ring extraction on synthetic scenes.

A *track* is a list of observed polylines (``(N, 2)`` arrays, image pixels)
belonging to one extracted ring. Inferred bridges are never part of a track's
observed points and are not scored as observations.

Definitions (tolerance ``tau`` in pixels, default 1.5):

* centreline precision: fraction of predicted points (resampled every
  ~0.5 px) whose distance to the nearest *visible* ground-truth centreline is
  at most ``tau``;
* centreline recall: fraction of visible ground-truth points within ``tau``
  of a predicted point;
* localisation error: point-to-polyline distance of matched predicted points;
* Dice / IoU: overlap of the predicted and ground-truth centrelines rasterised
  one pixel wide and dilated by one pixel (a tolerant centreline overlap, not
  a ring-band segmentation score);
* instance purity: fraction of a track's matched points on its majority
  ground-truth ring;
* identity switches: changes of the matched ground-truth ring along a track,
  ignoring runs shorter than three points;
* false-positive ring: a track with fewer than half of its points matched;
* recovered ring: a ground-truth ring whose visible length is at least half
  covered by one track of purity >= 0.9;
* missed visible segment: a visible ground-truth run of at least five pixels
  with under half of its points recalled;
* ring completeness (v2.1): for each visible ground-truth ring, the largest
  fraction of its visible length matched by a *single* track of purity
  >= 0.9, averaged over rings (1.0 = every visible ring is one pure track;
  fragmentation and switches lower it);
* tracks per recovered ring (v2.1): non-false-positive tracks whose majority
  ring is a recovered ring, divided by the recovered rings (1.0 = one track
  per ring).
"""

from __future__ import annotations

import cv2
import numpy as np

from .synthetic import SyntheticScene

_RASTER = 4  # sub-pixel raster factor for nearest-point queries


def resample(polyline: np.ndarray, step: float = 0.5) -> np.ndarray:
    if len(polyline) < 2:
        return polyline.astype(np.float64)
    seg = np.hypot(*np.diff(polyline, axis=0).T)
    arc = np.concatenate([[0], np.cumsum(seg)])
    if arc[-1] <= 0:
        return polyline[:1].astype(np.float64)
    target = np.arange(0, arc[-1] + 1e-9, step)
    return np.stack(
        [
            np.interp(target, arc, polyline[:, 0]),
            np.interp(target, arc, polyline[:, 1]),
        ],
        axis=1,
    )


class _NearestPoints:
    """Nearest reference point by a labelled distance transform on a fine grid."""

    def __init__(self, points: np.ndarray, shape: tuple[int, int]):
        self.points = points
        height, width = shape
        self.shape = (height * _RASTER, width * _RASTER)
        grid = np.ones(self.shape, np.uint8)
        self.lookup = np.zeros(1, np.int64)
        if len(points):
            cells = np.round(points * _RASTER + (_RASTER - 1) / 2).astype(int)
            ok = (
                (cells[:, 0] >= 0)
                & (cells[:, 0] < self.shape[1])
                & (cells[:, 1] >= 0)
                & (cells[:, 1] < self.shape[0])
            )
            cells, index = cells[ok], np.flatnonzero(ok)
            grid[cells[:, 1], cells[:, 0]] = 0
            _, labels = cv2.distanceTransformWithLabels(
                grid, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL
            )
            self.labels = labels
            # Map each zero pixel's label to a reference point index.
            lookup = np.full(int(labels.max()) + 1, -1, np.int64)
            lookup[labels[cells[:, 1], cells[:, 0]]] = index
            self.lookup = lookup
        else:
            self.labels = None

    def query(self, queries: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.labels is None or not len(queries):
            return np.full(len(queries), np.inf), np.full(len(queries), -1)
        cells = np.round(queries * _RASTER + (_RASTER - 1) / 2).astype(int)
        cells[:, 0] = np.clip(cells[:, 0], 0, self.shape[1] - 1)
        cells[:, 1] = np.clip(cells[:, 1], 0, self.shape[0] - 1)
        index = self.lookup[self.labels[cells[:, 1], cells[:, 0]]]
        distance = np.where(
            index >= 0,
            np.hypot(*(queries - self.points[np.maximum(index, 0)]).T),
            np.inf,
        )
        return distance, index


def _visible_gt(scene: SyntheticScene):
    points, ids = [], []
    for ring in scene.rings:
        closed = np.vstack([ring.points_xy, ring.points_xy[:1]])
        vis = np.append(ring.visible, ring.visible[0])
        both = vis[:-1] & vis[1:]
        for start, stop in _runs(both):
            dense = resample(closed[start : stop + 1], 0.25)
            points.append(dense)
            ids.append(np.full(len(dense), ring.ring_id))
    if not points:
        return np.zeros((0, 2)), np.zeros(0, int)
    return np.vstack(points), np.concatenate(ids)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """(start, stop) index ranges (inclusive of stop+1 vertex) of True runs."""

    indices = np.flatnonzero(mask)
    if not len(indices):
        return []
    breaks = np.flatnonzero(np.diff(indices) > 1) + 1
    return [(int(run[0]), int(run[-1] + 1)) for run in np.split(indices, breaks)]


def _raster(polylines: list[np.ndarray], shape) -> np.ndarray:
    canvas = np.zeros(shape, np.uint8)
    for line in polylines:
        if len(line) >= 2:
            cv2.polylines(
                canvas,
                [np.round(line * 16).astype(np.int32).reshape(-1, 1, 2)],
                False,
                1,
                1,
                cv2.LINE_8,
                4,
            )
        elif len(line) == 1:
            x, y = np.round(line[0]).astype(int)
            if 0 <= y < shape[0] and 0 <= x < shape[1]:
                canvas[y, x] = 1
    return cv2.dilate(canvas, np.ones((3, 3), np.uint8))


def _collapse_short_runs(labels: list[int], minimum: int = 3) -> list[int]:
    runs: list[list[int]] = []
    for value in labels:
        if runs and runs[-1][0] == value:
            runs[-1][1] += 1
        else:
            runs.append([value, 1])
    return [value for value, count in runs if count >= minimum]


def score_tracks(
    tracks: list[list[np.ndarray]],
    scene: SyntheticScene,
    tau: float = 1.5,
) -> dict:
    shape = scene.image_bgr.shape[:2]
    gt_points, gt_ids = _visible_gt(scene)
    gt_index = _NearestPoints(gt_points, shape)
    predicted_lines = [resample(line, 0.5) for track in tracks for line in track]
    predicted = np.vstack(predicted_lines) if predicted_lines else np.zeros((0, 2))
    pred_index = _NearestPoints(predicted, shape)
    distance, nearest = gt_index.query(predicted)
    matched = distance <= tau
    gt_distance, _ = pred_index.query(gt_points)
    recalled = gt_distance <= tau
    precision = float(matched.mean()) if len(predicted) else None
    recall = float(recalled.mean()) if len(gt_points) else None
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision is not None and recall is not None and precision + recall > 0
        else (0.0 if precision is not None and recall is not None else None)
    )
    errors = distance[matched]
    gt_raster = (
        _raster([gt_points[gt_ids == ring_id] for ring_id in np.unique(gt_ids)], shape)
        if len(gt_points)
        else np.zeros(shape, np.uint8)
    )
    # GT points are dense (0.25 px) but contiguous runs are rasterised as
    # lines; separate rings are separate lines.
    pred_raster = _raster(predicted_lines, shape)
    intersection = int((gt_raster & pred_raster).sum())
    union = int((gt_raster | pred_raster).sum())
    total = int(gt_raster.sum() + pred_raster.sum())
    # Instances.
    purities, switches, false_positive = [], 0, 0
    coverage_by_ring: dict[int, list[tuple[float, float]]] = {}
    gt_length = {int(r): float((gt_ids == r).sum()) * 0.25 for r in np.unique(gt_ids)}
    offset = 0
    for track in tracks:
        lines = [resample(line, 0.5) for line in track]
        count = sum(len(line) for line in lines)
        if count == 0:
            continue
        track_match = matched[offset : offset + count]
        if not len(gt_points):
            # A scene without rings: every predicted track is a false positive.
            offset += count
            false_positive += 1
            continue
        track_ids = np.where(
            track_match, gt_ids[np.maximum(nearest[offset : offset + count], 0)], -1
        )
        offset += count
        if track_match.mean() < 0.5:
            false_positive += 1
            continue
        valid = track_ids[track_ids >= 0]
        values, counts = np.unique(valid, return_counts=True)
        majority = int(values[np.argmax(counts)])
        purity = float(counts.max() / len(valid))
        purities.append(purity)
        sequence = _collapse_short_runs(valid.tolist())
        switches += sum(
            a != b for a, b in zip(sequence[:-1], sequence[1:], strict=True)
        )
        coverage_by_ring.setdefault(majority, []).append(
            (float(counts.max()) * 0.5, purity)
        )
    recovered = sum(
        1
        for ring_id, length in gt_length.items()
        if any(
            covered >= 0.5 * length and purity >= 0.9
            for covered, purity in coverage_by_ring.get(ring_id, [])
        )
    )
    completeness = [
        min(
            1.0,
            max(
                (c for c, purity in coverage_by_ring.get(ring_id, []) if purity >= 0.9),
                default=0.0,
            )
            / length,
        )
        for ring_id, length in gt_length.items()
        if length > 0
    ]
    recovered_ids = {
        ring_id
        for ring_id, length in gt_length.items()
        if any(
            covered >= 0.5 * length and purity >= 0.9
            for covered, purity in coverage_by_ring.get(ring_id, [])
        )
    }
    tracks_on_recovered = sum(
        len(coverage_by_ring.get(ring_id, [])) for ring_id in recovered_ids
    )
    missed_segments = 0
    if len(gt_points):
        for ring in scene.rings:
            closed = np.vstack([ring.points_xy, ring.points_xy[:1]])
            vis = np.append(ring.visible, ring.visible[0])
            for start, stop in _runs(vis[:-1] & vis[1:]):
                dense = resample(closed[start : stop + 1], 0.5)
                if len(dense) < 10:
                    continue
                d, _ = pred_index.query(dense)
                if np.mean(d <= tau) < 0.5:
                    missed_segments += 1
    return {
        "predicted_points": int(len(predicted)),
        "gt_points": int(len(gt_points)),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_error_px": float(errors.mean()) if len(errors) else None,
        "median_error_px": float(np.median(errors)) if len(errors) else None,
        "p95_error_px": float(np.percentile(errors, 95)) if len(errors) else None,
        "dice": 2 * intersection / total if total else None,
        "iou": intersection / union if union else None,
        "tracks": len(tracks),
        "false_positive_tracks": false_positive,
        "mean_instance_purity": float(np.mean(purities)) if purities else None,
        "identity_switches": int(switches),
        "gt_rings_visible": len(gt_length),
        "gt_rings_recovered": int(recovered),
        "missed_visible_segments": int(missed_segments),
        "ring_completeness": float(np.mean(completeness)) if completeness else None,
        "tracks_per_recovered_ring": (
            tracks_on_recovered / len(recovered_ids) if recovered_ids else None
        ),
    }


def crossing_count(tracks) -> int:
    """Image-space intersections between observed polylines of different tracks."""

    segments, owners = [], []
    for owner, track in enumerate(tracks):
        for line in track:
            if len(line) >= 2:
                segments.append(np.stack([line[:-1], line[1:]], axis=1))
                owners.append(np.full(len(line) - 1, owner))
    if not segments:
        return 0
    seg = np.concatenate(segments)
    own = np.concatenate(owners)
    cell = 8.0
    buckets: dict[tuple[int, int], list[int]] = {}
    lo = np.floor(np.minimum(seg[:, 0], seg[:, 1]) / cell).astype(int)
    hi = np.floor(np.maximum(seg[:, 0], seg[:, 1]) / cell).astype(int)
    for index in range(len(seg)):
        for gx in range(lo[index, 0], hi[index, 0] + 1):
            for gy in range(lo[index, 1], hi[index, 1] + 1):
                buckets.setdefault((gx, gy), []).append(index)
    found = set()
    for members in buckets.values():
        if len(members) < 2:
            continue
        m = np.array(members)
        a, b = seg[m, 0], seg[m, 1]
        for i in range(len(m)):
            others = own[m] != own[m[i]]
            if not others.any():
                continue
            p, q = a[i], b[i]
            r, s = a[others], b[others]

            def orient(x, y, z):
                return np.sign(
                    (y[..., 0] - x[..., 0]) * (z[..., 1] - x[..., 1])
                    - (y[..., 1] - x[..., 1]) * (z[..., 0] - x[..., 0])
                )

            cross = (orient(p, q, r) * orient(p, q, s) < 0) & (
                orient(r, s, p) * orient(r, s, q) < 0
            )
            for j in m[others][cross]:
                found.add((min(m[i], j), max(m[i], j)))
    return len(found)
