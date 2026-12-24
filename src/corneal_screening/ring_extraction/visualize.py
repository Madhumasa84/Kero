"""High-resolution review images for v2 ring extraction.

Presentation images are rendered from copies after analysis and are never
used as analytical inputs. Lines are thin and anti-aliased, drawn at
subpixel precision (OpenCV ``shift``) on an enlarged view of the original
pixels (nearest-neighbour enlargement, so no detail is invented). No
generative enhancement, inpainting or super-resolution is used.

Every review writes separate PNG layers so an interactive viewer can toggle
and blend them independently:

* ``original.png``          the enlarged original crop (no overlay)
* ``enhanced.png``          contrast-enhanced crop for human review only
* ``probability.png``       ridge probability heat map
* ``uncertainty.png``       uncertainty heat map
* ``raw_ridges.png``        all subpixel ridge chains (transparent PNG)
* ``tracks.png``            ring tracks, one colour per ordered ring, with
                            inferred bridges dashed white and rejected
                            fragments dim red (transparent PNG)
* ``polar.png``             polar unwrap about the pattern core with tracks
* ``spacing.png``           local spacing to the next outer ring
* ``overview.jpg``          full frame with the localised pattern box
* ``panel.jpg``             a combined summary panel
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

SHIFT = 4
_PALETTE = [
    (66, 133, 244),
    (52, 168, 83),
    (251, 188, 5),
    (234, 67, 53),
    (171, 71, 188),
    (0, 172, 193),
    (255, 112, 67),
    (158, 157, 36),
    (92, 107, 192),
    (240, 98, 146),
    (38, 166, 154),
    (141, 110, 99),
    (120, 144, 156),
    (255, 167, 38),
    (124, 179, 66),
    (41, 182, 246),
]


def ring_colour(index: int) -> tuple[int, int, int]:
    r, g, b = _PALETTE[(index - 1) % len(_PALETTE)]
    return (b, g, r)


def _crop_box(output, shape, margin: float = 0.25):
    e = output.extraction
    height, width = shape[:2]
    if e.pattern_bbox_xyxy is None:
        side = min(height, width) // 2
        cx, cy = width // 2, height // 2
        return (cx - side // 2, cy - side // 2, cx + side // 2, cy + side // 2)
    x0, y0, x1, y1 = e.pattern_bbox_xyxy
    pad = margin * max(x1 - x0, y1 - y0) + 10
    box = (
        int(max(0, np.floor(x0 - pad))),
        int(max(0, np.floor(y0 - pad))),
        int(min(width, np.ceil(x1 + pad))),
        int(min(height, np.ceil(y1 + pad))),
    )
    return box


def _map_crop(data: np.ndarray, output, box) -> np.ndarray:
    """``box`` of a probability map in frame coordinates.

    v2.1 maps cover only the analysed region (``roi_xyxy``); outside it the
    crop is zero (nothing was computed there).
    """

    x0, y0, x1, y1 = box
    rx, ry = (getattr(output, "roi_xyxy", None) or (0, 0, 0, 0))[:2]
    crop = np.zeros((y1 - y0, x1 - x0), np.float32)
    sx0, sy0 = max(x0 - rx, 0), max(y0 - ry, 0)
    sx1, sy1 = min(x1 - rx, data.shape[1]), min(y1 - ry, data.shape[0])
    if sx1 > sx0 and sy1 > sy0:
        crop[sy0 + ry - y0 : sy1 + ry - y0, sx0 + rx - x0 : sx1 + rx - x0] = data[
            sy0:sy1, sx0:sx1
        ]
    return crop


def _to_view(points: np.ndarray, box, scale: float) -> np.ndarray:
    # Pixel centre (x, y) maps to the centre of its enlarged block.
    view = (points - np.array(box[:2])) * scale + (scale - 1) / 2
    return np.round(view * (1 << SHIFT)).astype(np.int32).reshape(-1, 1, 2)


def _polyline(canvas, points, box, scale, colour, thickness=1):
    if len(points) >= 2:
        cv2.polylines(
            canvas,
            [_to_view(points, box, scale)],
            False,
            colour,
            thickness,
            cv2.LINE_AA,
            SHIFT,
        )


def _dashed(canvas, start, end, box, scale, colour, dash_px=4.0):
    start, end = np.asarray(start, float), np.asarray(end, float)
    length = np.linalg.norm(end - start) * scale
    count = max(1, int(length / dash_px))
    for k in range(0, count, 2):
        a = start + (end - start) * (k / count)
        b = start + (end - start) * (min(k + 1, count) / count)
        _polyline(canvas, np.array([a, b]), box, scale, colour)


def _heat(values: np.ndarray, colormap=cv2.COLORMAP_INFERNO) -> np.ndarray:
    return cv2.applyColorMap(np.clip(values * 255, 0, 255).astype(np.uint8), colormap)


def _layer(height, width) -> np.ndarray:
    return np.zeros((height, width, 4), np.uint8)


def _bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return np.ascontiguousarray(image[:, :, :3])


def _composite(background: np.ndarray, layer: np.ndarray) -> np.ndarray:
    alpha = layer[:, :, 3:4].astype(np.float32) / 255.0
    return (background * (1 - alpha) + layer[:, :, :3] * alpha).astype(np.uint8)


def _dimmed(image: np.ndarray) -> np.ndarray:
    grey = cv2.cvtColor(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    return (grey * 0.55).astype(np.uint8)


def _enlarged_crop(image: np.ndarray, output, target_px: int):
    base = _bgr(image)
    box = _crop_box(output, base.shape)
    x0, y0, x1, y1 = box
    crop = base[y0:y1, x0:x1]
    scale = max(1, int(np.floor(target_px / max(1, max(crop.shape[:2])))))
    size = (crop.shape[1] * scale, crop.shape[0] * scale)
    return base, box, crop, scale, size


def _tracks_layer(e, box, scale, height, width) -> np.ndarray:
    """RGBA layer: coloured observed segments, dashed white inferred links,
    dim red rejected fragments, red dashed rejected links, yellow circles at
    ambiguous ends and a white cross at the ordering core."""

    tracks = _layer(height, width)
    for fragment in e.rejected_chains:
        _polyline(tracks, fragment, box, scale, (60, 60, 200, 160))
    for ring in e.rings:
        colour = (*ring_colour(ring.ordered_index), 255)
        for segment in ring.segments:
            _polyline(tracks, segment, box, scale, colour, 1 if scale < 4 else 2)
        for link in ring.links:
            _dashed(
                tracks, link.start_xy, link.end_xy, box, scale, (255, 255, 255, 230)
            )
    for link in e.rejected_links:
        _dashed(tracks, link.start_xy, link.end_xy, box, scale, (0, 0, 255, 200))
    for point in e.ambiguous_ends_xy:
        centre = _to_view(np.array([point]), box, scale)[0, 0]
        cv2.circle(
            tracks,
            tuple(int(v) for v in centre),
            4 << SHIFT,
            (0, 255, 255, 255),
            1,
            cv2.LINE_AA,
            SHIFT,
        )
    if e.core_xy is not None:
        c = tuple(int(v) for v in _to_view(np.array([e.core_xy]), box, scale)[0, 0])
        arm = 6 << SHIFT
        for a, b in (
            ((c[0] - arm, c[1]), (c[0] + arm, c[1])),
            ((c[0], c[1] - arm), (c[0], c[1] + arm)),
        ):
            cv2.line(tracks, a, b, (255, 255, 255, 200), 1, cv2.LINE_AA, SHIFT)
    return tracks


def review_overlays(image: np.ndarray, output, target_px: int = 1000) -> dict:
    """In-memory review images (BGR uint8) for API responses.

    Returns the enlarged original crop, the ring tracks drawn over a dimmed
    copy of it, and the ridge probability map, all over the same crop.
    Presentation only: never used as analysis input.
    """

    _, box, crop, scale, size = _enlarged_crop(image, output, target_px)
    x0, y0, x1, y1 = box
    original = cv2.resize(crop, size, interpolation=cv2.INTER_NEAREST)
    layer = _tracks_layer(output.extraction, box, scale, size[1], size[0])
    probability = cv2.resize(
        _heat(_map_crop(output.ridge_probability, output, box)),
        size,
        interpolation=cv2.INTER_NEAREST,
    )
    return {
        "ring_crop_original": original,
        "ring_tracks_overlay": _composite(_dimmed(original), layer),
        "ring_probability_map": probability,
        "crop_box_xyxy": box,
        "scale": scale,
    }


def render_review(
    image: np.ndarray, output, directory: Path, label: str, target_px: int = 1400
) -> dict:
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    base, box, crop, scale, size = _enlarged_crop(image, output, target_px)
    x0, y0, x1, y1 = box
    enlarge = lambda a: cv2.resize(a, size, interpolation=cv2.INTER_NEAREST)  # noqa: E731
    original = enlarge(crop)
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8)).apply(
        lab[:, :, 0]
    )
    enhanced = enlarge(cv2.cvtColor(lab, cv2.COLOR_LAB2BGR))
    probability = enlarge(_heat(_map_crop(output.ridge_probability, output, box)))
    uncertainty = enlarge(
        _heat(_map_crop(output.uncertainty, output, box), cv2.COLORMAP_VIRIDIS)
    )
    height, width = original.shape[:2]
    e = output.extraction

    raw = _layer(height, width)
    for chain in output.chains:
        _polyline(raw, chain.points_xy, box, scale, (255, 255, 255, 255))

    tracks = _tracks_layer(e, box, scale, height, width)

    polar = _polar_view(base, output)
    spacing = _spacing_view(original, output, box, scale)

    overview = base.copy()
    cv2.rectangle(
        overview, (x0, y0), (x1, y1), (0, 255, 255), max(2, base.shape[1] // 600)
    )
    overview_small = cv2.resize(
        overview,
        (960, round(960 * base.shape[0] / base.shape[1])),
        interpolation=cv2.INTER_AREA,
    )

    dimmed = _dimmed(original)
    files = {
        "original.png": original,
        "enhanced.png": enhanced,
        "probability.png": probability,
        "uncertainty.png": uncertainty,
        "raw_ridges.png": raw,
        "tracks.png": tracks,
        "tracks_on_original.png": _composite(dimmed, tracks),
        "polar.png": polar,
        "spacing.png": spacing,
    }
    for name, data in files.items():
        cv2.imwrite(str(directory / name), data, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    cv2.imwrite(
        str(directory / "overview.jpg"), overview_small, [cv2.IMWRITE_JPEG_QUALITY, 85]
    )
    panel = _panel(
        [
            (overview_small, "original frame + localised region"),
            (original, "enlarged original"),
            (enhanced, "contrast-enhanced (review only)"),
            (probability, f"ridge probability ({output.detector})"),
            (uncertainty, "uncertainty"),
            (_composite(dimmed, raw), "raw subpixel ridges"),
            (
                _composite(dimmed, tracks),
                f"{len(e.rings)} ring tracks; dashed=inferred",
            ),
            (polar, "polar about pattern core"),
            (spacing, "local spacing to next ring"),
        ],
        label,
    )
    cv2.imwrite(str(directory / "panel.jpg"), panel, [cv2.IMWRITE_JPEG_QUALITY, 88])
    meta = {
        "label": label,
        "crop_box_xyxy": box,
        "scale": scale,
        "coordinate_note": "view = (image - crop_origin) * scale + (scale - 1) / 2",
        "presentation_only": True,
    }
    (directory / "view.json").write_text(json.dumps(meta))
    return meta


def _polar_view(base, output, height: int = 720):
    e = output.extraction
    if e.core_xy is None or not e.rings:
        blank = np.full((height, 400, 3), 30, np.uint8)
        cv2.putText(
            blank,
            "no pattern core",
            (20, 60),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )
        return blank
    maximum = max(r.mean_distance_from_core_px for r in e.rings) * 1.35 + 5
    radial = int(min(600, max(100, maximum * 2)))
    gray = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)
    angles = np.linspace(0, 2 * np.pi, height, endpoint=False)
    radii = np.linspace(0, maximum, radial)
    mx = (e.core_xy[0] + np.cos(angles)[:, None] * radii[None, :]).astype(np.float32)
    my = (e.core_xy[1] + np.sin(angles)[:, None] * radii[None, :]).astype(np.float32)
    polar = cv2.remap(
        gray, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    polar = cv2.cvtColor(polar, cv2.COLOR_GRAY2BGR)
    polar = (polar * 0.6).astype(np.uint8)
    for ring in e.rings:
        for segment in ring.segments:
            offset = segment - np.array(e.core_xy)
            a = (
                (np.arctan2(offset[:, 1], offset[:, 0]) % (2 * np.pi))
                / (2 * np.pi)
                * height
            )
            r = np.hypot(*offset.T) / maximum * (radial - 1)
            pts = np.stack([r, a], axis=1)
            # Break at the 0/360 wrap.
            breaks = np.flatnonzero(np.abs(np.diff(a)) > height / 2) + 1
            for piece in np.split(pts, breaks):
                if len(piece) >= 2:
                    cv2.polylines(
                        polar,
                        [np.round(piece * 16).astype(np.int32).reshape(-1, 1, 2)],
                        False,
                        ring_colour(ring.ordered_index),
                        1,
                        cv2.LINE_AA,
                        4,
                    )
    return polar


def _spacing_view(original, output, box, scale):
    e = output.extraction
    view = (
        cv2.cvtColor(cv2.cvtColor(original, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        * 0.45
    ).astype(np.uint8)
    values = [s for r in e.rings for s in r.local_spacing_px]
    if not values:
        return view
    low, high = np.percentile(values, [5, 95])
    span = max(high - low, 1e-6)
    for ring in e.rings:
        if not ring.local_spacing_px:
            continue
        colour_value = np.clip((np.median(ring.local_spacing_px) - low) / span, 0, 1)
        colour = cv2.applyColorMap(
            np.array([[int(colour_value * 255)]], np.uint8), cv2.COLORMAP_TURBO
        )[0, 0]
        for segment in ring.segments:
            _polyline(view, segment, box, scale, tuple(int(c) for c in colour))
    cv2.putText(
        view,
        f"median spacing {low:.1f}-{high:.1f} px (5-95%)",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return view


def _panel(tiles, label, tile=520):
    rendered = []
    for image, title in tiles:
        h, w = image.shape[:2]
        s = tile / max(h, w)
        small = cv2.resize(
            image,
            (max(1, round(w * s)), max(1, round(h * s))),
            interpolation=cv2.INTER_AREA,
        )
        canvas = np.full((tile + 30, tile, 3), 24, np.uint8)
        canvas[30 : 30 + small.shape[0], : small.shape[1]] = small
        cv2.putText(
            canvas,
            title,
            (6, 21),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (235, 235, 235),
            1,
            cv2.LINE_AA,
        )
        rendered.append(canvas)
    while len(rendered) % 3:
        rendered.append(np.full_like(rendered[0], 24))
    rows = [np.hstack(rendered[i : i + 3]) for i in range(0, len(rendered), 3)]
    header = np.full((36, rows[0].shape[1], 3), 12, np.uint8)
    cv2.putText(
        header,
        f"{label}  experimental-v2.0.0  (engineering review only; not diagnostic)",
        (8, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        1,
        cv2.LINE_AA,
    )
    return np.vstack([header, *rows])
