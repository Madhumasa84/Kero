"""Ridge maps, subpixel centreline points and ordered ridge chains.

Everything here works in original image pixels; nothing is resampled to a
lower resolution. A ridge probability map (from the neural model or from the
classical Hessian detector) is thinned by non-maximum suppression across the
local ridge normal, each kept pixel is moved to the subpixel maximum of a
parabola fitted across the ridge, and connected pixels are traced into
ordered chains that split at junctions and sharp kinks.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

# Photometric normalisation window, in pixels: about one Placido ring period
# at the native resolution of the evaluated webcam frames. Ring periods from
# 4 to 16 px are covered because the result is clipped, not rescaled.
NORMALISATION_SIGMA_PX = 6.0
CONTRAST_FLOOR_GREY = 12.0
_NEIGHBOURS = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


@dataclass
class RidgeChain:
    """One ordered run of subpixel ridge points (no junctions inside)."""

    points_xy: np.ndarray  # (N, 2) float64
    probability: np.ndarray  # (N,) float32
    uncertainty: np.ndarray  # (N,) float32

    @property
    def length_px(self) -> float:
        if len(self.points_xy) < 2:
            return 0.0
        return float(np.sum(np.hypot(*np.diff(self.points_xy, axis=0).T)))


def to_gray_float(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] in (3, 4):
        gray = cv2.cvtColor(np.ascontiguousarray(image[:, :, :3]), cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("image must have one, three or four channels")
    if gray.dtype == np.uint16:
        return gray.astype(np.float32) / 257.0
    integer = np.issubdtype(gray.dtype, np.integer)
    gray = np.nan_to_num(gray.astype(np.float32), nan=0.0, posinf=255.0, neginf=0.0)
    if not integer and gray.size and gray.max() <= 1.0:
        gray = gray * 255.0  # floating images in [0, 1]
    return gray


def normalised_input(image: np.ndarray) -> np.ndarray:
    """Two-channel network input: scaled intensity and local contrast.

    Local contrast normalisation removes slow illumination and absolute
    brightness so the same ring contrast looks alike in bright and dim frames.
    Returns float32 (2, H, W).
    """

    gray = to_gray_float(image)
    mean = cv2.GaussianBlur(gray, (0, 0), NORMALISATION_SIGMA_PX)
    centred = gray - mean
    # The floor (in grey levels) stops flat, noisy regions such as skin from
    # being amplified to full ring contrast.
    deviation = np.sqrt(
        cv2.GaussianBlur(centred * centred, (0, 0), NORMALISATION_SIGMA_PX)
        + CONTRAST_FLOOR_GREY**2
    )
    contrast = np.clip(centred / deviation, -4.0, 4.0) / 4.0
    return np.stack([gray / 255.0, contrast]).astype(np.float32)


def _hessian(image: np.ndarray, sigma: float):
    smoothed = cv2.GaussianBlur(image, (0, 0), sigma) if sigma > 0 else image
    xx = cv2.Sobel(smoothed, cv2.CV_32F, 2, 0, ksize=3)
    yy = cv2.Sobel(smoothed, cv2.CV_32F, 0, 2, ksize=3)
    xy = cv2.Sobel(smoothed, cv2.CV_32F, 1, 1, ksize=3)
    return xx, yy, xy


def _eigen(xx, yy, xy):
    """Most negative eigenvalue, the other eigenvalue and its unit eigenvector."""

    trace_half = 0.5 * (xx + yy)
    root = np.sqrt(0.25 * (xx - yy) ** 2 + xy * xy)
    low = trace_half - root
    high = trace_half + root
    # Eigenvector for ``low``: (xy, low - xx) or (low - yy, xy).
    vx = np.where(np.abs(xy) > 1e-9, xy, np.where(xx <= yy, 1.0, 0.0))
    vy = np.where(np.abs(xy) > 1e-9, low - xx, np.where(xx <= yy, 0.0, 1.0))
    norm = np.sqrt(vx * vx + vy * vy) + 1e-12
    return low, high, (vx / norm).astype(np.float32), (vy / norm).astype(np.float32)


def classical_ridge_probability(
    image: np.ndarray, scales: tuple[float, ...] = (1.0, 1.5, 2.2, 3.0)
) -> np.ndarray:
    """Multiscale Hessian bright-ridge strength mapped to 0-1.

    Uses the local-contrast channel so the response is relative to the
    frame's own contrast. Blob-like points (both curvatures negative) are
    suppressed; only elongated bright ridges respond.
    """

    contrast = normalised_input(image)[1]
    best = np.zeros_like(contrast)
    for sigma in scales:
        low, high, _, _ = _eigen(*_hessian(contrast, sigma))
        response = (sigma * sigma) * np.maximum(0.0, -low - np.abs(high))
        best = np.maximum(best, response)
    # Fixed saturating map (not per-image normalisation): a frame without
    # ridges keeps low values.
    return (best / (best + 0.35)).astype(np.float32)


def ridge_normals(probability: np.ndarray, sigma: float = 1.0):
    """Unit normal (across the ridge) of a probability map."""

    _, _, nx, ny = _eigen(*_hessian(probability.astype(np.float32), sigma))
    return nx, ny


def subpixel_ridge_points(
    probability: np.ndarray,
    low_threshold: float,
    high_threshold: float,
    normal_sigma: float = 1.0,
):
    """Non-maximum suppression across the ridge with hysteresis.

    Returns the thin ridge mask and per-pixel subpixel (x, y) positions as two
    float32 maps (NaN where not a ridge pixel).
    """

    probability = probability.astype(np.float32)
    smooth = cv2.GaussianBlur(probability, (0, 0), 0.7)
    nx, ny = ridge_normals(smooth, normal_sigma)
    height, width = smooth.shape
    grid_y, grid_x = np.mgrid[0:height, 0:width].astype(np.float32)

    def at(offset: float) -> np.ndarray:
        return cv2.remap(
            smooth,
            grid_x + offset * nx,
            grid_y + offset * ny,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    before, after = at(-1.0), at(1.0)
    peak = (smooth >= before) & (smooth > after) & (probability >= low_threshold)
    curvature = before - 2.0 * smooth + after
    offset = np.where(
        curvature < 0, 0.5 * (before - after) / np.minimum(curvature, -1e-6), 0.0
    )
    offset = np.clip(offset, -0.5, 0.5).astype(np.float32)
    mask = peak.astype(np.uint8)
    # Hysteresis: keep weak ridge pixels connected to a strong one.
    count, labels = cv2.connectedComponents(mask, connectivity=8)
    if count > 1:
        strong = np.zeros(count, bool)
        strong[np.unique(labels[(mask > 0) & (probability >= high_threshold)])] = True
        strong[0] = False
        mask = strong[labels].astype(np.uint8)
    mask = thin(mask)
    sub_x = np.where(mask > 0, grid_x + offset * nx, np.nan).astype(np.float32)
    sub_y = np.where(mask > 0, grid_y + offset * ny, np.nan).astype(np.float32)
    return mask, sub_x, sub_y


def thin(mask: np.ndarray) -> np.ndarray:
    """Zhang-Suen thinning of a binary uint8 mask (vectorised)."""

    image = (mask > 0).astype(np.uint8)
    if not image.any():
        return image
    padded = np.pad(image, 1)
    while True:
        changed = False
        for step in (0, 1):
            p = padded
            p2, p3, p4 = p[:-2, 1:-1], p[:-2, 2:], p[1:-1, 2:]
            p5, p6, p7 = p[2:, 2:], p[2:, 1:-1], p[2:, :-2]
            p8, p9 = p[1:-1, :-2], p[:-2, :-2]
            centre = p[1:-1, 1:-1]
            neighbours = p2.astype(np.int16) + p3 + p4 + p5 + p6 + p7 + p8 + p9
            sequence = [p2, p3, p4, p5, p6, p7, p8, p9, p2]
            transitions = sum(
                ((a == 0) & (b == 1)).astype(np.int16)
                for a, b in zip(sequence[:-1], sequence[1:], strict=True)
            )
            if step == 0:
                first, second = p2 * p4 * p6, p4 * p6 * p8
            else:
                first, second = p2 * p4 * p8, p2 * p6 * p8
            remove = (
                (centre == 1)
                & (neighbours >= 2)
                & (neighbours <= 6)
                & (transitions == 1)
                & (first == 0)
                & (second == 0)
            )
            if remove.any():
                padded[1:-1, 1:-1][remove] = 0
                changed = True
        if not changed:
            return padded[1:-1, 1:-1].copy()


def _crossing_number(mask: np.ndarray) -> np.ndarray:
    """Number of separate branches leaving each pixel of a thin mask.

    Counts 0->1 transitions around the 8-neighbourhood, so staircase corners
    of an ordinary 8-connected line (three neighbours, two branches) are not
    mistaken for junctions.
    """

    p = np.pad((mask > 0).astype(np.int16), 1)
    ring = [
        p[:-2, 1:-1],
        p[:-2, 2:],
        p[1:-1, 2:],
        p[2:, 2:],
        p[2:, 1:-1],
        p[2:, :-2],
        p[1:-1, :-2],
        p[:-2, :-2],
    ]
    transitions = np.zeros(mask.shape, np.int16)
    for current, following in zip(ring, ring[1:] + ring[:1], strict=True):
        transitions += (current == 0) & (following == 1)
    return transitions


def trace_chains(
    mask: np.ndarray,
    sub_x: np.ndarray,
    sub_y: np.ndarray,
    probability: np.ndarray,
    uncertainty: np.ndarray | None = None,
    *,
    min_points: int = 5,
    max_turn_deg: float = 55.0,
) -> list[RidgeChain]:
    """Trace a thin mask into ordered chains, splitting at junctions and kinks."""

    work = (mask > 0).astype(np.uint8)
    junction = (_crossing_number(work) >= 3) & (work > 0)
    # Junction pixels are removed so every remaining component is a simple
    # path or loop; the gaps they leave are bridged later by the linker only
    # when geometry supports it.
    work[junction] = 0
    count, labels = cv2.connectedComponents(work, connectivity=8)
    if uncertainty is None:
        uncertainty = np.zeros_like(probability)
    chains: list[RidgeChain] = []
    ys, xs = np.nonzero(work)
    order = np.argsort(labels[ys, xs], kind="stable")
    ys, xs = ys[order], xs[order]
    label_values = labels[ys, xs]
    boundaries = np.flatnonzero(np.diff(label_values)) + 1
    for component_y, component_x in zip(
        np.split(ys, boundaries), np.split(xs, boundaries), strict=True
    ):
        if len(component_y) < min_points:
            continue
        members = set(zip(component_y.tolist(), component_x.tolist(), strict=True))

        def neighbours(cell, members=members):
            y, x = cell
            return [
                (y + dy, x + dx)
                for dy, dx in _NEIGHBOURS
                if (y + dy, x + dx) in members
            ]

        start = next(
            (cell for cell in members if len(neighbours(cell)) == 1),
            min(members),
        )
        path = [start]
        visited = {start}
        current = start
        while True:
            options = [cell for cell in neighbours(current) if cell not in visited]
            if not options:
                break
            # Prefer 4-connected steps so diagonal staircases are not skipped.
            options.sort(
                key=lambda cell: abs(cell[0] - current[0]) + abs(cell[1] - current[1])
            )
            current = options[0]
            visited.add(current)
            path.append(current)
        cells = np.array(path)
        points = np.stack(
            [sub_x[cells[:, 0], cells[:, 1]], sub_y[cells[:, 0], cells[:, 1]]], axis=1
        ).astype(np.float64)
        prob = probability[cells[:, 0], cells[:, 1]].astype(np.float32)
        unc = uncertainty[cells[:, 0], cells[:, 1]].astype(np.float32)
        for piece in _split_at_kinks(points, max_turn_deg):
            if len(piece) >= min_points:
                chains.append(RidgeChain(points[piece], prob[piece], unc[piece]))
    return chains


def _split_at_kinks(points: np.ndarray, max_turn_deg: float, span: int = 4):
    """Index arrays of pieces between sharp direction changes."""

    count = len(points)
    if count < 2 * span + 1:
        return [np.arange(count)]
    forward = points[2 * span :] - points[span:-span]
    backward = points[span:-span] - points[: -2 * span]
    cos = np.sum(forward * backward, axis=1) / (
        np.linalg.norm(forward, axis=1) * np.linalg.norm(backward, axis=1) + 1e-9
    )
    turn = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    sharp = np.flatnonzero(turn > max_turn_deg) + span
    if not len(sharp):
        return [np.arange(count)]
    # One cut per run of sharp samples, at the sharpest point.
    cuts = []
    for run in np.split(sharp, np.flatnonzero(np.diff(sharp) > 1) + 1):
        cuts.append(int(run[np.argmax(turn[run - span])]))
    pieces, start = [], 0
    for cut in cuts:
        pieces.append(np.arange(start, cut))
        start = cut + 1
    pieces.append(np.arange(start, count))
    return [piece for piece in pieces if len(piece)]


def two_sided_contrast_fraction(
    gray: np.ndarray,
    points_xy: np.ndarray,
    max_offset_px: float = 12.0,
    min_drop_grey: float = 3.0,
    min_symmetry: float = 0.25,
) -> float:
    """Fraction of a chain's points that are brighter than *both* sides.

    A Placido reflection is a bright line with darker intensity on both sides
    along its normal. A step edge (iris border, eyelid margin, sclera) is
    darker on one side only. For each point the darkest intensity within
    ``max_offset_px`` on each side is found in the original grey image; the
    point passes when both drops exceed ``min_drop_grey`` and the weaker drop
    is at least ``min_symmetry`` of the stronger one.
    """

    points = np.asarray(points_xy, np.float32)
    if len(points) < 3:
        return 0.0
    span = min(3, len(points) - 1)
    ahead = np.vstack([points[span:], np.repeat(points[-1:], span, axis=0)])
    behind = np.vstack([np.repeat(points[:1], span, axis=0), points[:-span]])
    tangent = ahead - behind
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1, keepdims=True), 1e-6)
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    offsets = np.arange(1.5, max_offset_px + 1e-6, 0.75, dtype=np.float32)
    image = gray.astype(np.float32)

    def sample(sign: float) -> np.ndarray:
        positions = (
            points[:, None, :] + sign * offsets[None, :, None] * normal[:, None, :]
        )
        values = cv2.remap(
            image,
            positions[..., 0].astype(np.float32),
            positions[..., 1].astype(np.float32),
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        return values.min(axis=1)

    centre = cv2.remap(
        image,
        points[:, 0:1].copy(),
        points[:, 1:2].copy(),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )[:, 0]
    left, right = centre - sample(1.0), centre - sample(-1.0)
    weak, strong = np.minimum(left, right), np.maximum(left, right)
    passed = (weak >= min_drop_grey) & (weak >= min_symmetry * strong)
    return float(passed.mean())
