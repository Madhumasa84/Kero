"""v2.1 hybrid ring extraction: AI ridge evidence + ordered polar association.

The v2.0 neural detector finds ridge evidence almost everywhere a ring is
visible, but its centre-free linker leaves rings as fragments. The v1.5.0
polar tracker produces long, ordered, non-crossing tracks, but its centre
estimate and intensity evidence fail on eccentric, distorted and partly
occluded reflections. v2.1 combines the two:

1. The v2.0 pipeline runs unchanged: native-resolution ridge probability,
   subpixel chains, two-sided contrast and pattern-region filters, and the
   centre-free pattern selection. Its pattern core (weighted median of the
   arcs' curvature centres) is the association reference.
2. Ridge evidence is restricted to the selected pattern's chains (plus the
   junction pixels joining them), so lashes, hair, lid margins and iris
   edges outside the pattern cannot become observations.
3. That evidence is sampled on rays about the core and every ray's subpixel
   ridge maxima are associated across angles by the unchanged v1.5.0
   order-preserving tracker (monotone dynamic programming, neighbour-motion
   prediction across gaps, seam closure check, no crossings).
4. Consistency checks: a junction-free ridge chain is one physical ridge, so
   a chain whose observations were split between two tracks (a ring folding
   back relative to the core) has those observations removed from both;
   consecutive observations of a track must stay on a continuous ridge.
5. Every kept observation is refined across the track's own normal on the
   ridge probability (subpixel parabola), never moved along the track.
6. Pattern chains that no polar track explains (non-star-shaped parts of a
   strongly irregular pattern) are kept as centre-free local arcs from the
   v2.0 linker, provided they cross no track.

Observed points are measurements; gaps stay gaps. Straight bridges between
consecutive observed runs of one track are reported as *inferred links* and
are never measurements. No circle, ellipse or ring count is imposed: the
core is used only to order observations along rays, and every radius is the
image's own ridge position. Ring identity is association order only, not
physical Placido ring identity.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace

import cv2
import numpy as np

from .extractor import ExtractionOutput, ExtractionSettings, extract_rings
from .polar_association import (
    AssociationParameters,
    associate,
    drift_outliers,
    gap_cuts,
    group_ring_fragments,
    isolated_tracks,
    remove_and_cut,
)
from .ridge import to_gray_float
from .segmentation import RingSegmentationModel
from .tracking import Link, RingExtraction, RingTrack, _order_and_measure

ALGORITHM_VERSION = "experimental-v2.1.1"
# ``RingExtraction.failure_reason`` when arcs were traced but too few of them
# are rings: the arcs are returned, the pattern is not confirmed.
INSUFFICIENT_RING_TRACKS = "INSUFFICIENT_RING_TRACKS"


@dataclass(frozen=True)
class HybridSettings:
    """Engineering settings; lengths relative to the measured ring period."""

    extraction: ExtractionSettings = field(default_factory=ExtractionSettings)
    angle_samples: int = 360
    radial_step_px: float = 0.5
    # Rays extend this many periods beyond the outermost pattern ridge.
    radial_margin_periods: float = 1.5
    # Evidence is the ridge probability within this distance of a pattern chain.
    evidence_radius_px: float = 1.5
    # Thin-ridge pixels inside the network's pattern region (pattern channel
    # at least this, connected to the selected pattern) are evidence too, not
    # only the chains v2.0 kept. None restricts evidence to those chains.
    pattern_region_probability: float | None = 0.5
    # Minimum ridge probability of a ray maximum.
    min_peak_probability: float = 0.35
    # Ridges closer than this along a ray cannot be resolved separately.
    min_ridge_separation_px: float = 2.0
    # Association (polar_association.py): largest bridged gap (rays) and the
    # per-ray step limit as a fraction of the local ring spacing.
    max_gap_samples: int = 45
    max_step_spacing_fraction: float = 0.4
    # Tracks with fewer observed rays are not reported.
    min_track_observations: int = 20
    # A track whose observations average less ridge probability than this is
    # not reported as a ring; its points are kept among the rejected chains.
    # (Synthetic validation: tracks on lashes, distractors and noise inside
    # the pattern region are weak; ring tracks are not.)
    min_track_mean_probability: float = 0.75
    # Evidence fusion: intensity ridge maxima of the photograph itself (the
    # v1.5.0 kind of evidence) inside the AI pattern region are added where
    # the network gives no maximum. Each observation keeps its source.
    classical_evidence: bool = True
    # Two-sided prominence of a classical maximum relative to the intensity
    # range within +/- 0.6 period along the ray.
    classical_min_relative_prominence: float = 0.3
    classical_min_prominence: float = 0.02
    # ... and at least this fraction of the median prominence at the network's
    # ridge maxima in the same photograph.
    classical_min_contrast_fraction: float = 0.4
    # ... and the network must agree: ridge probability at the maximum (not
    # restricted to the pattern's chains) of at least this.
    classical_min_network_probability: float = 0.3
    # Neighbouring rings run locally parallel: observations drifting radially
    # relative to both (agreeing) radial neighbours by more than this many
    # periods are removed as ambiguous and the track is cut there.
    neighbour_consistency: bool = True
    max_neighbour_drift_periods: float = 0.5
    use_orientation: bool = True
    max_orientation_change_deg: float = 25.0
    refine_normal: bool = True
    # Ring-level consolidation: tracks that keep the same place between the
    # neighbouring rings are arcs of one ring and are reported as one track
    # (polar_association.group_ring_fragments). Gaps wider than
    # ``max_gap_samples`` stay open; nothing is observed in them.
    group_ring_fragments: bool = True
    # A track observed on at least this fraction of the rays counts as a ring
    # (the v1.5.0 tracker's reporting floor).
    min_ring_coverage: float = 0.45
    # Shorter tracks measured to lie more than this many periods outside the
    # ring pattern (lid margins, skin texture) are not reported; None keeps
    # them (polar_association.isolated_tracks).
    max_isolation_periods: float | None = 4.0
    # A result with fewer rings than this is not a confirmed ring pattern:
    # its arcs are still returned for review, but ``pattern_found`` is False.
    # (Tracks on brow hair and lashes are short arcs; a reflected ring
    # pattern sharp enough to measure has several rings traced round.)
    min_confirmed_rings: int = 3
    # Centre-free v2.0 arcs that no polar track explains (non-star-shaped
    # parts of a strongly irregular pattern) may be added; off by default
    # (synthetic validation: more false positives than recovered rings).
    keep_local_arcs: bool = False
    # Region of interest: frames whose longer side exceeds this are first
    # searched for the reflected pattern at this size (pattern channel, no
    # flip averaging); full-resolution inference then runs on that region
    # only. 0 disables the search (full-frame inference, as v2.0).
    roi_search_side_px: int = 1024
    roi_min_pattern_probability: float = 0.5
    # Pattern components with less ridge mass than this fraction of the
    # strongest one are ignored when bounding the region. Ridge mass does not
    # tell a ring pattern from a larger area of eyebrow or lashes, so the
    # region must bound every component that is more than a speck; choosing
    # between them is left to the full-resolution pattern selection.
    roi_min_component_fraction: float = 0.02
    # Margin added on every side, as a fraction of the region's larger side.
    roi_margin_fraction: float = 0.2
    # A region covering more of the frame than this gives no saving; the
    # whole frame is used instead.
    roi_max_area_fraction: float = 0.6


@dataclass
class HybridOutput:
    """v2.1 result; ``base`` is the complete v2.0 output it was built from."""

    base: ExtractionOutput
    extraction: RingExtraction
    strategy: str  # "polar_association" or "v2_fallback"
    timings_s: dict[str, float]
    settings: HybridSettings
    diagnostics: dict = field(default_factory=dict)
    # Frame region (x0, y0, x1, y1) the probability maps cover; the maps are
    # that region's, while ``extraction`` is in full-frame coordinates.
    roi_xyxy: tuple[int, int, int, int] | None = None

    # Attributes shared with ``ExtractionOutput`` so reporting code can take
    # either.
    @property
    def detector(self) -> str:
        return "hybrid"

    @property
    def ridge_probability(self) -> np.ndarray:
        return self.base.ridge_probability

    @property
    def pattern_probability(self) -> np.ndarray | None:
        return self.base.pattern_probability

    @property
    def uncertainty(self) -> np.ndarray:
        return self.base.uncertainty

    @property
    def ridge_mask(self) -> np.ndarray:
        return self.base.ridge_mask

    @property
    def chains(self):
        """The v2.0 ridge chains, in full-frame coordinates."""

        dx, dy = (self.roi_xyxy or (0, 0))[:2]
        if not dx and not dy:
            return self.base.chains
        offset = np.array([dx, dy], dtype=float)
        return [replace(c, points_xy=c.points_xy + offset) for c in self.base.chains]

    @property
    def model_sha256(self) -> str | None:
        return self.base.model_sha256


# ---------------------------------------------------------------------------
# evidence


def _pattern_chain_labels(base: ExtractionOutput, shape) -> np.ndarray:
    """Label image (1-based) of the junction-free chains of the v2.0 tracks."""

    segments = np.zeros(shape, np.int32)
    index = 0
    for ring in base.extraction.rings:
        for segment in ring.segments:
            index += 1
            pts = np.round(segment).astype(int)
            ok = (
                (pts[:, 0] >= 0)
                & (pts[:, 0] < shape[1])
                & (pts[:, 1] >= 0)
                & (pts[:, 1] < shape[0])
            )
            segments[pts[ok, 1], pts[ok, 0]] = index
    return segments


def _pattern_region(base: ExtractionOutput, chains: np.ndarray, minimum: float):
    """The network's pattern region around the selected pattern's chains.

    Connected components of the pattern channel (>= ``minimum``) that contain
    a selected chain. None when the model has no pattern channel.
    """

    if base.pattern_probability is None:
        return None
    mask = (base.pattern_probability >= minimum).astype(np.uint8)
    count, components = cv2.connectedComponents(mask, connectivity=8)
    if count <= 1:
        return None
    keep = np.unique(components[chains > 0])
    return np.isin(components, keep[keep > 0]).astype(np.uint8)


def _evidence(
    base: ExtractionOutput,
    labels: np.ndarray,
    radius_px: float,
    pattern_region_probability: float | None,
):
    """Ridge probability restricted to the pattern's ridges.

    The ridges are the selected pattern's chains, the junction pixels removed
    while tracing them (restored where the thin ridge mask connects them to a
    chain, so a ray crossing a junction still sees the ridge) and, with
    ``pattern_region_probability``, every thin-ridge pixel inside the
    network's pattern region around those chains. The last term matters on
    photographs: v2.0 drops a chain that fails its two-sided contrast test or
    that its grouping leaves out, and real reflections (wide, flat-topped
    bands; compression blocks) fail both far more often than simulated ones.
    The polar association applies its own order, direction and neighbour
    consistency checks to whatever is sampled here.
    """

    chains = (labels > 0).astype(np.uint8)
    ridge = (base.ridge_mask > 0).astype(np.uint8)
    near = cv2.dilate(chains, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))
    support = chains | (near & ridge)
    if pattern_region_probability is not None:
        region = _pattern_region(base, chains, pattern_region_probability)
        if region is not None:
            support |= ridge & region
    size = 2 * int(np.ceil(radius_px)) + 1
    support = cv2.dilate(
        support, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    )
    return base.ridge_probability * support.astype(np.float32)


def _orientation_field(probability: np.ndarray, sigma: float = 1.0):
    """Second derivatives of a smoothed ridge map (for ridge directions)."""

    smooth = cv2.GaussianBlur(probability, (0, 0), sigma)
    xx = cv2.Sobel(smooth, cv2.CV_32F, 2, 0, ksize=3)
    yy = cv2.Sobel(smooth, cv2.CV_32F, 0, 2, ksize=3)
    xy = cv2.Sobel(smooth, cv2.CV_32F, 1, 1, ksize=3)
    return xx, yy, xy


def _polar_orientation(field, core, angles, rows) -> list[np.ndarray]:
    """Ridge direction of each ray maximum relative to the local polar frame.

    The ridge tangent is the Hessian eigenvector of the smaller-magnitude
    eigenvalue; the result is the angle (degrees, -90..90) between the tangent
    and the circumferential direction at that point.
    """

    xx, yy, xy = field
    out = []
    for a, radii in enumerate(rows):
        if not len(radii):
            out.append(np.zeros(0))
            continue
        r = np.asarray(radii, float)
        c, s = np.cos(angles[a]), np.sin(angles[a])
        px = (core[0] + r * c).astype(np.float32).reshape(-1, 1)
        py = (core[1] + r * s).astype(np.float32).reshape(-1, 1)
        hxx, hyy, hxy = (
            cv2.remap(m, px, py, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[
                :, 0
            ]
            for m in (xx, yy, xy)
        )
        # Direction of the most negative curvature is the ridge normal.
        normal_angle = 0.5 * np.arctan2(2 * hxy, hxx - hyy) + np.pi / 2
        tangent_angle = normal_angle + np.pi / 2
        circumferential = angles[a] + np.pi / 2
        phi = np.degrees(tangent_angle - circumferential)
        out.append((phi + 90.0) % 180.0 - 90.0)
    return out


def _classical_maxima(
    gray_polar: np.ndarray,
    pattern_polar: np.ndarray | None,
    network_polar: np.ndarray,
    radii: np.ndarray,
    period: float,
    settings: HybridSettings,
    network_rows: list[np.ndarray],
) -> list[np.ndarray]:
    """Two-sided intensity maxima along each ray (subpixel, parabola).

    A maximum must stand above the darkest intensity on *both* sides within
    0.6 ring period (a bright ridge, not a step edge) and lie where the
    network's pattern channel is >= 0.5 and its ridge probability reaches
    ``classical_min_network_probability`` (both detectors agree). Its
    prominence must reach a fraction of this photograph's own ring contrast,
    the median prominence at the network's ridge maxima, so faint noise in
    dark regions (pupil, iris) does not qualify however low the local range
    is.
    """

    step = float(radii[1] - radii[0])
    values = cv2.GaussianBlur(gray_polar, (0, 0), sigmaX=1.0, sigmaY=0.01)
    width = max(2, int(round(0.6 * period / step)))
    padded = np.pad(values, ((0, 0), (width, width)), constant_values=np.inf)
    windows = np.lib.stride_tricks.sliding_window_view(padded, 2 * width + 1, axis=1)
    left_min = windows[:, :, :width].min(axis=2)
    right_min = windows[:, :, width + 1 :].min(axis=2)
    finite = np.where(np.isinf(windows), -np.inf, windows)
    local_max = finite.max(axis=2)
    local_min = np.minimum(left_min, right_min)
    prominence = values - np.maximum(left_min, right_min)
    relative = prominence / np.maximum(local_max - local_min, 1e-6)
    peak = np.zeros(values.shape, bool)
    peak[:, 1:-1] = (values[:, 1:-1] >= values[:, :-2]) & (
        values[:, 1:-1] > values[:, 2:]
    )
    step_index = [
        np.clip(np.round((row - radii[0]) / step).astype(int), 0, len(radii) - 1)
        for row in network_rows
    ]
    ring_contrast = [
        prominence[a, index] for a, index in enumerate(step_index) if len(index)
    ]
    reference = float(np.median(np.concatenate(ring_contrast))) if ring_contrast else 0
    minimum = max(
        settings.classical_min_prominence,
        settings.classical_min_contrast_fraction * reference,
    )
    peak &= (prominence >= minimum) & (
        relative >= settings.classical_min_relative_prominence
    )
    if pattern_polar is not None:
        peak &= pattern_polar >= 0.5
    peak &= network_polar >= settings.classical_min_network_probability
    rows = []
    for row in range(values.shape[0]):
        columns = np.flatnonzero(peak[row])
        columns = columns[(columns > 0) & (columns < values.shape[1] - 1)]
        before = values[row, columns - 1]
        centre = values[row, columns]
        after = values[row, columns + 1]
        curvature = before - 2 * centre + after
        offset = np.where(
            curvature < 0, 0.5 * (before - after) / np.minimum(curvature, -1e-6), 0.0
        )
        rows.append(radii[columns] + np.clip(offset, -0.5, 0.5) * step)
    return rows


def _ray_maxima(
    values: np.ndarray, radii: np.ndarray, minimum: float, min_separation_px: float
):
    """Subpixel ridge maxima along each row (ray) of a polar evidence array.

    Two maxima closer than ``min_separation_px`` without a clear valley
    between them (below half the lower peak) are one ridge with a noisy top;
    only the higher is kept, so a ridge never yields two observations.
    """

    left, centre, right = values[:, :-2], values[:, 1:-1], values[:, 2:]
    peak = (centre >= left) & (centre > right) & (centre >= minimum)
    curvature = left - 2 * centre + right
    offset = np.where(
        curvature < 0, 0.5 * (left - right) / np.minimum(curvature, -1e-6), 0.0
    )
    offset = np.clip(offset, -0.5, 0.5)
    step = float(radii[1] - radii[0])
    window = max(1, int(round(min_separation_px / step)))
    rows = []
    for row in range(values.shape[0]):
        columns = np.flatnonzero(peak[row]) + 1
        kept: list[int] = []
        for column in columns[np.argsort(-values[row, columns], kind="stable")]:
            merged = False
            for other in kept:
                if abs(other - column) <= window:
                    lo, hi = sorted((other, column))
                    valley = values[row, lo : hi + 1].min()
                    if valley >= 0.5 * values[row, column]:
                        merged = True
                        break
            if not merged:
                kept.append(int(column))
        kept.sort()
        kept_array = np.array(kept, int)
        rows.append(
            (radii[kept_array] + offset[row, kept_array - 1] * step).tolist()
            if kept
            else []
        )
    return rows


# ---------------------------------------------------------------------------
# association


def _runs(radii: list[float | None]) -> list[list[int]]:
    """Consecutive observed angle indices, joined across the 0/360 seam."""

    count = len(radii)
    observed = [r is not None for r in radii]
    if all(observed):
        return [list(range(count))]
    if not any(observed):
        return []
    start = next(i for i in range(count) if not observed[i])
    runs, current = [], []
    for step in range(1, count + 1):
        index = (start + step) % count
        if observed[index]:
            current.append(index)
        elif current:
            runs.append(current)
            current = []
    if current:
        runs.append(current)
    return runs


def _track_from_radii(
    radii: np.ndarray,
    sources: np.ndarray,
    angles: np.ndarray,
    core: np.ndarray,
    base: ExtractionOutput,
    settings: HybridSettings,
) -> RingTrack | None:
    """Observed runs as image-space segments; gaps as inferred links.

    A gap of at most ``max_gap_samples`` between consecutive runs becomes an
    inferred link whose display path interpolates the radius linearly in
    angle between the two ends. It is reported, never measured. Larger gaps
    stay open.
    """

    count = len(radii)
    as_list = [None if np.isnan(r) else float(r) for r in radii]
    runs = [run for run in _runs(as_list) if len(run) >= 3]
    pieces = []
    for run in runs:
        r = radii[run]
        theta = angles[run]
        pieces.append(
            np.stack([core[0] + r * np.cos(theta), core[1] + r * np.sin(theta)], axis=1)
        )
    piece_sources = [sources[run].astype(np.int8) for run in runs]
    if settings.refine_normal:
        # Network observations are refined on the ridge probability; intensity
        # observations keep their own subpixel intensity maximum.
        pieces = [
            np.where((src == 0)[:, None], _refine_across(p, base.ridge_probability), p)
            for p, src in zip(pieces, piece_sources, strict=True)
        ]
    if sum(len(p) for p in pieces) < settings.min_track_observations:
        return None
    links = []
    gaps_bridged = 0
    for k in range(len(runs)):
        if len(runs) == 1:
            break
        nxt = (k + 1) % len(runs)
        end, start = runs[k][-1], runs[nxt][0]
        gap = (start - end) % count
        if gap - 1 > settings.max_gap_samples:
            continue
        steps = np.arange(1, gap) / gap
        theta = angles[end] + steps * (2 * np.pi * gap / count)
        r = radii[end] + steps * (radii[start] - radii[end])
        inner = np.stack(
            [core[0] + r * np.cos(theta), core[1] + r * np.sin(theta)], axis=1
        )
        path = np.vstack([pieces[k][-1:], inner, pieces[nxt][:1]])
        links.append(
            Link(
                tuple(map(float, pieces[k][-1])),
                tuple(map(float, pieces[nxt][0])),
                _length(path),
                0.0,
                0.0,
                path_xy=path,
            )
        )
        gaps_bridged += 1
    full = len(runs) == 1 and len(runs[0]) == count
    closed = full or (len(runs) > 1 and gaps_bridged == len(runs))
    probability = [_sample_at(base.ridge_probability, p) for p in pieces]
    uncertainty = [_sample_at(base.uncertainty, p) for p in pieces]
    return RingTrack(
        0,
        pieces,
        probability,
        uncertainty,
        links,
        closed,
        association="polar_ordered",
        segment_sources=piece_sources,
    )


def _refine_across(points: np.ndarray, probability: np.ndarray) -> np.ndarray:
    """Move each point to the probability maximum across the local track normal.

    Sampling uses the track's own normal (not the ray), so eccentric rings are
    refined perpendicular to the ridge. The shift is bounded to one pixel.
    """

    if len(points) < 3:
        return points
    tangent = np.gradient(points, axis=0)
    tangent /= np.linalg.norm(tangent, axis=1, keepdims=True) + 1e-9
    normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
    offsets = np.array([-1.0, 0.0, 1.0], np.float32)
    probe = points[:, None, :] + normal[:, None, :] * offsets[None, :, None]
    values = cv2.remap(
        probability,
        probe[..., 0].astype(np.float32),
        probe[..., 1].astype(np.float32),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    before, centre, after = values[:, 0], values[:, 1], values[:, 2]
    curvature = before - 2 * centre + after
    shift = np.where(
        curvature < -1e-4, 0.5 * (before - after) / np.minimum(curvature, -1e-4), 0.0
    )
    shift = np.clip(shift, -1.0, 1.0)
    return points + normal * shift[:, None]


def _sample_at(image: np.ndarray, points: np.ndarray) -> np.ndarray:
    return cv2.remap(
        image,
        points[:, 0:1].astype(np.float32).copy(),
        points[:, 1:2].astype(np.float32).copy(),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )[:, 0]


def _polar_tracks(
    base: ExtractionOutput,
    settings: HybridSettings,
    chain_labels: np.ndarray,
    base_image: np.ndarray,
) -> tuple[list[RingTrack], list[RingTrack], dict]:
    """Reported tracks, tracks rejected after association, and diagnostics."""

    extraction = base.extraction
    core = np.asarray(extraction.core_xy, float)
    period = float(extraction.period_px)
    evidence = _evidence(
        base,
        chain_labels,
        settings.evidence_radius_px,
        settings.pattern_region_probability,
    )
    # Rays must reach every ridge that is evidence: the pattern region holds
    # rings the v2.0 chains do not (faint outer rings fail its contrast test),
    # so the chains' own extent would end the rays short of them.
    ridge_y, ridge_x = np.nonzero(evidence >= settings.min_peak_probability)
    if not len(ridge_x):
        pattern_points = np.vstack([ring.all_points for ring in extraction.rings])
        ridge_x, ridge_y = pattern_points[:, 0], pattern_points[:, 1]
    reach = float(np.max(np.hypot(ridge_x - core[0], ridge_y - core[1])))
    max_radius = reach + settings.radial_margin_periods * period
    radii = np.arange(
        1.0, max_radius + settings.radial_step_px, settings.radial_step_px
    )
    # Rays at the centre of each angular bin (k + 0.5) so reported angular
    # coverage, binned per degree, is not aliased by floating-point rounding.
    angles = (np.arange(settings.angle_samples) + 0.5) * (
        2 * np.pi / settings.angle_samples
    )
    map_x = (core[0] + np.cos(angles)[:, None] * radii[None, :]).astype(np.float32)
    map_y = (core[1] + np.sin(angles)[:, None] * radii[None, :]).astype(np.float32)
    polar = cv2.remap(
        evidence, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )
    candidates = [
        np.asarray(row, float)
        for row in _ray_maxima(
            polar,
            radii,
            settings.min_peak_probability,
            settings.min_ridge_separation_px,
        )
    ]
    sources = [np.zeros(len(row), np.int8) for row in candidates]
    gray = None
    if settings.classical_evidence:
        gray = cv2.GaussianBlur(to_gray_float(base_image), (0, 0), 0.7)
        gray_polar = cv2.remap(
            gray, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        pattern_polar = (
            cv2.remap(
                base.pattern_probability,
                map_x,
                map_y,
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
            )
            if base.pattern_probability is not None
            else None
        )
        network_polar = cv2.remap(
            base.ridge_probability,
            map_x,
            map_y,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
        )
        classical = _classical_maxima(
            gray_polar,
            pattern_polar,
            network_polar,
            radii,
            period,
            settings,
            candidates,
        )
        for a, extra in enumerate(classical):
            ai = candidates[a]
            if len(ai):
                near = np.min(np.abs(extra[:, None] - ai[None, :]), axis=1)
                extra = extra[near > settings.min_ridge_separation_px]
            if len(extra):
                merged = np.concatenate([ai, extra])
                order = np.argsort(merged)
                candidates[a] = merged[order]
                sources[a] = np.concatenate([sources[a], np.ones(len(extra), np.int8)])[
                    order
                ]
    orientations = None
    if settings.use_orientation:
        orientations = _polar_orientation(
            _orientation_field(base.ridge_probability), core, angles, candidates
        )
        if gray is not None:
            gray_orientation = _polar_orientation(
                _orientation_field(-gray, max(1.0, period / 4)),
                core,
                angles,
                candidates,
            )
            orientations = [
                np.where(src == 1, g, o)
                for src, g, o in zip(
                    sources, gray_orientation, orientations, strict=True
                )
            ]
    raw = associate(
        candidates,
        period,
        AssociationParameters(
            max_gap_samples=settings.max_gap_samples,
            step_spacing_fraction=settings.max_step_spacing_fraction,
            min_observations=settings.min_track_observations,
            max_orientation_change_deg=settings.max_orientation_change_deg,
        ),
        orientations,
    )
    consistency: dict = {}
    if settings.neighbour_consistency:
        outliers = drift_outliers(
            raw, period, max_drift_periods=settings.max_neighbour_drift_periods
        )
        raw = remove_and_cut(raw, outliers, settings.max_gap_samples)
        consistency["drift_outliers_removed"] = int(outliers.sum())
        raw, cuts = gap_cuts(
            raw, period, max_drift_periods=settings.max_neighbour_drift_periods
        )
        consistency["gap_association_cuts"] = cuts
    raw = raw[
        np.count_nonzero(~np.isnan(raw), axis=1) >= settings.min_track_observations
    ]
    lookup = [
        dict(zip(row.tolist(), src.tolist(), strict=True))
        for row, src in zip(candidates, sources, strict=True)
    ]
    source_rows = np.array(
        [
            [lookup[a].get(r, 0) if not np.isnan(r) else -1 for a, r in enumerate(row)]
            for row in raw
        ],
        np.int8,
    ).reshape(raw.shape)

    def build(row: np.ndarray, src: np.ndarray) -> RingTrack | None:
        return _track_from_radii(row, src, angles, core, base, settings)

    built = [build(row, src) for row, src in zip(raw, source_rows, strict=True)]
    strong = np.array(
        [
            track is not None
            and track.mean_probability >= settings.min_track_mean_probability
            for track in built
        ],
        bool,
    )
    rejected = [t for t, ok in zip(built, strong, strict=True) if t and not ok]
    consistency["weak_tracks_rejected"] = len(rejected)
    rows, row_sources = raw[strong], source_rows[strong]
    tracks = [t for t, ok in zip(built, strong, strict=True) if ok]
    grouped = 0
    if settings.group_ring_fragments and len(rows) > 2:
        merged_rows, merged_sources, merged_tracks = [], [], []
        for group in group_ring_fragments(rows, period):
            row, src = rows[group[0]].copy(), row_sources[group[0]].copy()
            for member in group[1:]:
                fill = np.isnan(row)
                row = np.where(fill, rows[member], row)
                src = np.where(fill, row_sources[member], src)
            merged_rows.append(row)
            merged_sources.append(src)
            merged_tracks.append(
                tracks[group[0]] if len(group) == 1 else build(row, src)
            )
            grouped += len(group) - 1
        rows, tracks = np.array(merged_rows).reshape(-1, raw.shape[1]), merged_tracks
        row_sources = np.array(merged_sources).reshape(-1, raw.shape[1])
    consistency["ring_fragments_grouped"] = grouped
    isolated = np.zeros(len(rows), bool)
    if settings.max_isolation_periods is not None and len(rows):
        isolated = isolated_tracks(
            rows,
            period,
            ring_coverage=settings.min_ring_coverage,
            min_rings=settings.min_confirmed_rings,
            max_gap_periods=settings.max_isolation_periods,
        )
    rejected += [t for t, out in zip(tracks, isolated, strict=True) if out]
    tracks = [t for t, out in zip(tracks, isolated, strict=True) if not out]
    consistency["isolated_tracks_rejected"] = int(isolated.sum())
    classical_used = int(np.count_nonzero(row_sources[~isolated] == 1))
    return (
        tracks,
        rejected,
        {
            "classical_observations": classical_used,
            "polar_candidates": int(sum(len(r) for r in candidates)),
            "polar_tracks": len(tracks),
            **consistency,
            "ray_radius_px": max_radius,
        },
    )


def _local_arcs(
    base: ExtractionOutput, tracks: list[RingTrack], shape, tolerance_px: float
) -> list[RingTrack]:
    """v2.0 arcs that no polar track explains and that cross no polar track."""

    explained = np.zeros(shape, np.uint8)
    for track in tracks:
        for piece in track.segments:
            pts = np.round(piece * 16).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(explained, [pts], False, 1, 1, cv2.LINE_8, 4)
    size = 2 * int(np.ceil(tolerance_px)) + 1
    explained = cv2.dilate(
        explained, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    )
    kept: list[RingTrack] = []
    period = float(base.extraction.period_px or 1.0)
    for ring in base.extraction.rings:
        segments, probs, uncs = [], [], []
        for seg, prob, unc in zip(
            ring.segments,
            ring.segment_probability,
            ring.segment_uncertainty,
            strict=True,
        ):
            px = np.clip(np.round(seg[:, 0]).astype(int), 0, shape[1] - 1)
            py = np.clip(np.round(seg[:, 1]).astype(int), 0, shape[0] - 1)
            free = explained[py, px] == 0
            # Keep only runs of unexplained points long enough to be a ridge.
            for run in _bool_runs(free):
                if len(run) >= 5 and _length(seg[run]) >= 2 * period:
                    segments.append(seg[run])
                    probs.append(prob[run])
                    uncs.append(unc[run])
        if segments:
            for seg, prob, unc in zip(segments, probs, uncs, strict=True):
                kept.append(
                    RingTrack(
                        0, [seg], [prob], [unc], [], False, association="local_arc"
                    )
                )
    return kept


def _bool_runs(mask: np.ndarray) -> list[np.ndarray]:
    indices = np.flatnonzero(mask)
    if not len(indices):
        return []
    return np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)


def _length(points: np.ndarray) -> float:
    return (
        float(np.sum(np.hypot(*np.diff(points, axis=0).T))) if len(points) > 1 else 0.0
    )


def _crosses(a: np.ndarray, others: list[np.ndarray]) -> bool:
    from .evaluation import crossing_count

    return any(crossing_count([[a], [o]]) for o in others)


def locate_pattern_roi(
    image: np.ndarray, model: RingSegmentationModel, settings: HybridSettings
) -> tuple[tuple[int, int, int, int] | None, dict]:
    """Frame region containing the reflected ring pattern, or None.

    The model's pattern channel is evaluated on a reduced copy of the frame;
    connected pattern regions are weighted by their ridge probability, and
    the region bounds every component with a substantial share of it. None
    means "use the whole frame" (small frame, no pattern found, or a region
    so large that cropping saves little); the whole-frame path is exactly the
    v2.0 behaviour, so localisation can only narrow, never lose, the search.
    """

    height, width = image.shape[:2]
    side = settings.roi_search_side_px
    if side <= 0 or max(height, width) <= side:
        return None, {"roi": "full_frame_small"}
    scale = side / max(height, width)
    small = cv2.resize(
        image,
        (max(16, round(width * scale)), max(16, round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    maps = model.predict(small, flip_tta=False)
    mask = (maps.pattern_probability >= settings.roi_min_pattern_probability).astype(
        np.uint8
    )
    count, labels = cv2.connectedComponents(mask, connectivity=8)
    if count <= 1:
        return None, {"roi": "full_frame_no_pattern"}
    mass = np.bincount(
        labels.ravel(), weights=maps.centreline_probability.ravel(), minlength=count
    )[1:]
    keep = np.flatnonzero(mass >= settings.roi_min_component_fraction * mass.max()) + 1
    ys, xs = np.nonzero(np.isin(labels, keep))
    x0, x1 = xs.min() / scale, (xs.max() + 1) / scale
    y0, y1 = ys.min() / scale, (ys.max() + 1) / scale
    margin = settings.roi_margin_fraction * max(x1 - x0, y1 - y0) + 2 / scale
    box = (
        int(max(0, np.floor(x0 - margin))),
        int(max(0, np.floor(y0 - margin))),
        int(min(width, np.ceil(x1 + margin))),
        int(min(height, np.ceil(y1 + margin))),
    )
    area = (box[2] - box[0]) * (box[3] - box[1])
    if area > settings.roi_max_area_fraction * height * width:
        return None, {"roi": "full_frame_large_region"}
    return box, {"roi": "cropped", "roi_components": int(len(keep))}


def _translated(extraction: RingExtraction, dx: float, dy: float) -> RingExtraction:
    """The extraction with every coordinate shifted by (dx, dy)."""

    if dx == 0 and dy == 0:
        return extraction
    offset = np.array([dx, dy])

    def point(p):
        return None if p is None else (float(p[0] + dx), float(p[1] + dy))

    def link(item: Link) -> Link:
        return replace(
            item,
            start_xy=point(item.start_xy),
            end_xy=point(item.end_xy),
            path_xy=None if item.path_xy is None else item.path_xy + offset,
        )

    rings = [
        replace(
            ring,
            segments=[segment + offset for segment in ring.segments],
            links=[link(item) for item in ring.links],
        )
        for ring in extraction.rings
    ]
    box = extraction.pattern_bbox_xyxy
    return replace(
        extraction,
        rings=rings,
        rejected_chains=[c + offset for c in extraction.rejected_chains],
        ambiguous_ends_xy=[point(p) for p in extraction.ambiguous_ends_xy],
        rejected_links=[link(item) for item in extraction.rejected_links],
        core_xy=point(extraction.core_xy),
        pattern_bbox_xyxy=None
        if box is None
        else (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy),
    )


def extract_rings_hybrid(
    image: np.ndarray,
    model: RingSegmentationModel,
    settings: HybridSettings | None = None,
) -> HybridOutput:
    """v2.1 extraction; coordinates are in the full frame's pixel grid."""

    settings = settings or HybridSettings()
    if image.ndim not in (2, 3) or min(image.shape[:2]) < 16:
        raise ValueError("image must be a 2-D or 3-D array of at least 16x16 px")
    start = time.perf_counter()
    box, roi_info = locate_pattern_roi(image, model, settings)
    roi_time = time.perf_counter() - start
    output = _extract_in_box(image, model, settings, box)
    if box is not None:
        needed = _required_box(output, image.shape, settings)
        if needed is None or not _contains(box, needed):
            # The reduced-resolution search missed part (or all) of the
            # pattern: run once more on the region the result needs, or on
            # the whole frame when nothing was found.
            box = None if needed is None else _union(box, needed)
            output = _extract_in_box(image, model, settings, box)
            roi_info = {**roi_info, "roi_expanded": True}
    output.extraction = replace(
        output.extraction, diagnostics={**output.extraction.diagnostics, **roi_info}
    )
    output.diagnostics.update(roi_info)
    output.timings_s = {"roi_localisation_s": roi_time, **output.timings_s}
    return output


def _extract_in_box(image, model, settings, box) -> HybridOutput:
    x0, y0 = (box[0], box[1]) if box else (0, 0)
    frame = image[box[1] : box[3], box[0] : box[2]] if box else image
    output = _extract_in_frame(np.ascontiguousarray(frame), model, settings)
    output.extraction = _translated(output.extraction, x0, y0)
    output.roi_xyxy = box or (0, 0, image.shape[1], image.shape[0])
    return output


def _required_box(output: HybridOutput, shape, settings: HybridSettings):
    """Frame region the found pattern needs (its ray reach plus a margin)."""

    extraction = output.extraction
    if not extraction.rings or extraction.core_xy is None:
        return None
    reach = float(output.diagnostics.get("ray_radius_px") or 0)
    if not reach:
        x0, y0, x1, y1 = extraction.pattern_bbox_xyxy
        reach = max(x1 - x0, y1 - y0) / 2
    reach *= 1 + settings.roi_margin_fraction
    cx, cy = extraction.core_xy
    return (
        int(max(0, np.floor(cx - reach))),
        int(max(0, np.floor(cy - reach))),
        int(min(shape[1], np.ceil(cx + reach))),
        int(min(shape[0], np.ceil(cy + reach))),
    )


def _contains(outer, inner) -> bool:
    return (
        outer[0] <= inner[0]
        and outer[1] <= inner[1]
        and outer[2] >= inner[2]
        and outer[3] >= inner[3]
    )


def _union(a, b):
    return (min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))


def _extract_in_frame(
    image: np.ndarray, model: RingSegmentationModel, settings: HybridSettings
) -> HybridOutput:
    start = time.perf_counter()
    base = extract_rings(image, "ai", model, settings.extraction)
    timings = {f"v2_{k}": v for k, v in base.timings_s.items()}
    timings["v2_total_s"] = time.perf_counter() - start
    v2 = base.extraction
    if not v2.pattern_found or v2.core_xy is None or not v2.period_px:
        return HybridOutput(base, v2, "v2_fallback", timings, settings, {})
    start = time.perf_counter()
    shape = base.ridge_probability.shape
    labels = _pattern_chain_labels(base, shape)
    tracks, rejected, diagnostics = _polar_tracks(base, settings, labels, image)
    timings["polar_association_s"] = time.perf_counter() - start
    start = time.perf_counter()
    local: list[RingTrack] = []
    if settings.keep_local_arcs:
        candidates = _local_arcs(base, tracks, shape, 2.0)
        reference = [piece for track in tracks for piece in track.segments]
        for track in candidates:
            if not _crosses(track.segments[0], reference):
                local.append(track)
                reference.append(track.segments[0])
    timings["local_arcs_s"] = time.perf_counter() - start
    weak_segments = [segment for track in rejected for segment in track.segments]
    rings = tracks + local
    if not rings:
        extraction = replace(
            v2,
            rings=[],
            rejected_chains=list(v2.rejected_chains) + weak_segments,
            pattern_found=False,
            failure_reason="NO_RING_TRACKS",
        )
        return HybridOutput(
            base, extraction, "polar_association", timings, settings, diagnostics
        )
    labels_all = np.zeros(shape, np.int32)
    _order_and_measure(rings, v2.core_xy, labels_all, float(v2.period_px))
    points = np.vstack([ring.all_points for ring in rings])
    confirmed = sum(
        ring.angular_coverage_fraction >= settings.min_ring_coverage for ring in rings
    )
    diagnostics["confirmed_rings"] = int(confirmed)
    found = confirmed >= settings.min_confirmed_rings
    extraction = RingExtraction(
        found,
        rings,
        list(v2.rejected_chains) + weak_segments,
        list(v2.ambiguous_ends_xy),
        list(v2.rejected_links),
        v2.core_xy,
        v2.period_px,
        tuple(float(v) for v in (*points.min(axis=0), *points.max(axis=0))),
        None if found else INSUFFICIENT_RING_TRACKS,
        {
            **v2.diagnostics,
            **diagnostics,
            "local_arcs": len(local),
        },
    )
    diagnostics["local_arcs"] = len(local)
    return HybridOutput(
        base, extraction, "polar_association", timings, settings, diagnostics
    )
