"""Uncalibrated, image-space measurements for the experimental pipeline.

Every numeric setting is an engineering parameter. Nothing in this module is
a validated capture rule or a clinical measurement.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import cv2
import numpy as np

from ..contracts import (
    CentreDiagnostics,
    CentreInformation,
    CentreStatus,
    ExperimentalConfiguration,
    FeatureMeasurements,
    FeatureStatus,
    MeasurementValidity,
    QualityMeasurements,
    QualityStatus,
    ReasonCode,
    RingTrack,
    RingTrackingInformation,
    RingTrackingStatus,
)


@dataclass(frozen=True)
class PolarSamples:
    """Grayscale polar samples and the matching image-space coordinates."""

    values: np.ndarray
    angles_deg: np.ndarray
    radii_px: np.ndarray
    valid: np.ndarray


@dataclass(frozen=True)
class RingCandidates:
    """Bright radial peaks, with an empty list retained for every missing angle."""

    angles_deg: list[float]
    radii_by_angle_px: list[list[float]]


@dataclass(frozen=True)
class ExperimentalArtifacts:
    """Rendered overlays, kept outside all analytical image inputs."""

    centre_overlay_png: bytes
    ring_candidate_overlay_png: bytes
    polar_view_png: bytes


# Radial high-pass scale for centre coherence: about three ring widths.
_RING_HIGH_PASS_SIGMA_PX = 3.0


def grayscale_u8(image: np.ndarray) -> np.ndarray:
    """Convert grayscale/BGR/BGRA input to an 8-bit analytical view."""

    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] in {3, 4}:
        gray = cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY)
    else:
        raise ValueError("image must have one, three or four channels")
    if gray.dtype == np.uint8:
        return gray
    if gray.dtype == np.uint16:
        return (gray / 257.0).round().astype(np.uint8)
    converted = np.nan_to_num(gray, nan=0.0, posinf=255.0, neginf=0.0)
    if converted.max(initial=0) <= 1.0:
        converted = converted * 255.0
    return np.clip(converted, 0, 255).astype(np.uint8)


def _ring_evidence(
    gray: np.ndarray, configuration: ExperimentalConfiguration
) -> np.ndarray:
    """Local bright ridges; suppress broad skin/sclera without a skin-colour rule."""
    width = configuration.ring_background_window_px | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (width, width))
    return cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)


def _analysis_scale(gray: np.ndarray, maximum_side: int) -> tuple[np.ndarray, float]:
    height, width = gray.shape
    scale = min(1.0, maximum_side / max(height, width))
    if scale == 1.0:
        return gray, 1.0
    size = (max(1, round(width * scale)), max(1, round(height * scale)))
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA), scale


def _circle_support(
    gradient: np.ndarray,
    centre_x: float,
    centre_y: float,
    radii: np.ndarray,
    configuration: ExperimentalConfiguration,
    threshold_value: float | None = None,
) -> tuple[list[float], list[float]]:
    angles = np.linspace(
        0.0,
        2.0 * np.pi,
        max(180, configuration.polar_angle_samples // 2),
        endpoint=False,
    )
    xx = centre_x + radii[:, None] * np.cos(angles)[None, :]
    yy = centre_y + radii[:, None] * np.sin(angles)[None, :]
    sampled = cv2.remap(
        gradient,
        xx.astype(np.float32),
        yy.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    coverage = np.mean(
        sampled
        >= (
            configuration.edge_gradient_floor
            if threshold_value is None
            else threshold_value
        ),
        axis=1,
    )
    threshold = configuration.centre_min_ring_angular_coverage
    peaks = [
        index
        for index in range(1, len(radii) - 1)
        if coverage[index] >= threshold
        and coverage[index] >= coverage[index - 1]
        and coverage[index] >= coverage[index + 1]
    ]
    ranked = sorted(peaks, key=lambda index: coverage[index], reverse=True)
    selected: list[int] = []
    minimum_separation = max(4.0, configuration.polar_radial_step_px * 3.0)
    for index in ranked:
        if all(
            abs(radii[index] - radii[other]) >= minimum_separation for other in selected
        ):
            selected.append(index)
    selected.sort()
    return (
        [float(radii[index]) for index in selected],
        [float(coverage[index]) for index in selected],
    )


def _ring_profiles(
    evidence: np.ndarray,
    centres_x: np.ndarray,
    centre_y: float,
    radii: np.ndarray,
    angle_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Radially high-passed ray profiles about candidate centres on one row.

    Returns the angle-averaged profile of each candidate and the per-radius
    mean energy of its individual rays. Subtracting a radial Gaussian (about three ring
    widths) removes slow brightness trends, which would otherwise look
    coherent around any point of a smooth or defocused region.
    """

    angles = np.linspace(0.0, 2.0 * np.pi, angle_count, endpoint=False)
    shape = (len(centres_x), angle_count, len(radii))
    map_x = np.broadcast_to(
        centres_x[:, None, None] + np.cos(angles)[None, :, None] * radii, shape
    )
    map_y = np.broadcast_to(
        centre_y + np.sin(angles)[None, :, None] * radii[None, None, :], shape
    )
    sampled = cv2.remap(
        evidence,
        map_x.reshape(-1, len(radii)).astype(np.float32),
        map_y.reshape(-1, len(radii)).astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    sigma = _RING_HIGH_PASS_SIGMA_PX / float(radii[1] - radii[0])
    # A near-zero sigmaY gives a one-row kernel: rays are filtered separately.
    trend = cv2.GaussianBlur(
        sampled, (0, 0), sigmaX=sigma, sigmaY=0.01, borderType=cv2.BORDER_REFLECT
    )
    high_pass = (sampled - trend).reshape(shape)
    return high_pass.mean(axis=1), np.mean(high_pass**2, axis=1)


def _ring_coherence(
    evidence: np.ndarray,
    centres_x: np.ndarray,
    centre_y: float,
    radii: np.ndarray,
    angle_count: int,
) -> np.ndarray:
    """Rotational coherence (0-1) of ring evidence about candidate centres.

    The energy of the angle-averaged profile divided by the mean per-ray
    energy: near 1 when all rays cross the same ring sequence (concentric
    about the candidate), near 0 for unrelated texture such as lashes. Rays
    without structure lower the score in proportion, so an occluded sector
    weakens but does not erase support. The +1 keeps empty regions at zero.
    """

    mean_profile, ray_energy = _ring_profiles(
        evidence, centres_x, centre_y, radii, angle_count
    )
    return np.mean(mean_profile**2, axis=1) / (np.mean(ray_energy, axis=1) + 1.0)


def _refine_centre(
    gray: np.ndarray,
    start_x: float,
    start_y: float,
    pattern_radius: float,
    configuration: ExperimentalConfiguration,
) -> tuple[float, float, float, list[float]]:
    """Move a coarse centre to the centre of the innermost rings.

    Off-axis captures produce eccentric reflections: outer rings, which hold
    most gradient votes, are centred away from the inner rings around the
    central reflex. Polar measurements need the inner centre so every ray
    crosses rings in order. Coherence is evaluated only over inner radii and
    excludes the smallest radii, so a candidate sitting on one bright band
    cannot score itself. A dense grid is followed by two finer grids because
    coherence falls off within about half a ring period.

    Returns the refined centre, its coherence and the radii of coherent
    bright ridges (peaks of the angle-averaged profile) about it.
    """

    inner_radius = pattern_radius * configuration.centre_refine_inner_fraction
    radii = np.arange(0.2 * inner_radius, inner_radius, 0.5, dtype=np.float64)
    if len(radii) < 8:
        return start_x, start_y, 0.0, []
    search = pattern_radius * configuration.centre_refine_search_fraction
    margin = search + pattern_radius + configuration.ring_background_window_px
    left = int(max(0, np.floor(start_x - margin)))
    top = int(max(0, np.floor(start_y - margin)))
    right = int(min(gray.shape[1], np.ceil(start_x + margin) + 1))
    bottom = int(min(gray.shape[0], np.ceil(start_y + margin) + 1))
    evidence = _ring_evidence(
        np.ascontiguousarray(gray[top:bottom, left:right]), configuration
    ).astype(np.float32)
    best = (-1.0, start_x - left, start_y - top)
    # Integer steps keep every grid on the start point's quarter-pixel lattice.
    coarse_step = float(max(1, round(pattern_radius / 45.0)))
    # The coarse grid samples rays at 1 px, enough for the ~4 px wide rings,
    # and the finer grids at 0.5 px.
    for step, half_width, angle_count, ray_step in (
        (coarse_step, search, 60, 2),
        (1.0, coarse_step + 1.0, 90, 1),
        (0.25, 1.5, 120, 1),
    ):
        # Scores from different angle counts are not compared across stages.
        _, centre_x, centre_y = best
        best = (-1.0, centre_x, centre_y)
        xs = np.arange(centre_x - half_width, centre_x + half_width + 1e-9, step)
        ys = np.arange(centre_y - half_width, centre_y + half_width + 1e-9, step)
        # remap accepts fewer than SHRT_MAX map rows per call.
        chunk = max(1, 32766 // angle_count)
        for y in ys:
            for start in range(0, len(xs), chunk):
                row = xs[start : start + chunk]
                scores = _ring_coherence(
                    evidence, row, y, radii[::ray_step], angle_count
                )
                index = int(np.argmax(scores))
                if scores[index] > best[0]:
                    best = (float(scores[index]), float(row[index]), float(y))
    coherence, centre_x, centre_y = best
    # Ridges are counted over the whole pattern: the outer rings stay centred
    # near the start point, so their extent grows by the refinement offset.
    outer_radius = pattern_radius + np.hypot(
        centre_x + left - start_x, centre_y + top - start_y
    )
    support_radii = np.arange(radii[0], outer_radius, 0.5, dtype=np.float64)
    mean_profile, ray_energy = _ring_profiles(
        evidence, np.array([centre_x]), centre_y, support_radii, 360
    )
    ridge_radii = _coherent_ridge_radii(
        mean_profile[0], ray_energy[0], support_radii, configuration
    )
    return (
        centre_x + left,
        centre_y + top,
        min(1.0, max(0.0, coherence)),
        ridge_radii,
    )


def _coherent_ridge_radii(
    profile: np.ndarray,
    ray_energy: np.ndarray,
    radii: np.ndarray,
    configuration: ExperimentalConfiguration,
) -> list[float]:
    """Radii where the angle-averaged profile has a clear bright ridge.

    A ridge counts where the averaged profile reaches half the RMS of the
    individual rays at that radius: the test is relative to the image's own
    ring contrast rather than an absolute intensity, only structure present
    on most rays survives, and unrelated texture at other radii (eyelashes,
    non-concentric outer rings) does not raise the bar.
    """

    floor = 0.5 * np.sqrt(ray_energy)
    step = float(radii[1] - radii[0])
    separation = max(1, int(round(configuration.candidate_min_spacing_px / step)))
    ridges: list[float] = []
    last = -separation
    for index in range(1, len(profile) - 1):
        if (
            profile[index] > 0
            and profile[index] >= floor[index]
            and profile[index] >= profile[index - 1]
            and profile[index] > profile[index + 1]
            and index - last >= separation
        ):
            ridges.append(float(radii[index]))
            last = index
    return ridges


def _centre_not_found(image: np.ndarray) -> CentreInformation:
    return CentreInformation(
        experimental=True,
        failure_reason=ReasonCode.CENTRE_NOT_FOUND,
        diagnostics=CentreDiagnostics(
            candidate_x_px=None,
            candidate_y_px=None,
            edge_point_count=0,
            peak_vote_count=0.0,
            supporting_edge_band_count=0,
            supporting_edge_radii_px=[],
            ring_angular_coverage=[],
            search_region_xyxy_px=[
                0.0,
                0.0,
                float(image.shape[1]),
                float(image.shape[0]),
            ],
        ),
    )


def estimate_centre(
    image: np.ndarray,
    configuration: ExperimentalConfiguration | None = None,
) -> CentreInformation:
    """Estimate a Placido-ring centre from radial gradient symmetry.

    A centre is returned only when multiple separated circular edge bands
    support the same candidate. The image midpoint is never used as fallback.
    """

    configuration = configuration or ExperimentalConfiguration()
    original_gray = grayscale_u8(image)
    gray, scale = _analysis_scale(original_gray, configuration.max_analysis_side_px)
    height, width = gray.shape
    minimum_dimension = float(min(height, width))
    min_radius = max(4.0, minimum_dimension * configuration.centre_radius_min_fraction)
    max_radius = minimum_dimension * configuration.centre_radius_max_fraction
    radius_step = max(
        1.5, minimum_dimension * configuration.centre_radius_step_fraction
    )
    radii = np.arange(min_radius, max_radius + radius_step, radius_step)
    evidence = _ring_evidence(gray, configuration)
    blurred = cv2.GaussianBlur(evidence, (5, 5), 1.0)
    dx = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
    dy = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
    gradient = cv2.magnitude(dx, dy)
    edge_mask = gradient >= configuration.edge_gradient_floor
    ys, xs = np.nonzero(edge_mask)
    if len(xs) > 30_000:
        stride = int(np.ceil(len(xs) / 30_000))
        xs, ys = xs[::stride], ys[::stride]
    # A frame whose shorter side leaves no room for a ring beyond the minimum
    # radius cannot hold a Placido pattern; searching it would sample no radii.
    if len(xs) == 0 or max_radius <= min_radius:
        return _centre_not_found(image)

    magnitudes = gradient[ys, xs]
    unit_x = dx[ys, xs] / np.maximum(magnitudes, 1e-6)
    unit_y = dy[ys, xs] / np.maximum(magnitudes, 1e-6)
    weights = np.minimum(magnitudes, 1020.0) / 1020.0
    accumulator = np.zeros((height, width), dtype=np.float32)
    for radius in radii:
        for direction in (-1.0, 1.0):
            candidate_x = np.rint(xs + direction * unit_x * radius).astype(np.int32)
            candidate_y = np.rint(ys + direction * unit_y * radius).astype(np.int32)
            in_frame = (
                (candidate_x >= 0)
                & (candidate_x < width)
                & (candidate_y >= 0)
                & (candidate_y < height)
            )
            np.add.at(
                accumulator,
                (candidate_y[in_frame], candidate_x[in_frame]),
                weights[in_frame],
            )
    accumulator = cv2.GaussianBlur(accumulator, (0, 0), 2.0)

    candidate_indices: list[tuple[float, int, int]] = []
    search = accumulator.copy()
    suppression_radius = max(5, round(minimum_dimension * 0.025))
    for _ in range(configuration.centre_candidate_count):
        _, peak, _, location = cv2.minMaxLoc(search)
        peak_value = float(peak)
        x, y = map(int, location)
        if peak_value <= 0.0:
            break
        candidate_indices.append((peak_value, x, y))
        cv2.circle(search, (x, y), suppression_radius, 0.0, thickness=-1)

    best: tuple[float, int, float, int, int, list[float], list[float]] | None = None
    for votes, x, y in candidate_indices:
        supported_radii, coverages = _circle_support(
            gradient, x, y, radii, configuration
        )
        rank = (
            float(sum(value**2 for value in coverages)),
            len(supported_radii),
            votes,
        )
        if best is None or rank > (best[0], best[1], best[2]):
            best = (
                rank[0],
                rank[1],
                rank[2],
                x,
                y,
                supported_radii,
                coverages,
            )

    if best is None:
        # Edge points existed, but no vote landed inside the frame.
        return _centre_not_found(image)
    _, support_count, peak_votes, coarse_x, coarse_y, supported, coverages = best
    bright_radius_range = np.arange(4.0, max_radius, 1.0)
    coarse_bright, _ = _circle_support(
        evidence,
        coarse_x,
        coarse_y,
        bright_radius_range,
        configuration,
        configuration.centre_min_bright_ring_intensity,
    )
    scale_x = width / original_gray.shape[1]
    scale_y = height / original_gray.shape[0]
    original_x = (coarse_x + 0.5) / scale_x - 0.5
    original_y = (coarse_y + 0.5) / scale_y - 0.5
    bright_radii = coarse_bright
    coherence = None
    pattern_radius = None
    # The outer bright bands (or, at low contrast, edge bands) around the
    # coarse centre give the pattern scale used to refine towards the inner
    # rings. Without either there is no pattern to refine.
    outer_radii = coarse_bright or supported
    if support_count >= configuration.centre_min_supporting_rings and outer_radii:
        coarse_pattern_radius = max(outer_radii) / scale
        refined_x, refined_y, coherence, ridge_radii = _refine_centre(
            original_gray, original_x, original_y, coarse_pattern_radius, configuration
        )
        # Bright rings concentric with the refined centre, in analysis pixels
        # like the coarse support radii.
        bright_radii = [radius * scale for radius in ridge_radii]
        # Outer rings stay centred near the coarse centre, so their farthest
        # extent from the refined centre is their radius plus the offset.
        offset = float(np.hypot(refined_x - original_x, refined_y - original_y))
        pattern_radius = max(
            [
                coarse_pattern_radius + offset,
                *(radius / scale for radius in bright_radii),
            ]
        )
        original_x, original_y = refined_x, refined_y
    search_radius = max_radius / scale
    diagnostics = CentreDiagnostics(
        candidate_x_px=float(original_x),
        candidate_y_px=float(original_y),
        edge_point_count=int(len(xs)),
        peak_vote_count=float(peak_votes),
        supporting_bright_ring_radii_px=[
            float(radius / scale) for radius in bright_radii
        ],
        supporting_edge_band_count=support_count,
        supporting_edge_radii_px=[float(radius / scale) for radius in supported],
        ring_angular_coverage=coverages,
        search_region_xyxy_px=[
            max(0.0, original_x - search_radius),
            max(0.0, original_y - search_radius),
            min(float(image.shape[1]), original_x + search_radius),
            min(float(image.shape[0]), original_y + search_radius),
        ],
        ring_coherence=coherence,
        ring_pattern_radius_px=pattern_radius,
    )
    if (
        coherence is None
        or coherence < configuration.centre_min_ring_coherence
        or len(bright_radii) < configuration.centre_min_supporting_rings
    ):
        return CentreInformation(
            experimental=True,
            diagnostics=diagnostics,
            failure_reason=ReasonCode.CENTRE_UNRELIABLE,
        )
    return CentreInformation(
        status=CentreStatus.DETECTED,
        x_px=float(original_x),
        y_px=float(original_y),
        source="inner_ring_coherence_v1",
        experimental=True,
        diagnostics=diagnostics,
    )


def assess_quality(
    image: np.ndarray,
    configuration: ExperimentalConfiguration | None = None,
) -> QualityMeasurements:
    """Calculate descriptive image statistics without pass/fail thresholds."""

    configuration = configuration or ExperimentalConfiguration()
    gray = grayscale_u8(image)
    measured, _ = _analysis_scale(gray, configuration.max_analysis_side_px)
    laplacian_variance = float(cv2.Laplacian(measured, cv2.CV_64F).var())
    heights, widths = image.shape[:2]
    channel_count = 1 if image.ndim == 2 else int(image.shape[2])
    sector_count = configuration.quality_sector_count
    return QualityMeasurements(
        status=QualityStatus.MEASURED,
        experimental=True,
        image_width_px=int(widths),
        image_height_px=int(heights),
        channel_count=channel_count,
        brightness_mean=float(np.mean(measured)),
        contrast_stddev=float(np.std(measured)),
        blur_laplacian_variance=laplacian_variance,
        underexposed_pixel_fraction=float(
            np.mean(measured <= configuration.quality_dark_pixel_threshold)
        ),
        saturated_pixel_fraction=float(
            np.mean(measured >= configuration.quality_saturated_pixel_threshold)
        ),
        sector_count=sector_count,
        validity=MeasurementValidity.MEASURED,
    )


def sample_polar(
    image: np.ndarray,
    centre: CentreInformation,
    configuration: ExperimentalConfiguration | None = None,
) -> PolarSamples:
    """Sample image intensities along rays around a detected centre."""

    configuration = configuration or ExperimentalConfiguration()
    if (
        centre.status is not CentreStatus.DETECTED
        or centre.x_px is None
        or centre.y_px is None
    ):
        raise ValueError("polar sampling requires a detected centre")
    gray = grayscale_u8(image)
    maximum_radius = min(gray.shape) * configuration.polar_max_radius_fraction
    bright_radii = (
        centre.diagnostics.supporting_bright_ring_radii_px if centre.diagnostics else []
    )
    pattern_radius = (
        centre.diagnostics.ring_pattern_radius_px if centre.diagnostics else None
    )
    if pattern_radius is not None:
        maximum_radius = min(
            maximum_radius, pattern_radius + configuration.candidate_min_spacing_px
        )
    elif bright_radii:
        maximum_radius = min(
            maximum_radius,
            max(bright_radii) + configuration.candidate_min_spacing_px,
        )
    if maximum_radius < configuration.polar_min_radius_px:
        raise ValueError("polar minimum radius exceeds the available radius range")
    radial_step = configuration.polar_radial_step_px
    enhance_close_rings = (
        configuration.polar_enhance_close_rings
        and len(bright_radii) >= 2
        and np.min(np.diff(sorted(bright_radii)))
        < 2 * configuration.candidate_min_spacing_px
    )
    if enhance_close_rings:
        radial_step = min(radial_step, 0.5)
    stop_radius = maximum_radius + radial_step
    # remap requires fewer than SHRT_MAX (32767) columns. Check before creating
    # radii or angle-by-radius maps; extremely small steps can exhaust memory.
    if stop_radius - configuration.polar_min_radius_px > 32766 * radial_step:
        raise ValueError("polar radial samples exceed the supported OpenCV limit")
    radii = np.arange(
        configuration.polar_min_radius_px,
        stop_radius,
        radial_step,
        dtype=np.float32,
    )
    # Floating-point rounding can add one sample or erase a tiny radius span.
    # Validate the bounded allocation before creating the much larger maps.
    if not 0 < len(radii) < 32767:
        raise ValueError("polar radial samples exceed the supported OpenCV limit")
    if np.any(np.diff(radii) <= 0):
        raise ValueError("polar radial samples cannot represent the configured step")
    angles = np.linspace(
        0.0,
        360.0,
        configuration.polar_angle_samples,
        endpoint=False,
        dtype=np.float32,
    )
    radians = np.deg2rad(angles)
    map_x = centre.x_px + np.cos(radians)[:, None] * radii[None, :]
    map_y = centre.y_px + np.sin(radians)[:, None] * radii[None, :]
    valid = (
        (map_x >= 0)
        & (map_x <= gray.shape[1] - 1)
        & (map_y >= 0)
        & (map_y <= gray.shape[0] - 1)
    )
    if enhance_close_rings:
        # Redistribute local grayscale contrast before extracting faint ridges.
        gray = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    values = cv2.remap(
        _ring_evidence(gray, configuration),
        map_x.astype(np.float32),
        map_y.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return PolarSamples(values=values, angles_deg=angles, radii_px=radii, valid=valid)


def detect_ring_candidates(
    polar: PolarSamples,
    configuration: ExperimentalConfiguration | None = None,
) -> RingCandidates:
    """Find local bright radial peaks and preserve empty/missing angular rows."""

    configuration = configuration or ExperimentalConfiguration()
    if len(polar.radii_px) < 3 or not len(polar.values):
        return RingCandidates(
            angles_deg=[float(angle) for angle in polar.angles_deg],
            radii_by_angle_px=[[] for _ in polar.values],
        )
    radial_step = float(polar.radii_px[1] - polar.radii_px[0])
    smoothing_width = max(
        3, round(configuration.candidate_min_spacing_px / radial_step)
    )
    if smoothing_width % 2 == 0:
        smoothing_width += 1
    prominence_window = max(
        1, round(configuration.candidate_prominence_window_px / radial_step)
    )
    # Average adjacent rays around the seam, but require independent
    # evidence on the current ray so a missing sector stays missing.
    values = polar.values.astype(np.float32)
    arc_step = polar.radii_px * (2 * np.pi / len(values))
    nearby = arc_step <= configuration.candidate_min_spacing_px / 2
    neighbours_valid = np.roll(polar.valid, 1, axis=0) & np.roll(
        polar.valid, -1, axis=0
    )
    angular = np.where(
        nearby & neighbours_valid,
        (np.roll(values, 1, axis=0) + 2 * values + np.roll(values, -1, axis=0)) / 4,
        values,
    )
    candidates: list[list[float]] = []
    for angle_index, profile in enumerate(angular):
        smoothed = cv2.GaussianBlur(
            profile.reshape(1, -1),
            (smoothing_width, 1),
            0,
        )[0]
        valid = polar.valid[angle_index]
        peaks: list[tuple[float, float]] = []
        for index in range(1, len(smoothed) - 1):
            value = float(smoothed[index])
            if (
                not valid[index]
                or values[angle_index, index] < configuration.candidate_min_intensity
                or value < configuration.candidate_min_intensity
                or value < smoothed[index - 1]
                or value < smoothed[index + 1]
            ):
                continue
            left_start = max(0, index - prominence_window)
            right_end = min(len(smoothed), index + prominence_window + 1)
            left_min = float(np.min(smoothed[left_start:index]))
            right_min = float(np.min(smoothed[index + 1 : right_end]))
            prominence = value - max(left_min, right_min)
            raw = values[angle_index]
            raw_prominence = raw[index] - max(
                raw[left_start:index].min(), raw[index + 1 : right_end].min()
            )
            if (
                min(prominence, raw_prominence)
                >= configuration.candidate_min_prominence
            ):
                # A parabola through the peak and its neighbours locates the
                # ridge between samples; the offset is bounded to +/-0.5.
                before, after = float(smoothed[index - 1]), float(smoothed[index + 1])
                curvature = before - 2.0 * value + after
                offset = 0.0 if curvature >= 0 else 0.5 * (before - after) / curvature
                radius = float(polar.radii_px[index]) + offset * radial_step
                peaks.append((radius, value))
        selected: list[tuple[float, float]] = []
        for radius, value in sorted(peaks, key=lambda item: item[1], reverse=True):
            if all(
                abs(radius - other_radius) >= configuration.candidate_min_spacing_px
                for other_radius, _ in selected
            ):
                selected.append((radius, value))
        candidates.append(sorted(radius for radius, _ in selected))
    return RingCandidates(
        angles_deg=[float(angle) for angle in polar.angles_deg],
        radii_by_angle_px=candidates,
    )


@dataclass
class _MutableTrack:
    radii: list[float | None]
    last_index: int
    last_radius: float


def _monotone_matches(
    track_radii: list[float],
    candidate_radii: list[float],
    max_step: float,
    allowed_matches: set[tuple[int, int]] | None = None,
) -> list[tuple[int, int]]:
    """Minimum-cost order-preserving partial match between two radial rows."""

    rows, columns = len(track_radii), len(candidate_radii)
    skip_cost = 0.8
    costs = np.full((rows + 1, columns + 1), np.inf, dtype=np.float64)
    previous: dict[tuple[int, int], tuple[int, int]] = {}
    costs[0, 0] = 0.0
    for row in range(rows + 1):
        for column in range(columns + 1):
            current = costs[row, column]
            if not np.isfinite(current):
                continue
            options: list[tuple[int, int, float]] = []
            if row < rows:
                options.append((row + 1, column, skip_cost))
            if column < columns:
                options.append((row, column + 1, skip_cost))
            if row < rows and column < columns:
                difference = abs(track_radii[row] - candidate_radii[column])
                if difference <= max_step and (
                    allowed_matches is None or (row, column) in allowed_matches
                ):
                    options.append((row + 1, column + 1, 0.5 * difference / max_step))
            for next_row, next_column, step_cost in options:
                new_cost = current + step_cost
                if new_cost < costs[next_row, next_column]:
                    costs[next_row, next_column] = new_cost
                    previous[(next_row, next_column)] = (row, column)
    matches: list[tuple[int, int]] = []
    cursor = (rows, columns)
    while cursor != (0, 0):
        prior = previous.get(cursor)
        if prior is None:
            break
        row, column = prior
        if row < rows and column < columns and cursor == (row + 1, column + 1):
            if abs(track_radii[row] - candidate_radii[column]) <= max_step:
                matches.append((row, column))
        cursor = prior
    return list(reversed(matches))


def _merge_seam_fragments(
    tracks: list[_MutableTrack],
    sample_count: int,
    configuration: ExperimentalConfiguration,
    max_step: float,
) -> list[list[float | None]]:
    """Join compatible end/start fragments without crossing another ring."""

    if len(tracks) < 2:
        return [track.radii for track in tracks]
    first_indices = [
        next(index for index, radius in enumerate(track.radii) if radius is not None)
        for track in tracks
    ]
    first_radii = [
        float(track.radii[first_index])
        for track, first_index in zip(tracks, first_indices, strict=True)
    ]
    heads = sorted(
        (
            index
            for index, first in enumerate(first_indices)
            if first <= configuration.tracking_max_gap_samples
        ),
        key=lambda index: first_radii[index],
    )
    tails = sorted(
        (
            index
            for index, track in enumerate(tracks)
            if sample_count - track.last_index - 1
            <= configuration.tracking_max_gap_samples
        ),
        key=lambda index: tracks[index].last_radius,
    )
    anchors = set(heads).intersection(tails)
    allowed: set[tuple[int, int]] = set()
    for tail_position, tail_index in enumerate(tails):
        tail = tracks[tail_index]
        for head_position, head_index in enumerate(heads):
            head = tracks[head_index]
            gap = sample_count - tail.last_index - 1 + first_indices[head_index]
            if (
                tail_index == head_index
                or gap > configuration.tracking_max_gap_samples
                or abs(tail.last_radius - first_radii[head_index]) > max_step
                or any(
                    left is not None and right is not None
                    for left, right in zip(tail.radii, head.radii, strict=True)
                )
            ):
                continue
            if any(
                (tail.last_radius - tracks[anchor].last_radius)
                * (first_radii[head_index] - first_radii[anchor])
                <= 0
                for anchor in anchors - {tail_index, head_index}
            ):
                continue
            allowed.add((tail_position, head_position))
    matches = _monotone_matches(
        [tracks[index].last_radius for index in tails],
        [first_radii[index] for index in heads],
        max_step,
        allowed_matches=allowed,
    )
    parents = list(range(len(tracks)))
    merged = [track.radii for track in tracks]

    def root(index: int) -> int:
        while parents[index] != index:
            index = parents[index]
        return index

    for tail_position, head_position in matches:
        tail_root = root(tails[tail_position])
        head_root = root(heads[head_position])
        if tail_root == head_root or any(
            left is not None and right is not None
            for left, right in zip(merged[tail_root], merged[head_root], strict=True)
        ):
            continue
        merged[tail_root] = [
            left if left is not None else right
            for left, right in zip(merged[tail_root], merged[head_root], strict=True)
        ]
        parents[head_root] = tail_root
    return [radii for index, radii in enumerate(merged) if parents[index] == index]


def _ring_track_model(radii: list[float | None], index: int) -> RingTrack:
    observed = [radius for radius in radii if radius is not None]
    valid = [radius is not None for radius in radii]
    if not observed:
        raise ValueError("a ring track must contain at least one observation")
    centre_asymmetries: list[float] = []
    sample_count = len(radii)
    half = sample_count // 2
    for angle_index in range(half):
        opposite_index = angle_index + half
        first, opposite = radii[angle_index], radii[opposite_index]
        if first is not None and opposite is not None:
            centre_asymmetries.append(abs(first - opposite))
    return RingTrack(
        ordered_index=index,
        mean_radius_px=float(np.mean(observed)),
        radius_range_px=float(max(observed) - min(observed)),
        radius_asymmetry_px=(
            float(np.mean(centre_asymmetries)) if centre_asymmetries else None
        ),
        coverage_fraction=float(np.mean(valid)),
        radii_px=radii,
        validity_mask=valid,
    )


def _missing_sector_count(
    candidates: RingCandidates,
    sector_count: int,
    minimum_detection_fraction: float,
) -> int:
    sample_count = len(candidates.radii_by_angle_px)
    missing = 0
    for sector in range(sector_count):
        start = round(sector * sample_count / sector_count)
        end = round((sector + 1) * sample_count / sector_count)
        rows = candidates.radii_by_angle_px[start:end]
        fraction = sum(bool(row) for row in rows) / max(1, len(rows))
        if fraction < minimum_detection_fraction:
            missing += 1
    return missing


def _predicted_radius(
    tracks: list[_MutableTrack],
    index: int,
    active: list[int],
    angle_index: int,
) -> float:
    """Expected radius of a track resuming after missed angles.

    An off-axis reflection shifts neighbouring rings together, so across an
    occlusion the radius change of the two nearest rings that stayed visible
    predicts this ring better than its stale last radius. Without visible
    neighbours the last radius is kept. No observation is created; the
    prediction only decides which candidate may continue the track.
    """

    track = tracks[index]
    if track.last_index >= angle_index - 1:
        return track.last_radius
    references = [
        tracks[other]
        for other in active
        if other != index
        and tracks[other].last_index == angle_index - 1
        and tracks[other].radii[track.last_index] is not None
    ]
    if not references:
        return track.last_radius
    references.sort(
        key=lambda other: abs(other.radii[track.last_index] - track.last_radius)
    )
    shifts = [
        other.last_radius - other.radii[track.last_index] for other in references[:2]
    ]
    return track.last_radius + float(np.mean(shifts))


def _split_unclosed_track(
    radii: list[float | None],
    tracks: list[list[float | None]],
    max_step: float,
    configuration: ExperimentalConfiguration,
) -> list[list[float | None]]:
    """Check that a track closes across the 0/360 seam like a ring must.

    The seam obeys the same step limit as any other angle, after allowing
    for the motion of the two nearest rings that move continuously across the
    seam (an eccentric pattern moves every ring across an occluded seam). A track
    that does not close has changed ring. If one step holds most of the
    mismatch, that step is the switch and the track is split there;
    otherwise the identity drifted gradually and no part of the track can
    be attributed to one ring, so it is discarded. Without a reference across
    a wide seam gap closure cannot be checked and the track is kept.
    """

    observed = [
        (index, radius) for index, radius in enumerate(radii) if radius is not None
    ]
    if len(observed) < 2:
        return [radii]
    (first_index, first_radius), (last_index, last_radius) = observed[0], observed[-1]
    seam_gap = first_index + len(radii) - last_index - 1
    if seam_gap > configuration.tracking_max_gap_samples:
        return [radii]
    # A neighbour describes ring motion across the seam only if it is observed
    # at every sample there and moves within the step limit; one that jumps
    # (has itself changed ring at the seam) would make a closed ring look open.
    seam_indices = [*range(last_index, len(radii)), *range(first_index + 1)]
    references = [
        other
        for other in tracks
        if other is not radii
        and all(other[index] is not None for index in seam_indices)
        and all(
            abs(other[after] - other[before]) <= max_step
            for before, after in itertools.pairwise(seam_indices)
        )
    ]
    if references:
        references.sort(key=lambda other: abs(other[last_index] - last_radius))
        motion = float(
            np.mean(
                [other[first_index] - other[last_index] for other in references[:2]]
            )
        )
    elif seam_gap == 0:
        motion = 0.0
    else:
        return [radii]
    mismatch = first_radius - last_radius - motion
    if abs(mismatch) <= max_step:
        return [radii]
    steps = [
        observed[item + 1][1] - observed[item][1] for item in range(len(observed) - 1)
    ]
    position = int(np.argmax(np.abs(steps)))
    # The track's net change over its observed span equals -(mismatch+motion);
    # a switch is one step carrying at least half of the unexplained change.
    if abs(steps[position]) < 0.5 * abs(mismatch):
        return []
    split = observed[position][0]
    return [
        [radius if index <= split else None for index, radius in enumerate(radii)],
        [radius if index > split else None for index, radius in enumerate(radii)],
    ]


def _tracking_step_limit(
    candidates: RingCandidates, configuration: ExperimentalConfiguration
) -> float:
    """Largest radial step a track may take between matched observations.

    A step close to half the ring period makes a neighbouring ring as good a
    match as the true one, so tracks switch rings at compression artefacts
    and occlusions. The limit is the configured step capped by a fraction of
    the median adjacent-candidate spacing; candidates closer than the
    configured minimum spacing cannot exist, so that bounds the estimate.
    """

    spacings = [
        difference
        for row in candidates.radii_by_angle_px
        for difference in np.diff(sorted(row))
    ]
    if not spacings:
        return configuration.tracking_max_radius_step_px
    spacing = max(float(np.median(spacings)), configuration.candidate_min_spacing_px)
    return min(
        configuration.tracking_max_radius_step_px,
        configuration.tracking_max_step_spacing_fraction * spacing,
    )


def _noncrossing_tracks(
    tracks: list[list[float | None]],
) -> list[list[float | None]]:
    """Prefer longer observations when two tracks reverse radial order."""
    kept: list[list[float | None]] = []
    accepted: list[np.ndarray] = []
    for track in sorted(tracks, key=lambda row: row.count(None)):
        radii = np.asarray(track, dtype=float)
        # NaNs compare false in both directions. Only shared angles vote.
        if any(np.any(radii < other) and np.any(radii > other) for other in accepted):
            continue
        accepted.append(radii)
        kept.append(track)
    return kept


def track_ring_candidates(
    candidates: RingCandidates,
    configuration: ExperimentalConfiguration | None = None,
) -> RingTrackingInformation:
    """Match peaks in radial order while leaving every missed angle as null."""

    configuration = configuration or ExperimentalConfiguration()
    sample_count = len(candidates.angles_deg)
    if sample_count == 0 or len(candidates.radii_by_angle_px) != sample_count:
        return RingTrackingInformation(
            status=RingTrackingStatus.FAILED,
            experimental=True,
            failure_reasons=[ReasonCode.RING_CANDIDATES_NOT_FOUND],
        )
    max_step = _tracking_step_limit(candidates, configuration)
    mutable_tracks: list[_MutableTrack] = []
    for angle_index, row in enumerate(candidates.radii_by_angle_px):
        active = [
            index
            for index, track in enumerate(mutable_tracks)
            if angle_index - track.last_index - 1
            <= configuration.tracking_max_gap_samples
        ]
        predicted = {
            index: _predicted_radius(mutable_tracks, index, active, angle_index)
            for index in active
        }
        active.sort(key=predicted.__getitem__)
        active_radii = [predicted[index] for index in active]
        candidate_radii = sorted(row)
        matches = _monotone_matches(active_radii, candidate_radii, max_step)
        matched_candidates: set[int] = set()
        for track_position, candidate_position in matches:
            track = mutable_tracks[active[track_position]]
            radius = candidate_radii[candidate_position]
            track.radii[angle_index] = radius
            track.last_index = angle_index
            track.last_radius = radius
            matched_candidates.add(candidate_position)
        for candidate_position, radius in enumerate(candidate_radii):
            if candidate_position in matched_candidates:
                continue
            radii: list[float | None] = [None] * sample_count
            radii[angle_index] = radius
            mutable_tracks.append(
                _MutableTrack(radii=radii, last_index=angle_index, last_radius=radius)
            )

    merged_tracks = _merge_seam_fragments(
        mutable_tracks, sample_count, configuration, max_step
    )
    tracks = [
        radii
        for track in merged_tracks
        for radii in _split_unclosed_track(
            track, merged_tracks, max_step, configuration
        )
        if sum(radius is not None for radius in radii)
        >= max(
            configuration.tracking_min_observations,
            int(np.ceil(sample_count * configuration.tracking_min_coverage_fraction)),
        )
    ]
    ring_models = sorted(
        (_ring_track_model(radii, 1) for radii in _noncrossing_tracks(tracks)),
        key=lambda ring: ring.mean_radius_px,
    )
    ring_models = [
        ring.model_copy(update={"ordered_index": index})
        for index, ring in enumerate(ring_models, start=1)
    ]
    angle_coverage = float(
        sum(bool(row) for row in candidates.radii_by_angle_px) / sample_count
    )
    sector_count = configuration.quality_sector_count
    missing_sectors = _missing_sector_count(
        candidates,
        sector_count,
        configuration.sector_min_detection_fraction,
    )
    enough_rings = (
        len(ring_models) >= configuration.tracking_min_ring_count_for_features
    )
    enough_coverage = angle_coverage >= configuration.tracking_min_coverage_fraction
    failure_reasons: list[ReasonCode] = []
    if not any(candidates.radii_by_angle_px):
        failure_reasons.append(ReasonCode.RING_CANDIDATES_NOT_FOUND)
    if not enough_rings or not enough_coverage:
        failure_reasons.append(ReasonCode.RING_TRACKING_INSUFFICIENT)
    return RingTrackingInformation(
        status=(
            RingTrackingStatus.TRACKED
            if not failure_reasons
            else RingTrackingStatus.FAILED
        ),
        experimental=True,
        tracked_ring_count=len(ring_models) or None,
        angle_samples_deg=candidates.angles_deg,
        candidate_radii_by_angle_px=candidates.radii_by_angle_px,
        rings=ring_models,
        angular_coverage_fraction=angle_coverage,
        missing_sector_count=missing_sectors,
        sector_count=sector_count,
        failure_reasons=failure_reasons,
        validity=MeasurementValidity.MEASURED,
    )


def extract_geometric_features(
    tracking: RingTrackingInformation,
) -> FeatureMeasurements:
    """Return descriptive pixel-space geometry; no physical units are inferred."""

    if tracking.status is not RingTrackingStatus.TRACKED or not tracking.rings:
        return FeatureMeasurements()
    spacings = [
        right.mean_radius_px - left.mean_radius_px
        for left, right in zip(tracking.rings, tracking.rings[1:], strict=False)
    ]
    asymmetries = [
        ring.radius_asymmetry_px
        for ring in tracking.rings
        if ring.radius_asymmetry_px is not None
    ]
    return FeatureMeasurements(
        status=FeatureStatus.EXTRACTED,
        experimental=True,
        measurement_unit="px",
        mean_ring_spacing_px=float(np.mean(spacings)) if spacings else None,
        ring_spacing_stddev_px=float(np.std(spacings)) if spacings else None,
        mean_radial_asymmetry_px=float(np.mean(asymmetries)) if asymmetries else None,
        angular_coverage_fraction=tracking.angular_coverage_fraction,
        missing_sector_count=tracking.missing_sector_count,
        validity=MeasurementValidity.MEASURED,
    )


def _encode_png(image: np.ndarray) -> bytes:
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise ValueError("could not encode experimental overlay")
    return encoded.tobytes()


def render_experimental_artifacts(
    image: np.ndarray,
    centre: CentreInformation,
    polar: PolarSamples | None,
    candidates: RingCandidates | None,
    tracking: RingTrackingInformation,
) -> ExperimentalArtifacts:
    """Render display-only overlays from analysis outputs and the source image."""

    if image.ndim == 2:
        base = cv2.cvtColor(grayscale_u8(image), cv2.COLOR_GRAY2BGR)
    else:
        base = np.ascontiguousarray(image[:, :, :3]).copy()
        if base.dtype == np.uint16:
            base = (base / 257.0).round().astype(np.uint8)
    centre_view = base.copy()
    ring_view = base.copy()
    if (
        centre.status is CentreStatus.DETECTED
        and centre.x_px is not None
        and centre.y_px is not None
    ):
        point = (round(centre.x_px), round(centre.y_px))
        cv2.drawMarker(
            centre_view,
            point,
            (0, 255, 255),
            markerType=cv2.MARKER_CROSS,
            markerSize=22,
            thickness=2,
        )
        cv2.circle(centre_view, point, 8, (0, 255, 255), 2, cv2.LINE_AA)
        cv2.drawMarker(
            ring_view,
            point,
            (0, 255, 255),
            markerType=cv2.MARKER_CROSS,
            markerSize=18,
            thickness=2,
        )
    if candidates is not None and centre.x_px is not None and centre.y_px is not None:
        for angle, radii in zip(
            candidates.angles_deg, candidates.radii_by_angle_px, strict=True
        ):
            radians = np.deg2rad(angle)
            for radius in radii:
                x = round(centre.x_px + radius * np.cos(radians))
                y = round(centre.y_px + radius * np.sin(radians))
                if 0 <= x < ring_view.shape[1] and 0 <= y < ring_view.shape[0]:
                    cv2.circle(ring_view, (x, y), 1, (255, 100, 0), -1)
    line_shift = 4
    line_scale = 1 << line_shift
    for ring_number, ring in enumerate(tracking.rings):
        color = (
            int((53 * (ring_number + 1)) % 255),
            int((137 * (ring_number + 2)) % 255),
            int((211 * (ring_number + 3)) % 255),
        )
        coordinates: list[tuple[int, int] | None] = []
        if centre.x_px is not None and centre.y_px is not None:
            for angle, radius in zip(
                tracking.angle_samples_deg or [], ring.radii_px, strict=True
            ):
                if radius is None:
                    coordinates.append(None)
                    continue
                radians = np.deg2rad(angle)
                coordinates.append(
                    (
                        round(line_scale * (centre.x_px + radius * np.cos(radians))),
                        round(line_scale * (centre.y_px + radius * np.sin(radians))),
                    )
                )
        for index, point in enumerate(coordinates):
            next_index = (index + 1) % len(coordinates) if coordinates else 0
            next_point = coordinates[next_index] if coordinates else None
            if point is not None and next_point is not None:
                cv2.line(
                    ring_view, point, next_point, color, 1, cv2.LINE_AA, line_shift
                )
    polar_view = (
        np.zeros((64, 64), dtype=np.uint8)
        if polar is None
        else cv2.normalize(polar.values, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    )
    if polar is not None and tracking.rings:
        polar_view = cv2.cvtColor(polar_view, cv2.COLOR_GRAY2BGR)
        for ring in tracking.rings:
            for angle_index, radius in enumerate(ring.radii_px):
                if radius is None:
                    continue
                radial_step = float(polar.radii_px[1] - polar.radii_px[0])
                radial_index = round((radius - float(polar.radii_px[0])) / radial_step)
                if 0 <= radial_index < polar_view.shape[1]:
                    cv2.circle(
                        polar_view, (radial_index, angle_index), 1, (0, 255, 0), -1
                    )
    elif polar is not None:
        polar_view = cv2.cvtColor(polar_view, cv2.COLOR_GRAY2BGR)
    return ExperimentalArtifacts(
        centre_overlay_png=_encode_png(centre_view),
        ring_candidate_overlay_png=_encode_png(ring_view),
        polar_view_png=_encode_png(polar_view),
    )
