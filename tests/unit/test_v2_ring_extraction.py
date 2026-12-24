"""Centre-independent v2 ring extraction with the classical ridge detector.

These are implementation checks on synthetic renderings with known geometry.
They do not establish accuracy on real photographs.
"""

import cv2
import numpy as np
import pytest

from corneal_screening.ring_extraction.evaluation import crossing_count, score_tracks
from corneal_screening.ring_extraction.extractor import extract_rings
from corneal_screening.ring_extraction.ridge import (
    _crossing_number,
    subpixel_ridge_points,
    thin,
    trace_chains,
)
from corneal_screening.ring_extraction.segmentation import (
    ModelUnavailableError,
    RingSegmentationModel,
)
from corneal_screening.ring_extraction.synthetic import generate_scene, split_seed


def _rings_image(
    size=(320, 320),
    centre=(160.3, 158.7),
    radii=(30, 42, 54, 66, 78, 90, 102),
    width=3.5,
    distortion=None,
    occlude=None,
):
    """Bright rings on a dark disk; ``distortion(theta, k)`` adds radius."""

    ss = 4
    canvas = np.zeros((size[0] * ss, size[1] * ss), np.float32)
    theta = np.linspace(0, 2 * np.pi, 1440, endpoint=False)
    truth = []
    for k, radius in enumerate(radii):
        r = radius + (distortion(theta, k) if distortion else 0.0)
        pts = np.stack(
            [centre[0] + r * np.cos(theta), centre[1] + r * np.sin(theta)], 1
        )
        truth.append(pts)
        cv2.polylines(
            canvas,
            [np.round((pts * ss + 1.5) * 16).astype(np.int32).reshape(-1, 1, 2)],
            True,
            1.0,
            int(width * ss),
            cv2.LINE_AA,
            4,
        )
    layer = cv2.resize(canvas, (size[1], size[0]), interpolation=cv2.INTER_AREA)
    image = 30 + 190 * np.clip(layer, 0, 1)
    image = cv2.GaussianBlur(image, (0, 0), 0.7)
    if occlude is not None:
        mask = np.zeros(size, np.uint8)
        cv2.ellipse(
            mask,
            (int(centre[0]), int(centre[1])),
            (400, 400),
            0,
            occlude[0],
            occlude[1],
            1,
            -1,
        )
        image[mask > 0] = 20
    return np.dstack([image] * 3).astype(np.uint8), truth


def test_subpixel_ridge_position_is_accurate_on_a_known_line():
    # A Gaussian ridge along x = 40.3 (pixel centres at integers).
    xs = np.arange(96, dtype=np.float32)
    profile = np.exp(-0.5 * ((xs - 40.3) / 1.2) ** 2)
    probability = np.tile(profile, (64, 1)).astype(np.float32)
    mask, sub_x, sub_y = subpixel_ridge_points(probability, 0.3, 0.5)
    found = sub_x[mask > 0]
    assert len(found) > 40
    assert np.median(np.abs(found - 40.3)) < 0.1


def test_crossing_number_ignores_staircase_corners_but_finds_junctions():
    line = np.zeros((9, 9), np.uint8)
    for i in range(8):
        line[i, i] = 1
        line[i, i + 1] = 1  # 8-connected staircase
    line = thin(line)
    assert (_crossing_number(line)[line > 0] >= 3).sum() == 0
    tee = np.zeros((9, 9), np.uint8)
    tee[4, :] = 1
    tee[4:, 4] = 1
    assert (_crossing_number(tee)[tee > 0] >= 3).sum() >= 1


def test_concentric_rings_are_tracked_without_a_centre_estimate():
    image, truth = _rings_image()
    output = extract_rings(image, "classical")
    extraction = output.extraction
    assert extraction.pattern_found
    assert len(extraction.rings) == len(truth)
    tracks = [ring.segments for ring in extraction.rings]
    assert crossing_count(tracks) == 0
    # Each track stays on one true ring (no neighbour confusion).
    for ring in extraction.rings:
        pts = ring.all_points
        radius = np.hypot(pts[:, 0] - 160.3, pts[:, 1] - 158.7)
        assert np.ptp(radius) < 2.0
    # Subpixel localisation versus the rendered centrelines.
    distances = []
    for ring in extraction.rings:
        pts = ring.all_points
        r = np.hypot(pts[:, 0] - 160.3, pts[:, 1] - 158.7)
        nearest = np.array([30, 42, 54, 66, 78, 90, 102])[
            np.argmin(np.abs(r[:, None] - np.array([30, 42, 54, 66, 78, 90, 102])), 1)
        ]
        distances.append(np.abs(r - nearest))
    assert np.median(np.concatenate(distances)) < 0.25


def test_irregular_non_concentric_rings_keep_their_shape():
    # Strong local bump plus progressive decentring; not a circle or ellipse.
    def distortion(theta, k):
        bump = 5.0 * np.exp(-0.5 * (np.angle(np.exp(1j * (theta - 1.0))) / 0.4) ** 2)
        return bump * (k + 1) / 7 + 1.2 * k * np.cos(theta)

    image, truth = _rings_image(distortion=distortion)
    extraction = extract_rings(image, "classical").extraction
    assert extraction.pattern_found
    tracks = [ring.segments for ring in extraction.rings]
    assert crossing_count(tracks) == 0
    all_truth = np.vstack(truth)
    errors = []
    for ring in extraction.rings:
        pts = ring.all_points[::5]
        d = np.min(np.linalg.norm(pts[:, None, :] - all_truth[None, ::3, :], axis=2), 1)
        errors.append(d)
    errors = np.concatenate(errors)
    # Within a third of a pixel of the true (irregular) centrelines.
    assert np.median(errors) < 0.35
    assert np.percentile(errors, 95) < 1.0


def test_occluded_sector_stays_missing_and_bridges_are_marked_inferred():
    image, _ = _rings_image(occlude=(20, 70))
    extraction = extract_rings(image, "classical").extraction
    assert extraction.pattern_found
    for ring in extraction.rings:
        pts = ring.all_points
        angle = np.degrees(np.arctan2(pts[:, 1] - 158.7, pts[:, 0] - 160.3)) % 360
        # No observed point is invented inside the occluded wedge.
        assert not np.any((angle > 24) & (angle < 66))
        for link in ring.links:
            assert link.gap_px > 0  # bridges are recorded, never as observations


def test_blank_noise_and_tiny_inputs_give_no_pattern():
    rng = np.random.default_rng(0)
    blank = np.full((200, 200, 3), 90, np.uint8)
    noise = rng.integers(0, 255, (200, 200, 3), dtype=np.uint8)
    assert not extract_rings(blank, "classical").extraction.pattern_found
    assert len(extract_rings(noise, "classical").extraction.rings) <= 2
    with pytest.raises(ValueError):
        extract_rings(np.zeros((8, 8, 3), np.uint8), "classical")


def test_translation_moves_every_output_point_by_the_same_offset():
    image, _ = _rings_image(size=(320, 320))
    shifted = np.full((360, 380, 3), 30, np.uint8)
    shifted[23:343, 41:361] = image
    base = extract_rings(image, "classical").extraction
    moved = extract_rings(shifted, "classical").extraction
    assert len(base.rings) == len(moved.rings)
    for a, b in zip(base.rings, moved.rings, strict=True):
        assert abs(a.mean_distance_from_core_px - b.mean_distance_from_core_px) < 0.05
    assert np.allclose(
        np.array(moved.core_xy) - np.array(base.core_xy), (41, 23), atol=0.05
    )


def test_trace_chains_returns_ordered_subpixel_points():
    image, _ = _rings_image(radii=(40,))
    probability = cv2.GaussianBlur(
        (image[:, :, 0] > 120).astype(np.float32), (0, 0), 1.0
    )
    mask, sx, sy = subpixel_ridge_points(probability, 0.3, 0.5)
    chains = trace_chains(mask, sx, sy, probability)
    longest = max(chains, key=lambda c: c.length_px)
    steps = np.hypot(*np.diff(longest.points_xy, axis=0).T)
    assert steps.max() < 2.0  # consecutive points are neighbours


def test_score_tracks_on_ground_truth_is_perfect_and_on_shifted_truth_is_not():
    scene = generate_scene(
        split_seed("validation", 5), "validation", (256, 256), force_pattern=True
    )
    truth_tracks = []
    for ring in scene.rings:
        index = np.flatnonzero(ring.visible)
        runs = np.split(index, np.flatnonzero(np.diff(index) > 1) + 1)
        lines = [ring.points_xy[run] for run in runs if len(run) > 5]
        if lines:
            truth_tracks.append(lines)
    perfect = score_tracks(truth_tracks, scene)
    assert perfect["precision"] > 0.97 and perfect["recall"] > 0.97
    assert perfect["identity_switches"] == 0
    shifted = [[line + np.array([3.0, 0.0]) for line in t] for t in truth_tracks]
    assert score_tracks(shifted, scene)["precision"] < perfect["precision"]
    assert score_tracks([], scene)["recall"] == 0.0


def test_missing_model_gives_a_clear_error(tmp_path):
    with pytest.raises(ModelUnavailableError, match="not found"):
        RingSegmentationModel.load(tmp_path / "absent.onnx")
    with pytest.raises(ValueError, match="needs a loaded"):
        extract_rings(np.zeros((64, 64, 3), np.uint8), "ai", None)


def test_tracks_on_a_scene_without_rings_are_false_positives():
    scene = generate_scene(
        split_seed("test", 1), "test", (128, 128), force_pattern=False
    )
    line = np.array([[10.0, 10.0], [60.0, 12.0], [100.0, 30.0]])
    scores = score_tracks([[line], [line + 20]], scene)
    assert scores["false_positive_tracks"] == 2
    assert scores["precision"] == 0.0 and scores["recall"] is None


# --- pattern selection on hand-built chains --------------------------------

from corneal_screening.ring_extraction.ridge import RidgeChain  # noqa: E402
from corneal_screening.ring_extraction.tracking import (  # noqa: E402
    TrackingParameters,
    _label_image,
    _neighbour_hits,
    _select_pattern,
    _spacing_regularity,
)


def _arc(centre, radius, start_deg, stop_deg):
    angles = np.radians(np.arange(start_deg, stop_deg, 180 / (np.pi * radius)))
    points = np.stack(
        [centre[0] + radius * np.cos(angles), centre[1] + radius * np.sin(angles)],
        axis=1,
    )
    return RidgeChain(
        points, np.full(len(points), 0.9, np.float32), np.zeros(len(points), np.float32)
    )


def _line(start, stop):
    count = int(np.hypot(stop[0] - start[0], stop[1] - start[1]))
    points = np.linspace(start, stop, count)
    return RidgeChain(
        points, np.full(len(points), 0.9, np.float32), np.zeros(len(points), np.float32)
    )


def _hits(chains, shape=(400, 400)):
    params = TrackingParameters()
    hits = _neighbour_hits(
        chains, _label_image(chains, shape), params.spacing_search_px
    )
    keep = (hits[:, 2] >= params.min_spacing_px) & (
        hits[:, 5] >= np.cos(np.radians(params.max_neighbour_angle_deg))
    )
    return hits[keep]


def test_spacing_regularity_accepts_a_slowly_changing_period_and_a_gap():
    centre = (200.0, 200.0)
    # Spacing grows from 7 to 13 px outwards and one ring (radius 113) is
    # missing: every distance is consistent with its own local period.
    radii = [40, 47, 55, 64, 74, 85, 97, 123, 137]
    chains = [_arc(centre, r, 200, 340) for r in radii]
    hits = _hits(chains)
    assert _spacing_regularity(hits, list(range(len(chains)))) >= 0.8


def test_a_chain_crossing_the_rings_is_not_a_neighbour():
    centre = (200.0, 200.0)
    chains = [_arc(centre, r, 200, 340) for r in (50, 60, 70, 80)]
    chains.append(_line((196.0, 105.0), (206.0, 170.0)))  # a lash across them
    hits = _hits(chains)
    lash = len(chains) - 1
    assert not np.any((hits[:, 0] == lash) | (hits[:, 1] == lash))


def test_a_pattern_split_by_a_ridge_free_band_is_selected_whole():
    centre = (200.0, 200.0)
    inner = [_arc(centre, r, 0, 300) for r in (20, 28, 36, 44)]
    outer = [_arc(centre, r, 0, 300) for r in (92, 100, 108, 116)]
    # Two large parallel arcs around the same region, like eyelid margins.
    lid = [_arc(centre, r, 200, 340) for r in (185, 193)]
    chains = inner + outer + lid
    hits = _hits(chains)
    period = float(np.median(hits[:, 2]))
    selected = set(_select_pattern(chains, hits, TrackingParameters(), period))
    assert set(range(8)) <= selected
    assert not selected & {8, 9}


# --- photometric helpers -----------------------------------------------------

from corneal_screening.ring_extraction.ridge import (  # noqa: E402
    to_gray_float,
    two_sided_contrast_fraction,
)


def test_grey_conversion_keeps_one_intensity_scale_for_every_dtype():
    base = np.linspace(0, 255, 64, dtype=np.float64).reshape(8, 8)
    for image in (
        base.astype(np.uint8),
        (base * 257).astype(np.uint16),
        base / 255.0,  # float in [0, 1]
        base.astype(np.float32),  # float already in [0, 255]
    ):
        grey = to_gray_float(image)
        assert grey.dtype == np.float32
        assert np.allclose(grey, base, atol=1.0)


def test_two_sided_contrast_accepts_a_bright_line_and_rejects_a_step_edge():
    rows = np.arange(80, dtype=np.float32)[:, None]
    line = np.broadcast_to(40 + 150 * np.exp(-((rows - 40) ** 2) / 4.0), (80, 80))
    step = np.broadcast_to(np.where(rows < 40, 40.0, 190.0), (80, 80))
    points = np.stack([np.arange(10, 70, dtype=float), np.full(60, 40.0)], axis=1)
    assert two_sided_contrast_fraction(np.ascontiguousarray(line), points) > 0.9
    assert two_sided_contrast_fraction(np.ascontiguousarray(step), points) < 0.1


def test_an_iris_like_step_edge_is_not_returned_as_a_ring():
    image = np.full((360, 360), 70, np.uint8)
    cv2.circle(image, (180, 180), 140, 150, -1, cv2.LINE_AA)  # bright disc edge
    rings, _ = _rings_image(
        size=(360, 360), centre=(180.4, 179.6), radii=(30, 42, 54, 66)
    )
    pattern = cv2.cvtColor(rings, cv2.COLOR_BGR2GRAY)
    image = np.maximum(image, pattern)
    extraction = extract_rings(np.dstack([image] * 3), "classical").extraction
    radii = [
        np.hypot(*(np.vstack(r.segments) - (180.4, 179.6)).T).mean()
        for r in extraction.rings
    ]
    assert len(radii) == 4
    assert max(radii) < 100
