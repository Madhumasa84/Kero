"""Synthetic regressions for failure modes seen on real webcam captures.

Each case reproduces, without patient data, a failure observed while
evaluating experimental-v1.3.0 on real eye photographs (see
docs/experimental_pipeline.md). They are engineering regressions, not
validation against ground truth.
"""

import cv2
import numpy as np
import pytest

from corneal_screening.contracts import (
    CentreStatus,
    ExperimentalConfiguration,
    RingTrackingStatus,
)
from corneal_screening.image_processing import (
    detect_ring_candidates,
    estimate_centre,
    sample_polar,
    track_ring_candidates,
)
from corneal_screening.image_processing.experimental import (
    PolarSamples,
    RingCandidates,
)


def _off_axis_rings(background=60, ring=230):
    """Concentric inner rings whose outer rings drift sideways (off-axis gaze).

    The six inner rings share the keratoscope axis; ring k > 5 is centred
    ``4 * (k - 5)`` px to the right, as an off-axis reflection compresses the
    outer rings on one side. Polar sampling needs the inner (axis) centre.
    """

    image = np.full((360, 460), background, dtype=np.uint8)
    inner = (200.0, 180.0)
    cv2.circle(image, (200, 180), 5, 10, -1, cv2.LINE_AA)
    radii = [12 + 9 * k for k in range(12)]
    for k, radius in enumerate(radii):
        offset = 4.0 * max(0, k - 5)
        centre = (round((inner[0] + offset) * 16), round(inner[1] * 16))
        cv2.circle(image, centre, radius * 16, ring, 3, cv2.LINE_AA, shift=4)
    return image, inner, radii


def test_off_axis_capture_is_centred_on_the_innermost_rings():
    image, inner, radii = _off_axis_rings()

    centre = estimate_centre(image)

    assert centre.status is CentreStatus.DETECTED
    # The coarse vote favours the outer ring family, to the right.
    assert np.hypot(centre.x_px - inner[0], centre.y_px - inner[1]) <= 1.5
    tracking = track_ring_candidates(
        detect_ring_candidates(sample_polar(image, centre))
    )
    assert tracking.status is RingTrackingStatus.TRACKED
    # The six concentric rings are tracked as closed circles about the axis.
    inner_rings = [ring for ring in tracking.rings if ring.mean_radius_px < 62]
    np.testing.assert_allclose(
        [ring.mean_radius_px for ring in inner_rings], radii[:6], atol=0.5
    )
    assert all(ring.radius_range_px <= 1.5 for ring in inner_rings)
    assert all(ring.coverage_fraction >= 0.9 for ring in inner_rings)


def test_eyelash_texture_does_not_yield_a_ring_centre():
    rng = np.random.default_rng(7)
    image = np.full((400, 400, 3), (150, 170, 205), dtype=np.uint8)
    # Dark, curved lashes fanning from a lid margin over bright skin: the
    # bright gaps between lashes previously satisfied the bright-ring check.
    for _ in range(160):
        base = np.array([rng.uniform(40, 360), rng.uniform(300, 330)])
        angle = rng.uniform(-2.4, -0.7)
        length = rng.uniform(80, 200)
        bend = rng.uniform(-0.004, 0.004)
        points = [
            base + t * np.array([np.cos(angle + bend * t), np.sin(angle + bend * t)])
            for t in np.linspace(0, length, 30)
        ]
        cv2.polylines(
            image,
            [np.round(points).astype(np.int32)],
            False,
            (25, 25, 30),
            int(rng.integers(1, 3)),
            cv2.LINE_AA,
        )

    centre = estimate_centre(image)

    assert centre.status is CentreStatus.NOT_DETECTED
    assert centre.x_px is None and centre.y_px is None


def test_low_contrast_rings_are_supported_relative_to_their_own_contrast():
    image = np.full((300, 300), 90, dtype=np.uint8)
    for radius in range(14, 110, 9):
        cv2.circle(image, (150, 150), radius, 140, 3, cv2.LINE_AA)
    # Defocus: the ridges stay well below the absolute evidence floor of 70.
    image = cv2.GaussianBlur(image, (0, 0), 1.5)

    centre = estimate_centre(image)

    assert centre.status is CentreStatus.DETECTED
    assert np.hypot(centre.x_px - 150, centre.y_px - 150) <= 1.0
    assert len(centre.diagnostics.supporting_bright_ring_radii_px) >= 5


def _eccentric_candidates(gap: slice, amplitude: float = 10.0):
    angles = np.arange(360.0)
    rows = []
    for angle in angles:
        shift = amplitude * np.sin(np.deg2rad(angle))
        row = [30 + 8 * k + shift for k in range(5)]
        if gap.start <= angle < gap.stop:
            del row[2]
        rows.append(row)
    return RingCandidates(angles_deg=list(angles), radii_by_angle_px=rows)


def test_tracking_bridges_occlusion_with_neighbouring_ring_motion():
    # Ring 3 is hidden for 50 degrees while all rings move about 7.7 px, more
    # than the spacing-relative step limit (0.4 x 8 = 3.2 px).
    candidates = _eccentric_candidates(slice(0, 50))

    tracking = track_ring_candidates(candidates)

    assert tracking.status is RingTrackingStatus.TRACKED
    assert tracking.tracked_ring_count == 5
    occluded = tracking.rings[2]
    assert occluded.coverage_fraction == pytest.approx(310 / 360)
    assert all(value is None for value in occluded.radii_px[:50])
    expected = 46 + 10 * np.sin(np.deg2rad(np.arange(50, 360)))
    np.testing.assert_allclose(occluded.radii_px[50:], expected, atol=1e-6)


def test_tracking_step_is_limited_by_ring_spacing():
    # Rings 6 px apart: the configured 5 px step would let a track jump to a
    # neighbour after a 2.5 px compression artefact; 0.4 x spacing does not.
    rows = []
    for angle in range(360):
        row = [30.0, 36.0, 42.0, 48.0]
        if 100 <= angle < 140:
            row = [30.0, 39.0, 48.0]  # ring 2 missing, ring 3 shifted halfway
        rows.append(row)
    candidates = RingCandidates(
        angles_deg=[float(angle) for angle in range(360)], radii_by_angle_px=rows
    )

    tracking = track_ring_candidates(candidates)

    for ring in tracking.rings:
        observed = [radius for radius in ring.radii_px if radius is not None]
        assert max(observed) - min(observed) <= 0.4 * 6.0


def test_spiral_track_is_not_reported_as_a_closed_ring():
    # A track drifting by a full ring spacing over one turn has changed ring.
    angles = np.arange(360.0)
    rows = [[40.0 + 9.0 * angle / 360.0] for angle in angles]
    candidates = RingCandidates(angles_deg=list(angles), radii_by_angle_px=rows)
    configuration = ExperimentalConfiguration()

    tracking = track_ring_candidates(candidates, configuration)

    for ring in tracking.rings:
        first = next(value for value in ring.radii_px if value is not None)
        last = next(value for value in reversed(ring.radii_px) if value is not None)
        assert abs(first - last) <= configuration.tracking_max_radius_step_px


def test_ring_switch_is_split_without_discarding_its_neighbour():
    # The inner track steps outward twice (a switch onto the next ring), so it
    # cannot close; the constant outer ring must not inherit that seam jump.
    rows = []
    for angle in range(360):
        inner = 40.0 if angle < 120 else 43.0 if angle < 240 else 46.0
        rows.append([inner, 56.0])
    candidates = RingCandidates(
        angles_deg=[float(angle) for angle in range(360)], radii_by_angle_px=rows
    )

    tracking = track_ring_candidates(candidates)

    outer = [ring for ring in tracking.rings if ring.mean_radius_px > 50]
    assert len(outer) == 1
    assert outer[0].coverage_fraction == 1.0
    inner = [ring for ring in tracking.rings if ring.mean_radius_px < 50]
    # Split at the first switch; the 120-sample piece is below minimum coverage.
    assert len(inner) == 1
    assert inner[0].radii_px[:120] == [None] * 120
    assert inner[0].radii_px[120] == 43.0


def test_polar_bound_falls_back_to_supporting_rings_without_pattern_radius():
    image = np.full((300, 300), 40, dtype=np.uint8)
    for radius in range(14, 110, 9):
        cv2.circle(image, (150, 150), radius, 230, 3, cv2.LINE_AA)
    configuration = ExperimentalConfiguration()
    centre = estimate_centre(image, configuration)
    assert centre.status is CentreStatus.DETECTED
    # Diagnostics serialized before experimental-v1.4.0 have no pattern radius.
    legacy = centre.model_copy(
        update={
            "diagnostics": centre.diagnostics.model_copy(
                update={"ring_pattern_radius_px": None}
            )
        }
    )

    polar = sample_polar(image, legacy, configuration)

    expected = (
        max(centre.diagnostics.supporting_bright_ring_radii_px)
        + configuration.candidate_min_spacing_px
    )
    assert polar.radii_px[-1] <= expected + configuration.polar_radial_step_px
    assert polar.radii_px[-1] >= expected - configuration.polar_radial_step_px


@pytest.mark.parametrize(
    "field, value",
    [
        ("centre_min_ring_coherence", 1.2),
        ("centre_refine_inner_fraction", 0.0),
        ("centre_refine_search_fraction", 2.5),
        ("tracking_max_step_spacing_fraction", 1.5),
    ],
)
def test_new_configuration_fields_are_bounded(field, value):
    with pytest.raises(ValueError):
        ExperimentalConfiguration(**{field: value})


def test_ring_peaks_are_located_between_radial_samples():
    radii = np.arange(0, 81, 1.0, dtype=np.float32)
    profile = 100 * np.exp(-0.5 * ((radii - 40.3) / 2.5) ** 2)
    polar = PolarSamples(
        values=profile[None, :].astype(np.float32),
        angles_deg=np.array([0.0], dtype=np.float32),
        radii_px=radii,
        valid=np.ones((1, len(radii)), dtype=bool),
    )

    candidates = detect_ring_candidates(polar)

    assert len(candidates.radii_by_angle_px[0]) == 1
    assert candidates.radii_by_angle_px[0][0] == pytest.approx(40.3, abs=0.1)
