import pytest

from corneal_screening.contracts import ExperimentalConfiguration, RingTrackingStatus
from corneal_screening.image_processing import (
    RingCandidates,
    extract_geometric_features,
    track_ring_candidates,
)


@pytest.mark.parametrize("missing_samples", [0, 1, 2])
def test_tracking_allows_exactly_the_configured_number_of_missing_samples(
    missing_samples,
):
    rows = [
        [20.0, 40.0] if index % (missing_samples + 1) == 0 else []
        for index in range(36)
    ]
    candidates = RingCandidates(list(range(0, 360, 10)), rows)
    configuration = ExperimentalConfiguration(
        tracking_max_gap_samples=missing_samples,
        tracking_min_observations=1,
        tracking_min_coverage_fraction=0.2,
    )

    tracking = track_ring_candidates(candidates, configuration)

    assert tracking.status is RingTrackingStatus.TRACKED
    assert tracking.tracked_ring_count == 2
    assert tracking.rings[0].radii_px == [row[0] if row else None for row in rows]
    assert tracking.rings[1].radii_px == [row[1] if row else None for row in rows]


def test_tracking_does_not_bridge_more_than_the_configured_missing_samples():
    candidates = RingCandidates(list(range(0, 360, 10)), [[20.0, 40.0], []] * 18)
    configuration = ExperimentalConfiguration(
        tracking_max_gap_samples=0,
        tracking_min_observations=1,
        tracking_min_coverage_fraction=0.2,
    )

    tracking = track_ring_candidates(candidates, configuration)

    assert tracking.status is RingTrackingStatus.FAILED
    assert not tracking.rings


def test_asymmetry_is_unavailable_without_opposite_angle_observations():
    candidates = RingCandidates(
        list(range(0, 360, 10)), [[20.0, 40.0]] * 17 + [[]] * 19
    )
    configuration = ExperimentalConfiguration(tracking_min_observations=1)

    tracking = track_ring_candidates(candidates, configuration)
    features = extract_geometric_features(tracking)

    assert tracking.status is RingTrackingStatus.TRACKED
    assert all(ring.radius_asymmetry_px is None for ring in tracking.rings)
    assert features.mean_radial_asymmetry_px is None
    assert features.mean_ring_spacing_px == 20.0


def test_feature_asymmetry_excludes_rings_without_opposite_observations():
    candidates = RingCandidates(
        list(range(0, 360, 10)),
        [[10.0, 30.0]] * 17 + [[30.0]] + [[34.0]] * 18,
    )
    configuration = ExperimentalConfiguration(tracking_min_observations=1)

    tracking = track_ring_candidates(candidates, configuration)
    features = extract_geometric_features(tracking)

    assert tracking.status is RingTrackingStatus.TRACKED
    assert features.mean_radial_asymmetry_px == 4.0


@pytest.mark.parametrize("arc_start", [90, 270])
@pytest.mark.parametrize("maximum_gap", [0, 60])
def test_visible_half_circle_tracks_are_invariant_to_crossing_the_angle_seam(
    arc_start, maximum_gap
):
    rows = [
        [20.0, 40.0] if (index - arc_start) % 360 < 180 else [] for index in range(360)
    ]
    candidates = RingCandidates(list(range(360)), rows)
    configuration = ExperimentalConfiguration(tracking_max_gap_samples=maximum_gap)

    tracking = track_ring_candidates(candidates, configuration)

    assert tracking.status is RingTrackingStatus.TRACKED
    assert tracking.tracked_ring_count == 2
    assert tracking.angle_samples_deg == list(range(360))
    assert tracking.candidate_radii_by_angle_px == rows
    for ring_position, ring in enumerate(tracking.rings):
        assert ring.radii_px == [row[ring_position] if row else None for row in rows]
        assert ring.coverage_fraction == 0.5


def test_occluded_ring_crossing_the_seam_merges_alongside_a_complete_ring():
    rows = [
        [20.0, 40.0] if index < 90 or index >= 270 else [40.0] for index in range(360)
    ]

    tracking = track_ring_candidates(RingCandidates(list(range(360)), rows))

    assert tracking.status is RingTrackingStatus.TRACKED
    assert tracking.tracked_ring_count == 2
    assert tracking.rings[0].radii_px == [
        20.0 if index < 90 or index >= 270 else None for index in range(360)
    ]
    assert tracking.rings[1].radii_px == [40.0] * 360


@pytest.mark.parametrize("maximum_gap, expected_ring_count", [(59, 0), (60, 1)])
def test_seam_merge_respects_the_missing_sample_gap_limit(
    maximum_gap, expected_ring_count
):
    rows = [[20.0] if index < 60 or 270 <= index < 300 else [] for index in range(360)]
    configuration = ExperimentalConfiguration(
        tracking_max_gap_samples=maximum_gap,
        tracking_min_observations=1,
        tracking_min_coverage_fraction=0.2,
        tracking_min_ring_count_for_features=1,
    )

    tracking = track_ring_candidates(
        RingCandidates(list(range(360)), rows), configuration
    )

    assert len(tracking.rings) == expected_ring_count
    if expected_ring_count:
        assert tracking.rings[0].radii_px == [row[0] if row else None for row in rows]


@pytest.mark.parametrize("tail_radius, expected_ring_count", [(25.0, 1), (26.0, 0)])
def test_seam_merge_respects_the_radius_step_limit(tail_radius, expected_ring_count):
    rows = [
        [20.0] if index < 60 else [tail_radius] if index >= 300 else []
        for index in range(360)
    ]
    configuration = ExperimentalConfiguration(
        tracking_min_observations=1,
        tracking_min_coverage_fraction=0.2,
        tracking_min_ring_count_for_features=1,
    )

    tracking = track_ring_candidates(
        RingCandidates(list(range(360)), rows), configuration
    )

    assert len(tracking.rings) == expected_ring_count
    if expected_ring_count:
        assert tracking.rings[0].radii_px == [row[0] if row else None for row in rows]


def test_default_tracking_keeps_nearby_rings_distinct_when_visibility_switches():
    rows = [[20.0] if index < 180 else [26.0] for index in range(360)]
    tracking = track_ring_candidates(RingCandidates(list(range(360)), rows))

    assert tracking.status is RingTrackingStatus.TRACKED
    assert [ring.radii_px for ring in tracking.rings] == [
        [20.0] * 180 + [None] * 180,
        [None] * 180 + [26.0] * 180,
    ]


def test_seam_merge_never_combines_tracks_with_overlapping_observations():
    rows = [
        ([20.0] if index < 200 else []) + ([22.0] if index >= 180 else [])
        for index in range(360)
    ]

    tracking = track_ring_candidates(RingCandidates(list(range(360)), rows))

    assert tracking.tracked_ring_count == 2
    assert tracking.rings[0].radii_px == [20.0] * 200 + [None] * 160
    assert tracking.rings[1].radii_px == [None] * 180 + [22.0] * 180


def test_seam_merge_cannot_cross_the_radial_order_of_a_complete_ring():
    rows = [
        [20.0, 40.0] if index < 90 else [40.0, 60.0] if index >= 270 else [40.0]
        for index in range(360)
    ]
    configuration = ExperimentalConfiguration(tracking_max_radius_step_px=50)

    tracking = track_ring_candidates(
        RingCandidates(list(range(360)), rows), configuration
    )

    assert tracking.tracked_ring_count == 1
    assert tracking.rings[0].radii_px == [40.0] * 360


def test_crossing_fragment_does_not_displace_longer_track():
    from corneal_screening.image_processing.experimental import _noncrossing_tracks

    complete = [10, 11, 12, 13, 12, 11]
    crossing = [8, 9, None, 16, 15, None]
    outer = [20, None, 22, 23, 22, 21]
    assert _noncrossing_tracks([crossing, outer, complete]) == [complete, outer]


def test_angular_denoising_preserves_missing_rays_and_reduces_peak_error():
    import numpy as np

    from corneal_screening.image_processing.experimental import (
        PolarSamples,
        detect_ring_candidates,
    )

    radii = np.arange(40, dtype=np.float32)
    angles = np.arange(360)
    # Alternating localization noise on a ridge of known radius.
    centres = 20 + (-1) ** angles
    values = 180 * np.exp(-0.5 * (radii - centres[:, None]) ** 2)
    values[40] = 0
    values[90] = 80
    valid = np.ones_like(values, dtype=bool)
    valid[170] = False
    peaks = detect_ring_candidates(
        PolarSamples(values, angles, radii, valid)
    ).radii_by_angle_px
    assert peaks[40] == peaks[90] == peaks[170] == []
    for index in (359, 0, 1, 120):
        assert peaks[index] == pytest.approx([20], abs=0.1)
