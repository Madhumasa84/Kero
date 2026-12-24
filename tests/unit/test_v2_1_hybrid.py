"""v2.1 hybrid extraction: region search, ridge evidence and polar association.

Implementation checks on constructed inputs with known geometry. They do not
establish accuracy on real photographs.
"""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from corneal_screening.ring_extraction import hybrid
from corneal_screening.ring_extraction.evaluation import crossing_count, score_tracks
from corneal_screening.ring_extraction.hybrid import (
    HybridSettings,
    extract_rings_hybrid,
    locate_pattern_roi,
)
from corneal_screening.ring_extraction.polar_association import (
    AssociationParameters,
    associate,
    group_ring_fragments,
    isolated_tracks,
    merge_fragments,
)
from corneal_screening.ring_extraction.segmentation import load_cached_model
from corneal_screening.ring_extraction.synthetic import generate_scene, split_seed

SHIPPED_MODEL = (
    Path(hybrid.__file__).parents[3] / "models/ring_segmentation/ring_unet_v2.onnx"
)


@pytest.fixture(scope="module")
def model():
    if not SHIPPED_MODEL.is_file():
        pytest.skip("shipped segmentation model not present")
    return load_cached_model(SHIPPED_MODEL)


class _MapsModel:
    """Stands in for the network: returns prepared maps at the search size."""

    def __init__(self, pattern: np.ndarray, centreline: np.ndarray):
        self._pattern, self._centreline = pattern, centreline

    def predict(self, image, flip_tta=True):
        size = (image.shape[1], image.shape[0])
        return SimpleNamespace(
            pattern_probability=cv2.resize(self._pattern, size),
            centreline_probability=cv2.resize(self._centreline, size),
        )


def _frame_with_two_regions(small_mass_fraction: float):
    """A large pattern-like region (top) and a small one (bottom right)."""

    height, width = 1080, 1920
    pattern = np.zeros((height, width), np.float32)
    centreline = np.zeros((height, width), np.float32)
    pattern[40:340, 400:1400] = 1.0  # e.g. an eyebrow: large area of ridges
    centreline[40:340, 400:1400] = 0.5
    small = (slice(640, 840), slice(880, 1080))  # the reflected ring pattern
    pattern[small] = 1.0
    large_mass = centreline.sum()
    centreline[small] = small_mass_fraction * large_mass / (200 * 200)
    return np.zeros((height, width, 3), np.uint8), _MapsModel(pattern, centreline)


@pytest.mark.parametrize("small_mass_fraction", [0.18, 0.05])
def test_region_search_never_crops_away_a_smaller_pattern_like_region(
    small_mass_fraction,
):
    # A ring pattern with a fifth (or a twentieth) of the ridge mass of a
    # larger hair region must stay inside the searched region; which of the
    # two is the pattern is decided later at full resolution.
    image, model = _frame_with_two_regions(small_mass_fraction)
    box, _ = locate_pattern_roi(image, model, HybridSettings())
    if box is not None:  # None means the whole frame is used
        assert box[0] <= 880 and box[1] <= 640 and box[2] >= 1080 and box[3] >= 840


def test_region_search_still_crops_to_a_single_pattern():
    image, model = _frame_with_two_regions(0.0)
    model._pattern[40:340, 400:1400] = 0.0
    model._pattern[640:840, 880:1080] = 1.0
    model._centreline[640:840, 880:1080] = 0.5
    box, info = locate_pattern_roi(image, model, HybridSettings())
    assert info["roi"] == "cropped"
    assert box[0] <= 880 and box[1] <= 640 and box[2] >= 1080 and box[3] >= 840
    assert (box[2] - box[0]) * (box[3] - box[1]) < 0.2 * 1920 * 1080


def _two_ridge_base():
    """Two parallel ridges in one pattern region; only the upper is a chain."""

    shape = (60, 120)
    probability = np.zeros(shape, np.float32)
    probability[20, 10:110] = 0.9
    probability[30, 10:110] = 0.9
    pattern = np.zeros(shape, np.float32)
    pattern[10:40, 5:115] = 0.9
    probability[52, 10:110] = 0.9  # a ridge outside the pattern region
    base = SimpleNamespace(
        ridge_probability=probability,
        ridge_mask=(probability > 0).astype(np.uint8),
        pattern_probability=pattern,
    )
    labels = np.zeros(shape, np.int32)
    labels[20, 10:110] = 1
    return base, labels


def test_ridges_inside_the_pattern_region_are_evidence_even_without_a_chain():
    base, labels = _two_ridge_base()
    evidence = hybrid._evidence(base, labels, 1.5, 0.5)
    assert evidence[20, 60] > 0.5  # the selected chain
    assert evidence[30, 60] > 0.5  # same pattern region, dropped by v2.0
    assert evidence[52, 60] == 0  # outside the pattern region
    chains_only = hybrid._evidence(base, labels, 1.5, None)
    assert chains_only[20, 60] > 0.5 and chains_only[30, 60] == 0


def test_a_separate_pattern_region_without_a_selected_chain_is_not_evidence():
    base, labels = _two_ridge_base()
    base.pattern_probability[45:58, 5:115] = 0.9  # second, unconnected region
    evidence = hybrid._evidence(base, labels, 1.5, 0.5)
    assert evidence[30, 60] > 0.5 and evidence[52, 60] == 0


def _ring_candidates(radii, count=360, wobble=0.0, hidden=()):
    angles = np.arange(count) * 2 * np.pi / count
    rows = []
    for a, theta in enumerate(angles):
        row = [
            r * (1 + wobble * np.cos(theta))
            for k, r in enumerate(radii)
            if not any(k == ring and lo <= a < hi for ring, lo, hi in hidden)
        ]
        rows.append(np.array(row, float))
    return rows


def test_association_gives_one_complete_track_per_eccentric_ring():
    radii = [20.0, 29.0, 38.0, 47.0, 56.0]
    tracks = associate(
        _ring_candidates(radii, wobble=0.2), 9.0, AssociationParameters()
    )
    assert tracks.shape == (5, 360)
    assert not np.isnan(tracks).any()
    assert np.all(np.diff(tracks, axis=0) > 0)  # radial order kept on every ray


def test_an_occluded_arc_stays_missing_and_its_two_sides_are_one_track():
    radii = [20.0, 29.0, 38.0, 47.0]
    hidden = [(1, 100, 130)]  # ring 1 not visible over 30 rays
    tracks = associate(
        _ring_candidates(radii, hidden=hidden), 9.0, AssociationParameters()
    )
    assert len(tracks) == 4
    ring = tracks[np.argsort(np.nanmean(tracks, axis=1))[1]]
    assert np.isnan(ring[100:130]).all()  # nothing is invented in the gap
    assert np.count_nonzero(~np.isnan(ring)) == 330


def test_merge_joins_one_ring_across_a_gap_but_never_two_rings():
    count = 360
    head = np.full(count, np.nan)
    head[:150] = 30.0
    candidates = [np.array([30.0, 39.0])] * count
    for tail_radius, expected in ((30.4, 1), (39.0, 2)):  # same ring / next ring
        tail = np.full(count, np.nan)
        tail[160:] = tail_radius
        merged = merge_fragments(
            np.array([head, tail]), candidates, 9.0, AssociationParameters()
        )
        assert len(merged) == expected
        assert np.count_nonzero(~np.isnan(merged)) == 350  # nothing invented


def _pattern_scene(index: int, size=(420, 420)):
    """The first validation scene from ``index`` on that shows a ring pattern."""

    seed = split_seed("validation", index)
    for offset in range(60):
        scene = generate_scene(seed + offset, "validation", size)
        if scene.has_pattern and len(scene.rings) >= 4:
            return scene
    raise AssertionError("no synthetic scene with a ring pattern found")


def test_hybrid_extracts_complete_ordered_rings_from_a_synthetic_scene(model):
    scene = _pattern_scene(5000)
    output = extract_rings_hybrid(scene.image_bgr, model)
    tracks = [list(ring.segments) for ring in output.extraction.rings]
    score = score_tracks(tracks, scene)
    assert output.strategy == "polar_association"
    assert score["precision"] >= 0.9
    assert score["recall"] >= 0.6
    assert crossing_count(tracks) == 0
    distances = [r.mean_distance_from_core_px for r in output.extraction.rings]
    assert distances == sorted(distances)


def test_hybrid_result_is_the_same_with_and_without_the_region_search(model):
    # A small frame is never cropped; embedding it in a large dark frame makes
    # the region search crop. The rings found must be the same, translated.
    scene = _pattern_scene(5100, (360, 360))
    direct = extract_rings_hybrid(scene.image_bgr, model)
    frame = np.zeros((1200, 1700, 3), np.uint8)
    frame[500:860, 900:1260] = scene.image_bgr
    embedded = extract_rings_hybrid(frame, model)
    assert embedded.diagnostics["roi"] == "cropped"
    assert direct.extraction.pattern_found and embedded.extraction.pattern_found
    direct_length = sum(r.visible_length_px for r in direct.extraction.rings)
    embedded_length = sum(r.visible_length_px for r in embedded.extraction.rings)
    assert abs(direct_length - embedded_length) <= 0.1 * direct_length
    offset = np.array(embedded.extraction.core_xy) - np.array(direct.extraction.core_xy)
    assert np.allclose(offset, [900, 500], atol=2.0)


def test_weak_tracks_are_rejected_not_dropped(model):
    scene = _pattern_scene(5200)
    # Weak tracks are counted before arcs of one ring are grouped.
    everything = replace(
        HybridSettings(), min_track_mean_probability=0.0, group_ring_fragments=False
    )
    strict = replace(HybridSettings(), min_track_mean_probability=0.999)
    kept = extract_rings_hybrid(scene.image_bgr, model, everything)
    none = extract_rings_hybrid(scene.image_bgr, model, strict)
    assert kept.extraction.rings and not none.extraction.rings
    assert none.extraction.failure_reason == "NO_RING_TRACKS"
    assert none.diagnostics["weak_tracks_rejected"] == len(kept.extraction.rings)
    # The rejected tracks' points are reported as rejected chains.
    assert len(none.extraction.rejected_chains) > len(kept.extraction.rejected_chains)


def test_settings_can_restrict_evidence_to_v2_chains(model):
    scene = _pattern_scene(5000)
    chains_only = replace(HybridSettings(), pattern_region_probability=None)
    restricted = extract_rings_hybrid(scene.image_bgr, model, chains_only)
    default = extract_rings_hybrid(scene.image_bgr, model)
    assert restricted.extraction.pattern_found
    restricted_length = sum(r.visible_length_px for r in restricted.extraction.rings)
    default_length = sum(r.visible_length_px for r in default.extraction.rings)
    assert default_length >= 0.95 * restricted_length


def _ring_rows(radii, count=360, wobble=0.15):
    """Complete eccentric rings as rows of radii per ray."""

    theta = np.arange(count) * 2 * np.pi / count
    return np.array([r * (1 + wobble * np.cos(theta)) for r in radii])


def _arc(row, *spans):
    arc = np.full(len(row), np.nan)
    for lo, hi in spans:
        arc[lo:hi] = row[lo:hi]
    return arc


def test_arcs_of_one_ring_either_side_of_a_wide_occluder_are_one_ring():
    rings = _ring_rows([20.0, 29.0, 38.0, 47.0, 56.0])
    outer = rings[4]
    # The outermost ring is seen in three arcs separated by gaps far wider
    # than any the association bridges (45 rays).
    tracks = np.vstack(
        [
            rings[:4],
            _arc(outer, (0, 70)),
            _arc(outer, (140, 210)),
            _arc(outer, (280, 330)),
        ]
    )
    groups = group_ring_fragments(tracks, 9.0)
    assert sorted(len(g) for g in groups) == [1, 1, 1, 1, 3]
    assert sorted(max(groups, key=len)) == [4, 5, 6]


def test_arcs_of_neighbouring_rings_are_never_grouped():
    rings = _ring_rows([20.0, 29.0, 38.0, 47.0, 56.0, 65.0])
    tracks = np.vstack(
        [rings[:4], _arc(rings[4], (0, 100)), _arc(rings[5], (180, 280))]
    )
    assert all(len(g) == 1 for g in group_ring_fragments(tracks, 9.0))


def test_an_arc_in_the_gap_of_an_incomplete_ring_joins_that_ring():
    rings = _ring_rows([20.0, 29.0, 38.0, 47.0])
    tracks = np.vstack(
        [
            rings[0],
            _arc(rings[1], (0, 250)),
            rings[2],
            rings[3],
            _arc(rings[1], (300, 340)),
        ]
    )
    groups = group_ring_fragments(tracks, 9.0)
    assert sorted(sorted(g) for g in groups) == [[0], [1, 4], [2], [3]]


def test_an_arc_that_does_not_run_parallel_to_the_rings_is_left_alone():
    rings = _ring_rows([20.0, 29.0, 38.0, 47.0, 56.0])
    slanted = np.full(360, np.nan)
    slanted[100:160] = rings[4][100:160] + np.linspace(-4.0, 4.0, 60)
    tracks = np.vstack([rings[:4], _arc(rings[4], (0, 70)), slanted])
    assert all(len(g) == 1 for g in group_ring_fragments(tracks, 9.0))


def test_only_short_tracks_detached_from_a_confirmed_pattern_are_isolated():
    rings = _ring_rows([20.0, 29.0, 38.0, 47.0])
    next_ring = _arc(_ring_rows([56.0])[0], (0, 90))  # one spacing outside
    lid = _arc(_ring_rows([110.0])[0], (20, 80))  # seven spacings outside
    elsewhere = np.full(360, np.nan)
    elsewhere[200:240] = np.nan  # shares no ray with anything: not judged
    tracks = np.vstack([rings, next_ring, lid])
    assert isolated_tracks(tracks, 9.0).tolist() == [False] * 5 + [True]
    # Two long tracks are no reference for what belongs to a pattern.
    assert not isolated_tracks(np.vstack([rings[:2], lid]), 9.0).any()


def test_arcs_without_enough_rings_are_returned_but_not_a_confirmed_pattern(model):
    from corneal_screening.contracts import ReasonCode, RingTrackingStatus
    from corneal_screening.pipeline import _ring_contract

    scene = _pattern_scene(5200)
    usual = extract_rings_hybrid(scene.image_bgr, model)
    strict = extract_rings_hybrid(
        scene.image_bgr, model, replace(HybridSettings(), min_confirmed_rings=99)
    )
    assert usual.extraction.pattern_found
    assert usual.diagnostics["confirmed_rings"] >= 3
    assert not strict.extraction.pattern_found
    assert strict.extraction.failure_reason == hybrid.INSUFFICIENT_RING_TRACKS
    assert len(strict.extraction.rings) == len(usual.extraction.rings)
    contract = _ring_contract(strict, hybrid.ALGORITHM_VERSION)
    assert contract.status is RingTrackingStatus.FAILED
    assert contract.failure_reasons == [ReasonCode.RING_TRACKING_INSUFFICIENT]
    assert len(contract.rings) == len(usual.extraction.rings)  # kept for review
    assert _ring_contract(usual, hybrid.ALGORITHM_VERSION).failure_reasons == []


def test_grouping_never_changes_or_adds_an_observation(model):
    scene = _pattern_scene(5203)
    separate = extract_rings_hybrid(
        scene.image_bgr, model, replace(HybridSettings(), group_ring_fragments=False)
    )
    grouped = extract_rings_hybrid(scene.image_bgr, model)

    def points(output):
        pts = np.vstack([r.all_points for r in output.extraction.rings])
        return np.unique(np.round(pts, 3), axis=0)

    assert len(grouped.extraction.rings) <= len(separate.extraction.rings)
    np.testing.assert_array_equal(points(grouped), points(separate))
    assert crossing_count([list(r.segments) for r in grouped.extraction.rings]) == 0


def test_rays_reach_pattern_region_rings_beyond_the_outermost_v2_chain():
    from corneal_screening.ring_extraction.tracking import RingTrack

    size, centre = 200, 100.0
    yy, xx = np.mgrid[:size, :size]
    radius = np.hypot(xx - centre, yy - centre)
    radii = [20.0, 29.0, 38.0, 47.0, 56.0, 65.0, 74.0]
    probability = np.zeros((size, size), np.float32)
    for r in radii:
        ridge = np.exp(-0.5 * ((radius - r) / 0.8) ** 2).astype(np.float32)
        probability = np.maximum(probability, ridge)
    theta = np.linspace(0, 2 * np.pi, 400, endpoint=False)
    # v2.0 kept chains for the three inner rings only (as when fainter outer
    # rings fail its contrast test); all seven lie in the pattern region.
    rings = [
        RingTrack(
            k + 1,
            [np.stack([centre + r * np.cos(theta), centre + r * np.sin(theta)], 1)],
            [np.ones(len(theta))],
            [np.zeros(len(theta))],
            [],
            True,
        )
        for k, r in enumerate(radii[:3])
    ]
    base = SimpleNamespace(
        extraction=SimpleNamespace(
            rings=rings, core_xy=(centre, centre), period_px=9.0
        ),
        ridge_probability=probability,
        ridge_mask=(probability > 0.5).astype(np.uint8),
        pattern_probability=(radius < 85).astype(np.float32),
        uncertainty=np.zeros_like(probability),
    )
    labels = hybrid._pattern_chain_labels(base, probability.shape)
    tracks, rejected, info = hybrid._polar_tracks(
        base,
        HybridSettings(classical_evidence=False),
        labels,
        np.zeros((size, size, 3), np.uint8),
    )
    assert info["ray_radius_px"] > radii[-1]
    assert len(tracks) == len(radii) and not rejected
    assert all(track.closed for track in tracks)
