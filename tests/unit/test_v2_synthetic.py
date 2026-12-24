"""Synthetic Placido generator: determinism, split separation, exact ground truth."""

import numpy as np
import pytest

from corneal_screening.ring_extraction.evaluation import crossing_count
from corneal_screening.ring_extraction.synthetic import (
    HELD_OUT_DEFORMATIONS,
    generate_scene,
    scene_ground_truth_json,
    split_seed,
)


def test_same_seed_gives_identical_scene():
    first = generate_scene(split_seed("train", 3), "train", (160, 200))
    second = generate_scene(split_seed("train", 3), "train", (160, 200))
    assert np.array_equal(first.image_bgr, second.image_bgr)
    assert first.parameters == second.parameters
    for a, b in zip(first.rings, second.rings, strict=True):
        assert np.array_equal(a.points_xy, b.points_xy)


def test_split_seeds_never_overlap():
    train = {split_seed("train", i) for i in range(1000)}
    validation = {split_seed("validation", i) for i in range(1000)}
    test = {split_seed("test", i) for i in range(1000)}
    assert not train & validation and not train & test and not validation & test
    with pytest.raises(ValueError):
        split_seed("train", 10_000_000)


def test_held_out_deformation_appears_only_in_test_split():
    for index in range(60):
        params = generate_scene(
            split_seed("train", index), "train", (96, 96)
        ).parameters
        assert not set(params["deformations"]) & set(HELD_OUT_DEFORMATIONS)
    assert any(
        "swirl"
        in generate_scene(split_seed("test", i), "test", (96, 96)).parameters[
            "deformations"
        ]
        for i in range(30)
    )


def test_ground_truth_rings_never_cross_and_are_visible_only_where_rendered():
    for index in range(12):
        scene = generate_scene(
            split_seed("validation", index),
            "validation",
            (256, 256),
            force_pattern=True,
        )
        tracks = [[ring.points_xy] for ring in scene.rings]
        assert crossing_count(tracks) == 0
        for ring in scene.rings:
            x, y = ring.points_xy[ring.visible].T
            assert np.all((x >= 0) & (x <= 255) & (y >= 0) & (y <= 255))
            px, py = np.round(x).astype(int), np.round(y).astype(int)
            # Visible centreline points are never under an occluder.
            assert not scene.occlusion_mask[py, px].any()


def test_visible_centreline_lies_on_the_rendered_bright_ridge():
    scene = generate_scene(
        split_seed("validation", 7),
        "validation",
        (256, 256),
        force_pattern=True,
        overrides={
            "lash_count": 0,
            "glare_count": 0,
            "noise_sigma": 0.0,
            "jpeg_quality": 100,
            "defocus_sigma_px": 0.0,
            "motion_blur_px": 0.0,
            "upper_lid_coverage": 0.0,
            "lower_lid_coverage": 0.0,
            "fade_sectors": 0,
            "distractor_circles": 0,
            "background_lights": 0,
        },
    )
    gray = scene.image_bgr.astype(float).mean(axis=2)
    ring = max(scene.rings, key=lambda r: r.visible.sum())
    pts = ring.points_xy[ring.visible][::7]
    on = gray[np.round(pts[:, 1]).astype(int), np.round(pts[:, 0]).astype(int)]
    # Off the line by ~one ring period outward/inward the image is darker.
    centre = np.array(scene.parameters["pattern_centre_xy"])
    direction = (pts - centre) / np.linalg.norm(pts - centre, axis=1, keepdims=True)
    gap = 0.5 * scene.parameters["period_px"]
    off = []
    for sign in (-1, 1):
        q = np.clip(np.round(pts + sign * gap * direction).astype(int), 0, 255)
        off.append(gray[q[:, 1], q[:, 0]])
    assert np.median(on) > np.median(np.maximum(*off)) + 10


def test_negative_scenes_have_no_ring_ground_truth():
    scene = generate_scene(
        split_seed("test", 1), "test", (128, 128), force_pattern=False
    )
    assert not scene.has_pattern
    assert scene.centreline_mask.sum() == 0
    assert scene_ground_truth_json(scene)["rings"] == []


def test_rejects_tiny_scenes():
    with pytest.raises(ValueError):
        generate_scene(0, "train", (16, 64))
