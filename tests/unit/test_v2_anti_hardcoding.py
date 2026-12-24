"""Anti-hardcoding checks for the v2 extractor.

Predictions must depend on image content only: not on file names, input
order, image size, absolute position, brightness, or an assumed ring count.
"""

from __future__ import annotations

import re
from pathlib import Path

import cv2
import numpy as np
import pytest

from corneal_screening.contracts import AnalysisMode, RingExtractionConfiguration
from corneal_screening.pipeline import analyze_capture
from corneal_screening.ring_extraction.evaluation import score_tracks
from corneal_screening.ring_extraction.extractor import extract_rings
from corneal_screening.ring_extraction.synthetic import generate_scene, split_seed

PACKAGE = Path(__file__).resolve().parents[2] / "src/corneal_screening/ring_extraction"


def _pattern(size=(300, 340), centre=(170.4, 148.8), count=8, period=11.0, gain=1.0):
    ss = 4
    canvas = np.zeros((size[0] * ss, size[1] * ss), np.float32)
    theta = np.linspace(0, 2 * np.pi, 1440, endpoint=False)
    for k in range(count):
        r = 22 + period * k + 2.5 * np.sin(3 * theta + 0.4 * k)
        pts = np.stack(
            [centre[0] + r * np.cos(theta), centre[1] + 0.9 * r * np.sin(theta)], 1
        )
        cv2.polylines(
            canvas,
            [np.round((pts * ss + 1.5) * 16).astype(np.int32).reshape(-1, 1, 2)],
            True,
            1.0,
            14,
            cv2.LINE_AA,
            4,
        )
    layer = cv2.resize(canvas, (size[1], size[0]), interpolation=cv2.INTER_AREA)
    grey = np.clip((25 + 190 * layer) * gain, 0, 255)
    return np.dstack([cv2.GaussianBlur(grey, (0, 0), 0.7)] * 3).astype(np.uint8)


def _summary(extraction):
    return sorted(round(r.mean_distance_from_core_px, 2) for r in extraction.rings)


def test_source_contains_no_image_ids_filenames_or_frame_sizes():
    forbidden = [
        re.compile(r"IMG\d{3}"),
        re.compile(r"[A-Za-z0-9_-]\.(jpe?g|png)['\"]", re.I),  # named files
        re.compile(r"\b(1920|1080)\b"),
        re.compile(r"\bS\d{2}\b"),
        re.compile(r"sha256\s*==\s*['\"][0-9a-f]{8,}"),
    ]
    # visualize.py is excluded: it only names the presentation files it writes.
    for path in sorted(set(PACKAGE.glob("*.py")) - {PACKAGE / "visualize.py"}):
        text = path.read_text(encoding="utf-8")
        for pattern in forbidden:
            assert not pattern.search(text), f"{pattern.pattern} found in {path.name}"


def test_renamed_files_and_shuffled_order_give_identical_results(
    tmp_path, metadata, device_config
):
    images = [_pattern(count=c) for c in (5, 8, 11)]
    request = metadata.model_copy(
        update={"analysis_mode": AnalysisMode.EXPERIMENTAL_AI}
    )
    config = RingExtractionConfiguration(detector="classical")

    def run(order, prefix):
        out = {}
        for i in order:
            path = tmp_path / f"{prefix}_{i}_{'x' * i}.png"
            cv2.imwrite(str(path), images[i])
            rings = analyze_capture(
                path, request, device_config, ring_extraction_configuration=config
            ).image_space_rings
            out[i] = rings.model_dump(mode="json")
        return out

    first = run([0, 1, 2], "IMG075")
    second = run([2, 0, 1], "renamed capture")
    assert first == second


@pytest.mark.parametrize("count", [3, 6, 10, 14])
def test_ring_count_is_not_assumed(count):
    extraction = extract_rings(
        _pattern(size=(420, 460), centre=(230.2, 210.7), count=count), "classical"
    ).extraction
    assert len(extraction.rings) == count


@pytest.mark.parametrize("gain", [0.45, 0.7, 1.0, 1.25])
def test_brightness_changes_do_not_change_geometry(gain):
    reference = _summary(extract_rings(_pattern(), "classical").extraction)
    changed = _summary(extract_rings(_pattern(gain=gain), "classical").extraction)
    assert len(changed) == len(reference)
    assert np.allclose(changed, reference, atol=0.15)


@pytest.mark.parametrize("scale", [0.8, 1.5, 2.0])
def test_resolution_changes_scale_geometry_proportionally(scale):
    base = _pattern()
    resized = cv2.resize(base, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    a = extract_rings(base, "classical").extraction
    b = extract_rings(resized, "classical").extraction
    assert len(a.rings) == len(b.rings)
    ratio = np.array(_summary(b)) / np.array(_summary(a))
    assert np.allclose(ratio, scale, rtol=0.03)


def test_crop_position_only_translates_results():
    base = _pattern(size=(420, 480), centre=(240.3, 210.6))
    crops = [(0, 0), (37, 11), (60, 75)]
    cores = []
    for dx, dy in crops:
        extraction = extract_rings(
            base[dy : dy + 330, dx : dx + 400], "classical"
        ).extraction
        cores.append(np.array(extraction.core_xy) + (dx, dy))
        assert len(extraction.rings) == 8
    assert np.ptp(np.array(cores), axis=0).max() < 0.1


def test_unseen_held_out_deformation_is_still_extracted():
    # The swirl deformation appears only in the synthetic *test* split.
    scores = []
    for index in range(200):
        scene = generate_scene(split_seed("test", index), "test", (320, 320))
        if not scene.has_pattern or "swirl" not in scene.parameters["deformations"]:
            continue
        tracks = [
            r.segments
            for r in extract_rings(scene.image_bgr, "classical").extraction.rings
        ]
        scores.append(score_tracks(tracks, scene))
        if len(scores) == 4:
            break
    assert len(scores) == 4
    assert np.mean([s["recall"] for s in scores]) > 0.3
    assert np.mean([s["mean_error_px"] for s in scores if s["mean_error_px"]]) < 1.0


def test_negative_examples_and_noise_do_not_produce_ring_patterns():
    rng = np.random.default_rng(1)
    gaussian = np.clip(rng.normal(120, 40, (320, 320, 3)), 0, 255).astype(np.uint8)
    blank = np.zeros((320, 320, 3), np.uint8)
    single = np.full((320, 320, 3), 40, np.uint8)
    cv2.circle(single, (160, 160), 90, (220, 220, 220), 3, cv2.LINE_AA)
    for image in (blank, gaussian, single):
        assert len(extract_rings(image, "classical").extraction.rings) <= 1


# --- the same invariances for the shipped neural detector ------------------

SHIPPED_MODEL = PACKAGE.parents[2] / "models/ring_segmentation/ring_unet_v2.onnx"


@pytest.fixture(scope="module")
def shipped_model():
    if not SHIPPED_MODEL.is_file():
        pytest.skip("shipped segmentation model not present")
    from corneal_screening.ring_extraction.segmentation import load_cached_model

    return load_cached_model(SHIPPED_MODEL)


@pytest.mark.parametrize("count", [4, 9, 13])
def test_ai_ring_count_is_not_assumed(shipped_model, count):
    image = _pattern(size=(420, 460), centre=(230.2, 210.7), count=count)
    extraction = extract_rings(image, "ai", shipped_model).extraction
    assert len(extraction.rings) == count


def test_ai_crop_position_and_resolution_only_move_and_scale_results(shipped_model):
    base = _pattern(size=(420, 480), centre=(240.3, 210.6))
    cores = []
    for dx, dy in [(0, 0), (37, 11), (60, 75)]:
        extraction = extract_rings(
            base[dy : dy + 330, dx : dx + 400], "ai", shipped_model
        ).extraction
        assert len(extraction.rings) == 8
        cores.append(np.array(extraction.core_xy) + (dx, dy))
    assert np.ptp(np.array(cores), axis=0).max() < 0.25
    reference = extract_rings(base, "ai", shipped_model).extraction
    larger = cv2.resize(base, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    scaled = extract_rings(larger, "ai", shipped_model).extraction
    assert len(scaled.rings) == len(reference.rings)
    ratio = np.array(_summary(scaled)) / np.array(_summary(reference))
    assert np.allclose(ratio, 1.5, rtol=0.03)


def test_ai_negative_examples_and_noise_do_not_produce_ring_patterns(shipped_model):
    rng = np.random.default_rng(2)
    gaussian = np.clip(rng.normal(120, 40, (320, 320, 3)), 0, 255).astype(np.uint8)
    blank = np.zeros((320, 320, 3), np.uint8)
    single = np.full((320, 320, 3), 40, np.uint8)
    cv2.circle(single, (160, 160), 90, (220, 220, 220), 3, cv2.LINE_AA)
    for image in (blank, gaussian, single):
        assert len(extract_rings(image, "ai", shipped_model).extraction.rings) <= 1


def test_ai_tiled_inference_matches_whole_frame_inference(shipped_model):
    from corneal_screening.ring_extraction.ridge import normalised_input

    image = _pattern(size=(1104, 1312), centre=(700.2, 530.7), count=14)
    inputs = normalised_input(image)
    whole = shipped_model._forward(inputs)
    tiled = shipped_model._logits(inputs)
    assert whole.shape == tiled.shape
    assert np.abs(whole - tiled).max() < 1e-4
