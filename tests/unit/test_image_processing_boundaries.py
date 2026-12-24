"""Image-space boundary regressions, without real-device validation claims."""

import cv2
import numpy as np
import pytest

from corneal_screening.contracts import (
    AnalysisMode,
    CentreInformation,
    CentreStatus,
    ExperimentalConfiguration,
    ReasonCode,
    ResultStatus,
    RingTrackingInformation,
)
from corneal_screening.image_processing import (
    PolarSamples,
    RingCandidates,
    detect_ring_candidates,
    estimate_centre,
    render_experimental_artifacts,
)
from corneal_screening.pipeline import analyze_capture


@pytest.mark.parametrize("channel_count", [3, 4])
def test_uint16_color_overlays_use_visible_markers_and_preserve_bgr(channel_count):
    image = np.full((64, 64, channel_count), 255, dtype=np.uint8)
    image[:, :, :3] = (40, 100, 180)
    image_16 = image.astype(np.uint16) * 257
    before = image_16.copy()
    image_16.setflags(write=False)
    centre = CentreInformation(status=CentreStatus.DETECTED, x_px=32, y_px=32)
    candidates = RingCandidates([0.0], [[10.0]])
    overlays = render_experimental_artifacts(
        image_16, centre, None, candidates, RingTrackingInformation()
    )
    reference = render_experimental_artifacts(
        image, centre, None, candidates, RingTrackingInformation()
    )

    for artifact in ("centre_overlay_png", "ring_candidate_overlay_png"):
        actual = cv2.imdecode(
            np.frombuffer(getattr(overlays, artifact), dtype=np.uint8),
            cv2.IMREAD_UNCHANGED,
        )
        expected = cv2.imdecode(
            np.frombuffer(getattr(reference, artifact), dtype=np.uint8),
            cv2.IMREAD_UNCHANGED,
        )
        assert actual.dtype == np.uint8
        np.testing.assert_array_equal(actual, expected)
        assert actual[0, 0].tolist() == [40, 100, 180]
        assert actual[32, 32].tolist() == [0, 255, 255]
    np.testing.assert_array_equal(image_16, before)


@pytest.mark.parametrize("radial_step", [0.25, 0.5, 1.0, 2.0])
def test_prominence_window_retains_the_same_peak_at_different_radial_steps(radial_step):
    radii = np.arange(0, 81, radial_step, dtype=np.float32)
    profile = 100 * np.exp(-0.5 * ((radii - 40) / 4) ** 2)
    polar = PolarSamples(
        values=profile[None, :],
        angles_deg=np.array([0.0]),
        radii_px=radii,
        valid=np.ones((1, len(radii)), dtype=bool),
    )

    # Use the actual radii spacing even when configuration retains its default.
    candidates = detect_ring_candidates(polar)

    # Subpixel interpolation is exact for a symmetric peak up to float32 rounding.
    assert len(candidates.radii_by_angle_px) == 1
    assert candidates.radii_by_angle_px[0] == pytest.approx([40.0], abs=1e-4)


@pytest.mark.parametrize("radial_step", [0.25, 1.0])
def test_smoothing_window_suppresses_the_same_radial_texture_at_each_step(radial_step):
    radii = np.arange(0, 61, radial_step, dtype=np.float32)
    profile = 80 + 20 * np.cos(2 * np.pi * radii / 6)
    polar = PolarSamples(
        values=profile[None, :],
        angles_deg=np.array([0.0]),
        radii_px=radii,
        valid=np.ones((1, len(radii)), dtype=bool),
    )

    candidates = detect_ring_candidates(
        polar, ExperimentalConfiguration(candidate_min_spacing_px=10)
    )

    assert candidates.radii_by_angle_px == [[]]


@pytest.mark.parametrize("radial_samples", [0, 1, 2])
def test_profiles_without_an_interior_radius_keep_missing_candidate_rows(
    radial_samples,
):
    polar = PolarSamples(
        values=np.zeros((3, radial_samples), dtype=np.uint8),
        angles_deg=np.array([0.0, 120.0, 240.0]),
        radii_px=np.arange(radial_samples, dtype=np.float32),
        valid=np.ones((3, radial_samples), dtype=bool),
    )

    candidates = detect_ring_candidates(polar)

    assert candidates.angles_deg == [0.0, 120.0, 240.0]
    assert candidates.radii_by_angle_px == [[], [], []]


@pytest.mark.parametrize(
    ("shape", "expected_centre"),
    [
        ((768, 768), (350.5, 410.5)),
        ((768, 773), (346.74609375, 401.6417322834646)),
    ],
)
def test_downsampled_centre_uses_pixel_centres_and_actual_resize_ratios(
    shape, expected_centre
):
    image = np.zeros(shape, dtype=np.uint8)
    centre_fixed = tuple(round(value * 256) for value in expected_centre)
    for radius in (70, 110, 150, 190, 230, 270):
        cv2.circle(image, centre_fixed, radius * 256, 220, 4, cv2.LINE_AA, shift=8)

    centre = estimate_centre(image, ExperimentalConfiguration(max_analysis_side_px=128))

    assert centre.status is CentreStatus.DETECTED
    assert centre.x_px == pytest.approx(expected_centre[0], abs=0.05)
    assert centre.y_px == pytest.approx(expected_centre[1], abs=0.05)
    assert centre.diagnostics is not None
    assert centre.diagnostics.candidate_x_px == centre.x_px
    assert centre.diagnostics.candidate_y_px == centre.y_px


def _crossed_edges(height: int, width: int) -> np.ndarray:
    image = np.zeros((height, width), dtype=np.uint8)
    image[height // 2, :] = 255
    image[:, width // 2] = 255
    return image


@pytest.mark.parametrize(
    ("height", "width"), [(65, 6), (6, 65), (8, 120), (6, 6), (1, 1), (1, 50)]
)
def test_frames_too_narrow_for_a_ring_report_centre_not_found(height, width):
    centre = estimate_centre(_crossed_edges(height, width))

    assert centre.status is not CentreStatus.DETECTED
    assert centre.x_px is None and centre.y_px is None
    assert centre.failure_reason is ReasonCode.CENTRE_NOT_FOUND


@pytest.mark.parametrize("shape", [(65, 6), (6, 65)])
def test_narrow_upload_returns_manual_review_instead_of_raising(
    tmp_path, device_config, metadata, shape
):
    path = tmp_path / "narrow.png"
    assert cv2.imwrite(str(path), _crossed_edges(*shape))

    result = analyze_capture(
        path,
        metadata.model_copy(update={"analysis_mode": AnalysisMode.EXPERIMENTAL}),
        device_config,
    )

    assert result.status is ResultStatus.MANUAL_REVIEW
    assert ReasonCode.CENTRE_NOT_FOUND in result.reason_codes
