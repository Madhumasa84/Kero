import cv2
import numpy as np
import pytest

from corneal_screening.contracts import (
    CentreInformation,
    CentreStatus,
    ExperimentalConfiguration,
)
from corneal_screening.image_processing import sample_polar


@pytest.mark.parametrize("radial_step", [0.0001, 1e-320])
def test_unsupported_polar_density_is_rejected_before_allocating_samples(
    monkeypatch, radial_step
):
    image = np.zeros((64, 64), dtype=np.uint8)
    centre = CentreInformation(status=CentreStatus.DETECTED, x_px=32, y_px=32)

    def disallow_radial_allocation(*args, **kwargs):
        pytest.fail("unsupported sampling density must fail before allocating radii")

    monkeypatch.setattr(
        "corneal_screening.image_processing.experimental.np.arange",
        disallow_radial_allocation,
    )

    with pytest.raises(ValueError, match="polar.*samples"):
        sample_polar(
            image, centre, ExperimentalConfiguration(polar_radial_step_px=radial_step)
        )


def test_empty_polar_radius_range_has_a_controlled_error():
    image = np.zeros((64, 64), dtype=np.uint8)
    centre = CentreInformation(status=CentreStatus.DETECTED, x_px=32, y_px=32)

    with pytest.raises(ValueError, match="radius"):
        sample_polar(image, centre, ExperimentalConfiguration(polar_min_radius_px=100))


def test_supported_polar_density_keeps_valid_sample_geometry():
    image = np.zeros((64, 64), dtype=np.uint8)
    cv2.circle(image, (32, 32), 12, 220, 2)
    centre = CentreInformation(status=CentreStatus.DETECTED, x_px=32, y_px=32)

    polar = sample_polar(
        image, centre, ExperimentalConfiguration(polar_radial_step_px=0.25)
    )

    assert polar.values.shape == (360, 107)
    assert polar.valid.shape == polar.values.shape
    assert polar.radii_px[0] == 3.0
    assert polar.radii_px[-1] == 29.5


def test_rounded_radius_count_is_checked_before_allocating_angle_maps(monkeypatch):
    image = np.zeros((9, 9), dtype=np.uint8)
    centre = CentreInformation(status=CentreStatus.DETECTED, x_px=4, y_px=4)

    def disallow_angle_allocation(*args, **kwargs):
        pytest.fail("unsupported radial count must fail before angle maps")

    monkeypatch.setattr(
        "corneal_screening.image_processing.experimental.np.linspace",
        disallow_angle_allocation,
    )
    configuration = ExperimentalConfiguration(
        polar_max_radius_fraction=0.3,
        polar_min_radius_px=1.3499999999999999,
        polar_radial_step_px=4.1202502670532575e-05,
    )

    with pytest.raises(ValueError, match="polar.*samples"):
        sample_polar(image, centre, configuration)


def test_step_lost_to_float_rounding_has_a_controlled_error():
    image = np.zeros((64, 64), dtype=np.uint8)
    centre = CentreInformation(status=CentreStatus.DETECTED, x_px=32, y_px=32)
    configuration = ExperimentalConfiguration(
        polar_min_radius_px=29.44, polar_radial_step_px=1e-320
    )

    with pytest.raises(ValueError, match="polar.*samples"):
        sample_polar(image, centre, configuration)


@pytest.mark.parametrize(
    ("minimum_radius", "radial_step"),
    [(29.439999, 1e-8), (29.44 - 1e-8, 1e-9)],
)
def test_radial_step_lost_to_float32_precision_is_rejected_before_maps(
    monkeypatch, minimum_radius, radial_step
):
    image = np.zeros((64, 64), dtype=np.uint8)
    centre = CentreInformation(status=CentreStatus.DETECTED, x_px=32, y_px=32)

    def disallow_angle_allocation(*args, **kwargs):
        pytest.fail("collapsed radial samples must fail before angle maps")

    monkeypatch.setattr(
        "corneal_screening.image_processing.experimental.np.linspace",
        disallow_angle_allocation,
    )
    configuration = ExperimentalConfiguration(
        polar_min_radius_px=minimum_radius, polar_radial_step_px=radial_step
    )

    with pytest.raises(ValueError, match="polar.*samples"):
        sample_polar(image, centre, configuration)
