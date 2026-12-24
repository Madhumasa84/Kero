"""Procedural Placido-reflection scenes with exact ring ground truth.

Every scene is an engineering simulation. Distortions are smooth geometric
perturbations chosen to exercise the extractor; they are not models of any
corneal disease and must not be described as such.

Ring geometry is built in a canonical polar form in which ring ``k`` sits at
``R(k, theta) = r0 + sum_{j<k} spacing_j(theta)`` with every spacing strictly
positive, so rings never cross. A global smooth, orientation-preserving warp
(ellipse, perspective and a low-amplitude displacement field) is applied to
every centreline point and therefore keeps that order. Images are rendered at
four-times supersampling from the same warped centrelines, so the ground-truth
coordinates are exact up to floating-point rounding.

Coordinates follow OpenCV: pixel ``(x, y)`` has its centre at integer
``(x, y)``; ``x`` increases right and ``y`` down.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np

Split = Literal["train", "validation", "test"]
SUPERSAMPLE = 4
# Seeds of different splits never overlap: each split owns one block.
_SPLIT_SEED_BASE = {"train": 0, "validation": 10_000_000, "test": 20_000_000}
# A deformation family withheld from training and validation so the test split
# measures generalisation to an unseen geometry.
TRAINING_DEFORMATIONS = (
    "none",
    "elliptical",
    "decentred",
    "local_bumps",
    "sector_irregular",
    "perspective",
)
HELD_OUT_DEFORMATIONS = ("swirl",)
# Realism levels. Level 1 is the experimental-v2.0.0 generator, kept bit-for-bit
# so earlier datasets and test splits stay reproducible. Level 2 (v2.1) layers
# extra acquisition effects on top of the identical level-1 scene, drawn from an
# independent random stream: eyebrow-like hair fields (dense, roughly parallel
# dark hairs whose bright skin gaps mimic ridges; also placed in scenes with no
# pattern as hard negatives), lower-lid lashes crossing the cornea, and strong
# JPEG blocking.
REALISM_LEVELS = (1, 2)
_REALISM_SEED_OFFSET = 7_919


@dataclass
class RingGroundTruth:
    """One ring centreline as dense image-space points."""

    ring_id: int
    points_xy: np.ndarray  # (N, 2) float64, closed loop, ~0.5 px apart
    visible: np.ndarray  # (N,) bool: inside frame, cornea and unoccluded
    width_px: float


@dataclass
class SyntheticScene:
    image_bgr: np.ndarray
    rings: list[RingGroundTruth]
    centreline_heatmap: np.ndarray  # float32 0-1, Gaussian across visible lines
    centreline_mask: np.ndarray  # uint8 0/1, visible centreline pixels
    instance_map: np.ndarray  # uint16, ring_id of bright band pixels (0 = none)
    pattern_mask: np.ndarray  # uint8 0/1, region spanned by visible rings
    occlusion_mask: np.ndarray  # uint8 0/1, lids, lashes, glare over the cornea
    has_pattern: bool
    parameters: dict = field(default_factory=dict)
    seed: int = 0


def split_seed(split: Split, index: int) -> int:
    """Deterministic, split-disjoint seed for scene ``index``."""

    if index < 0 or index >= 10_000_000:
        raise ValueError("scene index must be in [0, 10_000_000)")
    return _SPLIT_SEED_BASE[split] + index


def _smooth_noise(
    rng: np.random.Generator, shape: tuple[int, int], scale: float
) -> np.ndarray:
    """Zero-mean, unit-ish band-limited noise with feature size ``scale`` px."""

    small = (max(2, int(shape[0] / scale) + 2), max(2, int(shape[1] / scale) + 2))
    noise = rng.standard_normal(small).astype(np.float32)
    up = cv2.resize(noise, (shape[1], shape[0]), interpolation=cv2.INTER_CUBIC)
    return up / (up.std() + 1e-6)


def _periodic_profile(
    rng: np.random.Generator, theta: np.ndarray, harmonics: int, amplitude: float
) -> np.ndarray:
    """Smooth periodic function of angle with the given peak-ish amplitude."""

    values = np.zeros_like(theta)
    for order in range(1, harmonics + 1):
        weight = rng.normal() / order
        phase = rng.uniform(0, 2 * np.pi)
        values += weight * np.cos(order * theta + phase)
    peak = np.max(np.abs(values)) + 1e-9
    return amplitude * values / peak


def _sample_parameters(rng: np.random.Generator, split: Split, size: tuple[int, int]):
    height, width = size
    short = min(height, width)
    deformations = TRAINING_DEFORMATIONS + (
        HELD_OUT_DEFORMATIONS if split == "test" else ()
    )
    chosen = [
        name
        for name in deformations
        if name != "none" and rng.random() < (0.35 if name != "swirl" else 0.5)
    ]
    period = float(rng.uniform(4.5, 14.0))
    ring_count = int(rng.integers(4, 17))
    pattern_radius = period * (ring_count + rng.uniform(0.5, 2.5))
    # Keep the pattern smaller than the frame but allow partial visibility.
    pattern_radius = min(pattern_radius, 0.48 * short)
    iris_radius = pattern_radius * rng.uniform(1.05, 1.6)
    return {
        "has_pattern": bool(rng.random() > 0.12),
        "deformations": chosen,
        "period_px": period,
        "ring_count": ring_count,
        "pattern_radius_px": pattern_radius,
        "iris_radius_px": iris_radius,
        "eye_centre_xy": [
            float(rng.uniform(0.2, 0.8) * width),
            float(rng.uniform(0.2, 0.8) * height),
        ],
        # Off-axis reflections sit away from the iris centre; large offsets
        # push part of the pattern beyond the cornea.
        "pattern_offset_fraction": float(
            rng.choice([0.0, rng.uniform(0, 0.25), rng.uniform(0.25, 0.7)])
        ),
        "duty_cycle": float(rng.uniform(0.35, 0.6)),
        # Skin tones along a dark-to-light axis with a small hue jitter.
        "skin_bgr": [
            float(dark + tone * (light - dark) + rng.normal(0, 8))
            for dark, light, tone in zip(
                (35, 50, 80), (175, 195, 235), [rng.uniform(0, 1)] * 3, strict=True
            )
        ],
        "iris_bgr": [float(v) for v in rng.uniform([20, 15, 10], [110, 80, 70])],
        "ring_bgr": [float(v) for v in rng.uniform([170, 150, 120], [255, 245, 235])],
        "upper_lid_coverage": float(rng.choice([0.0, rng.uniform(0.0, 0.55)])),
        "lower_lid_coverage": float(rng.choice([0.0, rng.uniform(0.0, 0.4)])),
        "lash_count": int(rng.choice([0, rng.integers(5, 60)])),
        "glare_count": int(rng.choice([0, 0, rng.integers(1, 4)])),
        "distractor_circles": int(rng.choice([0, 0, rng.integers(1, 3)])),
        "background_lights": int(rng.choice([0, 0, rng.integers(1, 3)])),
        "fade_sectors": int(rng.choice([0, rng.integers(1, 3)])),
        "illumination_gradient": float(rng.uniform(0.0, 0.5)),
        "defocus_sigma_px": float(
            rng.choice([0.0, rng.uniform(0.3, 1.0) * period / 5])
        ),
        "motion_blur_px": float(rng.choice([0.0, 0.0, rng.uniform(2, 0.8 * period)])),
        "motion_angle_deg": float(rng.uniform(0, 180)),
        "noise_sigma": float(rng.uniform(0.5, 9.0)),
        "jpeg_quality": int(rng.choice([100, rng.integers(20, 95)])),
        "gamma": float(rng.uniform(0.75, 1.35)),
    }


def _ring_polar_geometry(rng: np.random.Generator, params: dict, theta: np.ndarray):
    """Canonical radii (K, T) with strictly positive spacing at every angle."""

    count = params["ring_count"]
    period = params["period_px"]
    deformations = params["deformations"]
    inner = period * rng.uniform(1.2, 2.5)
    spacing = np.full((count - 1, theta.size), period, dtype=np.float64)
    # Irregular ring-to-ring spacing.
    spacing *= rng.uniform(0.8, 1.2, size=(count - 1, 1))
    if "decentred" in deformations:
        # Progressive centre drift: spacing larger on one side.
        drift = rng.uniform(0.1, 0.45)
        spacing *= 1 + drift * np.cos(theta - rng.uniform(0, 2 * np.pi))
    if "local_bumps" in deformations:
        for _ in range(rng.integers(1, 4)):
            centre_ring = rng.uniform(0, count - 1)
            centre_angle = rng.uniform(0, 2 * np.pi)
            amplitude = rng.uniform(-0.45, 0.6)
            ring_width = rng.uniform(1.0, 4.0)
            angle_width = rng.uniform(0.2, 0.9)
            rings = np.arange(count - 1)[:, None]
            dtheta = np.angle(np.exp(1j * (theta[None, :] - centre_angle)))
            spacing *= 1 + amplitude * np.exp(
                -0.5 * ((rings - centre_ring) / ring_width) ** 2
                - 0.5 * (dtheta / angle_width) ** 2
            )
    if "sector_irregular" in deformations:
        rows = np.arange(count - 1)
        for row in rows:
            spacing[row] *= 1 + _periodic_profile(
                rng, theta, int(rng.integers(3, 8)), rng.uniform(0.05, 0.35)
            )
    spacing = np.maximum(spacing, 0.45 * period)
    inner_profile = inner * (
        1 + _periodic_profile(rng, theta, 3, rng.uniform(0.0, 0.25))
    )
    radii = np.vstack([inner_profile, inner_profile + np.cumsum(spacing, axis=0)])
    return radii


def _global_warp(rng: np.random.Generator, params: dict, centre: np.ndarray):
    """Return an orientation-preserving map applied to (N, 2) points."""

    deformations = params["deformations"]
    scale = params["pattern_radius_px"]
    matrix = np.eye(2)
    if "elliptical" in deformations:
        ratio = rng.uniform(0.7, 0.97)
        angle = rng.uniform(0, np.pi)
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]
        )
        matrix = rotation @ np.diag([1.0, ratio]) @ rotation.T
    perspective = np.zeros(2)
    if "perspective" in deformations:
        perspective = rng.uniform(-0.35, 0.35, size=2) / scale
    swirl = rng.uniform(0.25, 0.7) if "swirl" in deformations else 0.0
    swirl_sign = rng.choice([-1.0, 1.0])
    field_amp = rng.uniform(0.0, 0.04) * scale
    field_freq = rng.uniform(0.5, 2.0) / scale
    phases = rng.uniform(0, 2 * np.pi, size=4)

    def warp(points: np.ndarray) -> np.ndarray:
        local = points - centre
        if swirl:
            radius = np.hypot(local[:, 0], local[:, 1])
            # Rotation that varies smoothly with radius stays a diffeomorphism
            # for this bounded gradient (|d angle / d log r| < 1).
            angle = swirl_sign * swirl * np.exp(-((radius / scale) ** 2))
            cos, sin = np.cos(angle), np.sin(angle)
            local = np.stack(
                [
                    cos * local[:, 0] - sin * local[:, 1],
                    sin * local[:, 0] + cos * local[:, 1],
                ],
                axis=1,
            )
        local = local @ matrix.T
        if field_amp:
            # Small smooth displacement: gradient amp*freq stays well below 1.
            local = local + field_amp * np.stack(
                [
                    np.sin(field_freq * local[:, 1] + phases[0])
                    * np.cos(field_freq * local[:, 0] + phases[1]),
                    np.sin(field_freq * local[:, 0] + phases[2])
                    * np.cos(field_freq * local[:, 1] + phases[3]),
                ],
                axis=1,
            )
        denominator = 1.0 + local @ perspective
        local = local / denominator[:, None]
        return local + centre

    return warp


def _draw_polyline_ss(
    canvas: np.ndarray, points: np.ndarray, value: float, thickness: int
) -> None:
    shift = 4
    pts = np.round((points * SUPERSAMPLE + (SUPERSAMPLE - 1) / 2) * (1 << shift))
    cv2.polylines(
        canvas,
        [pts.astype(np.int32).reshape(-1, 1, 2)],
        isClosed=False,
        color=float(value),
        thickness=max(1, int(thickness)),
        lineType=cv2.LINE_AA,
        shift=shift,
    )


def _downsample(canvas: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return cv2.resize(canvas, (size[1], size[0]), interpolation=cv2.INTER_AREA)


def _runs_of(mask: np.ndarray) -> list[np.ndarray]:
    """Index arrays of consecutive True runs (non-circular)."""

    indices = np.flatnonzero(mask)
    if not len(indices):
        return []
    breaks = np.flatnonzero(np.diff(indices) > 1) + 1
    return np.split(indices, breaks)


def _sample_realism_extras(rng: np.random.Generator, size: tuple[int, int]) -> dict:
    return {
        "hair_fields": int(rng.choice([0, 0, 1, 1, 2])),
        "hair_darkness": float(rng.uniform(0.45, 0.85)),
        "lower_lash_count": int(rng.choice([0, rng.integers(4, 30)])),
        "strong_jpeg_quality": int(rng.choice([0, 0, rng.integers(12, 40)])),
    }


def _draw_lower_lashes(rng, lash_layer, params, eye_centre, iris_radius, curvature):
    """Lashes rooted at the lower lid, reaching up across the cornea."""

    lid_y = eye_centre[1] + iris_radius - 2 * iris_radius * params["lower_lid_coverage"]
    for _ in range(params["lower_lash_count"]):
        base_x = eye_centre[0] + rng.uniform(-1.6, 1.6) * iris_radius
        base_y = lid_y - curvature * ((base_x - eye_centre[0]) / (2 * iris_radius)) ** 2
        length = rng.uniform(0.15, 0.6) * iris_radius
        bend = rng.uniform(-0.6, 0.6)
        direction = -rng.uniform(np.pi * 0.3, np.pi * 0.7)
        steps = np.linspace(0, 1, 24)
        lash = np.stack(
            [
                base_x + length * steps * np.cos(direction + bend * steps),
                base_y + length * steps * np.sin(direction + bend * steps),
            ],
            axis=1,
        )
        _draw_polyline_ss(
            lash_layer, lash, rng.uniform(0.4, 1.0), int(rng.integers(2, 8))
        )


def _hair_fields(rng, params, size, eye_centre, iris_radius) -> np.ndarray:
    """Alpha of eyebrow-like hair fields (dense, roughly parallel curved hairs).

    The bright skin between neighbouring dark hairs looks like a family of
    parallel bright ridges, the false-positive pattern seen on eyebrows. A
    field is placed above the eye or anywhere in the frame (so scenes without
    a ring pattern become hard negatives).
    """

    height, width = size
    layer = np.zeros((height * SUPERSAMPLE, width * SUPERSAMPLE), np.float32)
    for _ in range(params["hair_fields"]):
        if rng.random() < 0.5:
            centre = (
                eye_centre
                + np.array([rng.uniform(-1.0, 1.0), -rng.uniform(1.6, 3.2)])
                * iris_radius
            )
        else:
            centre = np.array([rng.uniform(0, width), rng.uniform(0, height)])
        extent = np.array([rng.uniform(1.5, 4.0), rng.uniform(0.5, 1.5)]) * max(
            iris_radius, 0.12 * min(size)
        )
        heading = rng.uniform(-0.6, 0.6) + (np.pi / 2 if rng.random() < 0.7 else 0)
        spacing = rng.uniform(1.8, 6.0)
        count = int(np.clip(2 * extent[0] / spacing, 8, 400))
        sweep = rng.uniform(-0.8, 0.8)
        for index in range(count):
            u = -1 + 2 * (index + rng.uniform(-0.3, 0.3)) / max(count - 1, 1)
            base = centre + np.array([u * extent[0], rng.normal(0, 0.3) * extent[1]])
            length = rng.uniform(0.4, 1.2) * extent[1]
            direction = heading + sweep * u + rng.normal(0, 0.12)
            bend = rng.normal(0, 0.5)
            steps = np.linspace(0, 1, 20)
            hair = np.stack(
                [
                    base[0] + length * steps * np.cos(direction + bend * steps),
                    base[1] - length * steps * np.sin(direction + bend * steps),
                ],
                axis=1,
            )
            _draw_polyline_ss(
                layer, hair, rng.uniform(0.5, 1.0), int(rng.integers(3, 9))
            )
    return np.clip(_downsample(layer, size), 0, 1)


def generate_scene(
    seed: int,
    split: Split = "train",
    size: tuple[int, int] = (384, 384),
    *,
    force_pattern: bool | None = None,
    overrides: dict | None = None,
    realism: int = 1,
) -> SyntheticScene:
    """Render one scene; identical ``seed``/``split``/``size``/``realism`` give
    identical output."""

    height, width = size
    if height < 32 or width < 32:
        raise ValueError("synthetic scenes must be at least 32x32 px")
    if realism not in REALISM_LEVELS:
        raise ValueError(f"realism must be one of {REALISM_LEVELS}")
    rng = np.random.default_rng(seed)
    params = _sample_parameters(rng, split, size)
    # Level-2 effects come from their own stream so the level-1 scene is
    # unchanged underneath them.
    extra_rng = np.random.default_rng(seed + _REALISM_SEED_OFFSET)
    extras = _sample_realism_extras(extra_rng, size) if realism >= 2 else {}
    params.update(extras)
    params["realism"] = realism
    if overrides:
        params.update(overrides)
    if force_pattern is not None:
        params["has_pattern"] = force_pattern
    ss_shape = (height * SUPERSAMPLE, width * SUPERSAMPLE)

    # ---- background: skin with texture and illumination ---------------------
    skin = np.array(params["skin_bgr"], np.float32)
    texture = _smooth_noise(rng, (height, width), rng.uniform(2, 6)) * rng.uniform(
        3, 12
    ) + _smooth_noise(rng, (height, width), rng.uniform(20, 80)) * rng.uniform(5, 20)
    image = skin[None, None, :] + texture[:, :, None]

    eye_centre = np.array(params["eye_centre_xy"], np.float64)
    iris_radius = params["iris_radius_px"]
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    dx, dy = xx - eye_centre[0], yy - eye_centre[1]
    distance = np.hypot(dx, dy)
    # Sclera: a wide ellipse around the iris.
    sclera = ((dx / (iris_radius * 2.3)) ** 2 + (dy / (iris_radius * 1.25)) ** 2) <= 1
    image[sclera] = np.array([215, 220, 225], np.float32) * rng.uniform(0.75, 1.05)
    iris = distance <= iris_radius
    iris_colour = np.array(params["iris_bgr"], np.float32)
    angle_field = np.arctan2(dy, dx)
    striation = np.cos(angle_field * rng.integers(40, 120)) * rng.uniform(2, 10)
    image[iris] = iris_colour + striation[iris][:, None] + texture[iris][:, None] * 0.3
    pupil_radius = iris_radius * rng.uniform(0.25, 0.5)
    image[distance <= pupil_radius] = iris_colour * 0.25

    # ---- distractors that are not Placido rings -----------------------------
    for _ in range(params["distractor_circles"]):
        centre = (rng.uniform(0, width), rng.uniform(0, height))
        radius = rng.uniform(5, 0.3 * min(size))
        cv2.circle(
            image,
            (int(centre[0]), int(centre[1])),
            int(radius),
            tuple(float(v) for v in rng.uniform(150, 255, 3)),
            int(rng.integers(1, 4)),
            cv2.LINE_AA,
        )
    for _ in range(params["background_lights"]):
        centre = (int(rng.uniform(0, width)), int(rng.uniform(0, height)))
        axes = (int(rng.uniform(4, 40)), int(rng.uniform(3, 15)))
        cv2.ellipse(
            image, centre, axes, rng.uniform(0, 180), 0, 360, (250, 250, 250), -1
        )

    # ---- Placido rings -------------------------------------------------------
    rings: list[RingGroundTruth] = []
    ring_canvas = np.zeros(ss_shape, np.float32)
    instance_ss = np.zeros(ss_shape, np.uint16)
    cornea = iris  # reflections are only visible over the cornea
    pattern_centre = eye_centre.copy()
    if params["has_pattern"]:
        offset_angle = rng.uniform(0, 2 * np.pi)
        pattern_centre = eye_centre + params[
            "pattern_offset_fraction"
        ] * iris_radius * np.array([np.cos(offset_angle), np.sin(offset_angle)])
        sample_count = int(max(360, 2 * np.pi * params["pattern_radius_px"] * 2))
        theta = np.linspace(0, 2 * np.pi, sample_count, endpoint=False)
        radii = _ring_polar_geometry(rng, params, theta)
        warp = _global_warp(rng, params, pattern_centre)
        duty = params["duty_cycle"]
        brightness = rng.uniform(0.55, 1.0, size=radii.shape[0])
        fades = []
        for _ in range(params["fade_sectors"]):
            fades.append((rng.uniform(0, 2 * np.pi), rng.uniform(0.2, 1.0)))
        for index in range(radii.shape[0]):
            local = radii[index]
            points = np.stack(
                [
                    pattern_centre[0] + local * np.cos(theta),
                    pattern_centre[1] + local * np.sin(theta),
                ],
                axis=1,
            )
            points = warp(points)
            if index + 1 < radii.shape[0]:
                gap = np.median(radii[index + 1] - local)
            else:
                gap = np.median(local - radii[index - 1])
            width_px = float(max(1.2, duty * gap))
            amplitude = brightness[index] * (
                1 + 0.15 * _periodic_profile(rng, theta, 4, 1.0)
            )
            for centre_angle, depth in fades:
                dtheta = np.angle(np.exp(1j * (theta - centre_angle)))
                amplitude *= 1 - depth * np.exp(-0.5 * (dtheta / 0.35) ** 2)
            # Visibility before occluders: inside frame, cornea, and bright
            # enough to be distinguishable.
            px = np.clip(np.round(points[:, 0]).astype(int), 0, width - 1)
            py = np.clip(np.round(points[:, 1]).astype(int), 0, height - 1)
            in_frame = (
                (points[:, 0] >= 0)
                & (points[:, 0] <= width - 1)
                & (points[:, 1] >= 0)
                & (points[:, 1] <= height - 1)
            )
            visible = in_frame & cornea[py, px] & (amplitude > 0.25)
            # Render only the portions over the cornea, segment by segment.
            closed = np.vstack([points, points[:1]])
            closed_amp = np.append(amplitude, amplitude[0])
            closed_vis = np.append(visible, visible[0])
            for run in _runs_of(closed_vis[:-1] | closed_vis[1:]):
                segment = closed[run[0] : run[-1] + 2]
                value = float(np.mean(closed_amp[run[0] : run[-1] + 2]))
                _draw_polyline_ss(
                    ring_canvas,
                    segment,
                    value,
                    round(width_px * SUPERSAMPLE),
                )
                _draw_polyline_ss(
                    instance_ss,
                    segment,
                    index + 1,
                    round(width_px * SUPERSAMPLE),
                )
            rings.append(
                RingGroundTruth(
                    ring_id=index + 1,
                    points_xy=points,
                    visible=visible,
                    width_px=width_px,
                )
            )
    ring_layer = np.clip(_downsample(ring_canvas, size), 0, 1)
    ring_layer *= cornea.astype(np.float32)
    ring_colour = np.array(params["ring_bgr"], np.float32)
    alpha = ring_layer[:, :, None]
    image = image * (1 - alpha) + ring_colour[None, None, :] * alpha

    # ---- occluders over the cornea -------------------------------------------
    occlusion = np.zeros((height, width), np.uint8)
    lid_top = (
        eye_centre[1] - iris_radius + 2 * iris_radius * params["upper_lid_coverage"]
    )
    lid_bottom = (
        eye_centre[1] + iris_radius - 2 * iris_radius * params["lower_lid_coverage"]
    )
    curvature = rng.uniform(0.0, 0.6) * iris_radius
    lid_shape_top = (
        lid_top + curvature * ((xx - eye_centre[0]) / (2 * iris_radius)) ** 2
    )
    lid_shape_bottom = (
        lid_bottom - curvature * ((xx - eye_centre[0]) / (2 * iris_radius)) ** 2
    )
    lids = (yy < lid_shape_top) | (yy > lid_shape_bottom)
    if params["upper_lid_coverage"] or params["lower_lid_coverage"]:
        lid_region = lids & (distance <= iris_radius * 2.4)
        image[lid_region] = skin * rng.uniform(0.7, 1.0) + texture[lid_region][:, None]
        occlusion[lid_region & cornea] = 1
    lash_layer = np.zeros(ss_shape, np.float32)
    for _ in range(params["lash_count"]):
        base_x = eye_centre[0] + rng.uniform(-1.8, 1.8) * iris_radius
        base_y = (
            float(
                eye_centre[1]
                - iris_radius
                + 2 * iris_radius * params["upper_lid_coverage"]
            )
            + curvature * ((base_x - eye_centre[0]) / (2 * iris_radius)) ** 2
        )
        length = rng.uniform(0.2, 0.8) * iris_radius
        bend = rng.uniform(-0.6, 0.6)
        direction = rng.uniform(np.pi * 0.3, np.pi * 0.7)
        steps = np.linspace(0, 1, 24)
        lash = np.stack(
            [
                base_x + length * steps * np.cos(direction + bend * steps),
                base_y + length * steps * np.sin(direction + bend * steps),
            ],
            axis=1,
        )
        _draw_polyline_ss(
            lash_layer, lash, rng.uniform(0.5, 1.0), int(rng.integers(2, 10))
        )
    if realism >= 2:
        _draw_lower_lashes(
            extra_rng, lash_layer, params, eye_centre, iris_radius, curvature
        )
    lash_alpha = np.clip(_downsample(lash_layer, size), 0, 1)
    image = image * (1 - lash_alpha[:, :, None]) + 15 * lash_alpha[:, :, None]
    occlusion[(lash_alpha > 0.3) & cornea] = 1
    if realism >= 2 and params["hair_fields"]:
        hair_alpha = _hair_fields(extra_rng, params, size, eye_centre, iris_radius)
        darkness = params["hair_darkness"]
        image = image * (1 - darkness * hair_alpha[:, :, None])
        occlusion[(hair_alpha > 0.3) & cornea] = 1
    for _ in range(params["glare_count"]):
        centre = eye_centre + rng.uniform(-1, 1, 2) * iris_radius
        axes = (int(rng.uniform(2, 0.25 * iris_radius)), int(rng.uniform(2, 12)))
        glare = np.zeros((height, width), np.uint8)
        cv2.ellipse(
            glare,
            (int(centre[0]), int(centre[1])),
            axes,
            rng.uniform(0, 180),
            0,
            360,
            1,
            -1,
        )
        image[glare > 0] = 252
        occlusion[(glare > 0) & cornea] = 1

    # ---- acquisition effects -------------------------------------------------
    gradient_axis = rng.uniform(0, 2 * np.pi)
    illumination = 1 + params["illumination_gradient"] * (
        (np.cos(gradient_axis) * (xx / width - 0.5))
        + (np.sin(gradient_axis) * (yy / height - 0.5))
    )
    image = image * illumination[:, :, None]
    if params["defocus_sigma_px"] > 0:
        image = cv2.GaussianBlur(image, (0, 0), params["defocus_sigma_px"])
    if params["motion_blur_px"] >= 2:
        length = int(round(params["motion_blur_px"]))
        kernel = np.zeros((length, length), np.float32)
        kernel[length // 2, :] = 1.0 / length
        rotation = cv2.getRotationMatrix2D(
            ((length - 1) / 2, (length - 1) / 2), params["motion_angle_deg"], 1
        )
        kernel = cv2.warpAffine(kernel, rotation, (length, length))
        kernel /= max(kernel.sum(), 1e-6)
        image = cv2.filter2D(image, -1, kernel)
    image = np.clip(image, 0, 255) / 255.0
    image = np.power(image, params["gamma"]) * 255.0
    image = image + rng.normal(0, params["noise_sigma"], image.shape)
    image_u8 = np.clip(np.round(image), 0, 255).astype(np.uint8)
    if realism >= 2 and params["strong_jpeg_quality"]:
        params["jpeg_quality"] = params["strong_jpeg_quality"]
    if params["jpeg_quality"] < 100:
        ok, encoded = cv2.imencode(
            ".jpg", image_u8, [cv2.IMWRITE_JPEG_QUALITY, params["jpeg_quality"]]
        )
        if ok:
            image_u8 = cv2.imdecode(encoded, cv2.IMREAD_COLOR)

    # ---- ground truth rasters -------------------------------------------------
    for ring in rings:
        px = np.clip(np.round(ring.points_xy[:, 0]).astype(int), 0, width - 1)
        py = np.clip(np.round(ring.points_xy[:, 1]).astype(int), 0, height - 1)
        ring.visible &= occlusion[py, px] == 0
    heat_ss = np.zeros(ss_shape, np.float32)
    for ring in rings:
        closed = np.vstack([ring.points_xy, ring.points_xy[:1]])
        closed_vis = np.append(ring.visible, ring.visible[0])
        for run in _runs_of(closed_vis[:-1] & closed_vis[1:]):
            _draw_polyline_ss(heat_ss, closed[run[0] : run[-1] + 2], 1.0, 1)
    sigma = 0.8 * SUPERSAMPLE
    heat_ss = cv2.GaussianBlur(heat_ss, (0, 0), sigma)
    heat = _downsample(heat_ss, size)
    # Peak of an isolated 1-ss-pixel line after the blur and 4x area average.
    reference = np.zeros((64, 64), np.float32)
    reference[:, 32] = 1.0
    reference = cv2.GaussianBlur(reference, (0, 0), sigma)
    peak = cv2.resize(reference, (16, 16), interpolation=cv2.INTER_AREA).max()
    heat = np.clip(heat / peak, 0, 1).astype(np.float32)
    centreline_mask = (heat >= 0.6).astype(np.uint8)
    instance_map = cv2.resize(
        instance_ss, (width, height), interpolation=cv2.INTER_NEAREST
    )
    instance_map[~cornea | (occlusion > 0)] = 0
    pattern_mask = np.zeros((height, width), np.uint8)
    visible_points = [r.points_xy[r.visible] for r in rings if r.visible.any()]
    if visible_points:
        stacked = np.vstack(visible_points).astype(np.float32)
        hull = cv2.convexHull(stacked)
        cv2.fillPoly(pattern_mask, [np.round(hull).astype(np.int32)], 1)
        pattern_mask &= cornea.astype(np.uint8)
    params["pattern_centre_xy"] = [float(v) for v in pattern_centre]
    return SyntheticScene(
        image_bgr=image_u8,
        rings=rings,
        centreline_heatmap=heat,
        centreline_mask=centreline_mask,
        instance_map=instance_map,
        pattern_mask=pattern_mask,
        occlusion_mask=occlusion,
        has_pattern=bool(rings) and any(r.visible.any() for r in rings),
        parameters=params,
        seed=seed,
    )


def scene_ground_truth_json(scene: SyntheticScene) -> dict:
    """Structured, serialisable ground truth and generation record."""

    return {
        "seed": scene.seed,
        "image_size_hw": list(scene.image_bgr.shape[:2]),
        "has_pattern": scene.has_pattern,
        "coordinate_system": "image_pixels_xy_pixel_centres_at_integers",
        "parameters": scene.parameters,
        "rings": [
            {
                "ring_id": ring.ring_id,
                "width_px": ring.width_px,
                "points_xy": np.round(ring.points_xy, 4).tolist(),
                "visible": ring.visible.astype(int).tolist(),
            }
            for ring in scene.rings
        ],
        "note": "Engineering simulation; not a model of any corneal condition.",
    }
