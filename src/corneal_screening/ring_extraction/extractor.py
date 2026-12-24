"""v2 ring extraction: ridge evidence -> subpixel chains -> ring tracks.

Two interchangeable ridge-evidence sources share all downstream steps:

* ``"ai"``: the compact neural segmenter (ONNX via OpenCV DNN). Its pattern
  channel also localises the reflected ring pattern, so chains outside it are
  rejected before linking.
* ``"classical"``: a multiscale Hessian ridge detector with no learned
  parameters.

Every operation is on the original pixel grid. No ring is fitted, closed,
interpolated or forced to a shape; gaps stay gaps and inferred bridges are
reported separately from observed segments.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Literal

import cv2
import numpy as np

from .ridge import (
    RidgeChain,
    classical_ridge_probability,
    subpixel_ridge_points,
    to_gray_float,
    trace_chains,
    two_sided_contrast_fraction,
)
from .segmentation import RingSegmentationModel, SegmentationMaps
from .tracking import RingExtraction, TrackingParameters, assemble_rings

Detector = Literal["ai", "classical"]
ALGORITHM_VERSION = "experimental-v2.0.0"


@dataclass(frozen=True)
class ExtractionSettings:
    low_threshold: float = 0.35
    high_threshold: float = 0.55
    # A chain counts as inside the pattern when the model's pattern channel
    # averages at least this along it (AI detector only).
    min_chain_pattern_probability: float = 0.5
    min_chain_points: int = 5
    # Fraction of a chain's points that must be brighter than both sides; step
    # edges (iris border, lid margin) fail this, Placido reflections pass.
    min_two_sided_fraction: float = 0.5
    flip_tta: bool = True
    tracking: TrackingParameters = field(default_factory=TrackingParameters)


@dataclass
class ExtractionOutput:
    detector: Detector
    extraction: RingExtraction
    ridge_probability: np.ndarray
    pattern_probability: np.ndarray | None
    uncertainty: np.ndarray
    ridge_mask: np.ndarray
    chains: list[RidgeChain]
    timings_s: dict[str, float]
    model_sha256: str | None
    settings: ExtractionSettings


def extract_rings(
    image: np.ndarray,
    detector: Detector = "ai",
    model: RingSegmentationModel | None = None,
    settings: ExtractionSettings | None = None,
) -> ExtractionOutput:
    settings = settings or ExtractionSettings()
    if image.ndim not in (2, 3) or min(image.shape[:2]) < 16:
        raise ValueError("image must be a 2-D or 3-D array of at least 16x16 px")
    timings: dict[str, float] = {}
    start = time.perf_counter()
    pattern = None
    if detector == "ai":
        if model is None:
            raise ValueError("the AI detector needs a loaded RingSegmentationModel")
        maps: SegmentationMaps = model.predict(image, flip_tta=settings.flip_tta)
        probability, pattern, uncertainty = (
            maps.centreline_probability,
            maps.pattern_probability,
            maps.uncertainty,
        )
    elif detector == "classical":
        probability = classical_ridge_probability(image)
        p = np.clip(probability, 1e-6, 1 - 1e-6)
        uncertainty = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
    else:
        raise ValueError(f"unknown detector {detector!r}")
    timings["ridge_probability_s"] = time.perf_counter() - start

    start = time.perf_counter()
    mask, sub_x, sub_y = subpixel_ridge_points(
        probability, settings.low_threshold, settings.high_threshold
    )
    chains = trace_chains(
        mask,
        sub_x,
        sub_y,
        probability,
        uncertainty,
        min_points=settings.min_chain_points,
    )
    timings["subpixel_chains_s"] = time.perf_counter() - start

    start = time.perf_counter()
    gray = cv2.GaussianBlur(to_gray_float(image), (0, 0), 0.7)
    one_sided: list[np.ndarray] = []
    two_sided: list[RidgeChain] = []
    for chain in chains:
        if (
            two_sided_contrast_fraction(gray, chain.points_xy)
            >= settings.min_two_sided_fraction
        ):
            two_sided.append(chain)
        else:
            one_sided.append(chain.points_xy)
    chains = two_sided
    if pattern is not None:
        outside: list[np.ndarray] = []
        inside: list[RidgeChain] = []
        for chain in chains:
            pts = np.round(chain.points_xy).astype(int)
            pts[:, 0] = np.clip(pts[:, 0], 0, pattern.shape[1] - 1)
            pts[:, 1] = np.clip(pts[:, 1], 0, pattern.shape[0] - 1)
            if (
                pattern[pts[:, 1], pts[:, 0]].mean()
                >= settings.min_chain_pattern_probability
            ):
                inside.append(chain)
            else:
                outside.append(chain.points_xy)
        extraction = assemble_rings(inside, image.shape[:2], settings.tracking)
        extraction.rejected_chains.extend(outside)
        extraction.diagnostics["chains_outside_pattern"] = len(outside)
    else:
        extraction = assemble_rings(chains, image.shape[:2], settings.tracking)
    extraction.rejected_chains.extend(one_sided)
    extraction.diagnostics["one_sided_edge_chains"] = len(one_sided)
    timings["ring_assembly_s"] = time.perf_counter() - start
    return ExtractionOutput(
        detector=detector,
        extraction=extraction,
        ridge_probability=probability,
        pattern_probability=pattern,
        uncertainty=uncertainty,
        ridge_mask=mask,
        chains=chains,
        timings_s=timings,
        model_sha256=model.sha256 if model is not None and detector == "ai" else None,
        settings=settings,
    )
