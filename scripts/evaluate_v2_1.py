"""Benchmark v2.1 hybrid ring extraction against v1.5.0 and v2.0.

Every extractor is scored by the same functions as the v2.0 evaluation
(``scripts/evaluate_v2.py``, itself reusing the v1.x real-image metric code),
under identical conditions.

``synthetic`` scores against exact synthetic centrelines on the held-out
*test* split (seeds disjoint from training and validation; the "swirl" family
never occurs in training). All v2.1 development used the validation split::

    python scripts/evaluate_v2_1.py synthetic OUT --count 300 \\
        --model models/ring_segmentation/ring_unet_v2.onnx \\
        --frozen v1.5.0=FILE.py:CONFIG.yaml [--realism 2]

Extractors: the frozen v1.5.0 module, v2.0 (AI), v2.1-B (AI evidence with
ordered polar association only), v2.1-chains (v2.1 with evidence restricted
to the chains v2.0 kept: an ablation) and v2.1 (B plus classical intensity
evidence confirmed by the network: strategy C). Strategy A ("v1.5.0, with
v2.0 when v1.5.0 finds nothing") is derived per scene from the v1.5.0 and
v2.0 rows; it is a selection, not a separate algorithm.

``real`` runs v2.1 (and v2.1-B) on photographs (read-only) and writes proxy
metrics, track JSON with per-point evidence sources and the ROI probability
maps the gallery uses. ``compare`` tabulates v1.5.0, v2.0, A, B and v2.1 by
category and split, with a per-image improvement/regression table.
``benchmark`` measures runtime and peak resident memory, one extractor per
fresh process. ``robustness`` runs the anti-hardcoding checks.
``consistency`` measures, on photographs without annotation, how far each
trace is from the photograph's own bright line and whether a slightly
rotated, re-compressed copy gives the same rings.

Real-image figures are proxies without ground truth. Outputs contain
photographs or data derived from them and belong under the Git-ignored
``artifacts/`` directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import tempfile
import time
import tracemalloc
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from corneal_screening.config import load_application_configuration
from corneal_screening.image_processing.image_io import ImageLoadLimits, load_image
from corneal_screening.ring_extraction.evaluation import (
    _NearestPoints,
    crossing_count,
    score_tracks,
)
from corneal_screening.ring_extraction.extractor import extract_rings
from corneal_screening.ring_extraction.hybrid import (
    ALGORITHM_VERSION,
    HybridSettings,
    extract_rings_hybrid,
)
from corneal_screening.ring_extraction.synthetic import generate_scene, split_seed

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import evaluate_v2 as ev2  # noqa: E402  (shared adapters and metric code)

STRATEGY_B = HybridSettings(classical_evidence=False)
# Ablation: evidence restricted to the chains v2.0 kept and no minimum track
# probability (the v2.1 behaviour before pattern-region evidence was added).
CHAINS_ONLY = HybridSettings(
    pattern_region_probability=None, min_track_mean_probability=0.0
)


def _tracks(output) -> list[list[np.ndarray]]:
    return [list(ring.segments) for ring in output.extraction.rings]


# --------------------------------------------------------------------------
# synthetic ground truth


def _scene_conditions(scene, index: int, seed: int, size) -> dict:
    params = scene.parameters
    deformations = params.get("deformations", [])
    return {
        "index": index,
        "seed": seed,
        "height": size[0],
        "width": size[1],
        "realism": params.get("realism", 1),
        "has_pattern": scene.has_pattern,
        "deformations": "|".join(deformations) or "none",
        "irregular": any(
            d in deformations for d in ("local_bumps", "sector_irregular", "swirl")
        ),
        "held_out_family": "swirl" in deformations,
        "occluded": bool(scene.occlusion_mask.any()),
        "off_axis": params.get("pattern_offset_fraction", 0) >= 0.25,
        "blurred": bool(
            params.get("defocus_sigma_px", 0) or params.get("motion_blur_px", 0)
        ),
        "noisy": params.get("noise_sigma", 0) >= 4,
        "jpeg_strong": min(
            params.get("jpeg_quality", 100) or 100,
            params.get("strong_jpeg_quality", 100) or 100,
        )
        < 50,
        "hair": bool(params.get("hair_fields", 0)),
        "distractors": bool(params.get("distractor_circles", 0)),
        "ring_count": params.get("ring_count", 0),
        "period_px": params.get("period_px"),
    }


def _synthetic_one(task) -> list[dict]:
    index, model_path, candidates, frozen, realism, split = task
    seed = split_seed(split, index)
    rng = np.random.default_rng(seed + 99)
    size = (int(rng.integers(300, 641)), int(rng.integers(300, 641)))
    scene = generate_scene(seed, split, size, realism=realism)
    common = _scene_conditions(scene, index, seed, size)
    rows = []

    def record(label, tracks, seconds, found, extra=None):
        rows.append(
            {
                **common,
                "extractor": label,
                "pattern_found": found,
                "seconds": seconds,
                **(extra or {}),
                **score_tracks(tracks, scene),
            }
        )

    models = [("", model_path)] + [(f"[{k}]", p) for k, p in candidates]
    for suffix, path in models:
        model = ev2._model(path)
        start = time.perf_counter()
        output = extract_rings(scene.image_bgr, "ai", model)
        record(
            f"v2.0{suffix}",
            _tracks(output),
            time.perf_counter() - start,
            output.extraction.pattern_found,
        )
        for label, settings in (
            ("v2.1-B", STRATEGY_B),
            ("v2.1-chains", CHAINS_ONLY),
            ("v2.1", HybridSettings()),
        ):
            start = time.perf_counter()
            output = extract_rings_hybrid(scene.image_bgr, model, settings)
            classical = sum(
                int(np.sum(s == 1))
                for ring in output.extraction.rings
                for s in ring.segment_sources
            )
            points = sum(
                len(s) for ring in output.extraction.rings for s in ring.segments
            )
            record(
                f"{label}{suffix}",
                _tracks(output),
                time.perf_counter() - start,
                output.extraction.pattern_found,
                {"classical_point_fraction": classical / points if points else None},
            )
    for label, module_path, config_path in frozen:
        module = ev2._module_from(
            module_path,
            f"corneal_screening.image_processing._f_{label.replace('.', '_')}",
        )
        config = load_application_configuration(config_path).experimental
        start = time.perf_counter()
        try:
            tracks, _, _ = ev2.v1_tracks(module, scene.image_bgr, config)
        except (ValueError, cv2.error):
            tracks = []
        record(label, tracks, time.perf_counter() - start, bool(tracks))
    return rows


def _strategy_a(rows: list[dict], classical: str, fallback: str, label: str):
    """Per scene: the classical result when it found tracks, else the fallback."""

    by_scene: dict[int, dict[str, dict]] = {}
    for row in rows:
        by_scene.setdefault(row["index"], {})[row["extractor"]] = row
    derived = []
    for results in by_scene.values():
        if classical not in results or fallback not in results:
            continue
        chosen = results[classical] if results[classical]["pattern_found"] else None
        chosen = chosen or results[fallback]
        derived.append(
            {
                **chosen,
                "extractor": label,
                "seconds": results[classical]["seconds"]
                + (0 if chosen is results[classical] else results[fallback]["seconds"]),
            }
        )
    return derived


def _mean(rows, key):
    values = [r[key] for r in rows if r.get(key) is not None and r[key] != ""]
    return float(np.mean([float(v) for v in values])) if values else None


def _stats(subset: list[dict]) -> dict:
    positive = [r for r in subset if r["has_pattern"]]
    negative = [r for r in subset if not r["has_pattern"]]
    visible = sum(r["gt_rings_visible"] for r in positive)
    recovered = sum(r["gt_rings_recovered"] for r in positive)
    f1 = [{**r, "f1": r["f1"] if r["f1"] is not None else 0.0} for r in positive]
    return {
        "scenes": len(subset),
        "positive_scenes": len(positive),
        "mean_precision": _mean(positive, "precision"),
        "mean_recall": _mean(positive, "recall"),
        "mean_f1": _mean(f1, "f1"),
        "mean_dice": _mean(positive, "dice"),
        "mean_error_px": _mean(positive, "mean_error_px"),
        "median_error_px": _mean(positive, "median_error_px"),
        "p95_error_px": _mean(positive, "p95_error_px"),
        "ring_recovery_rate": recovered / visible if visible else None,
        "ring_completeness": _mean(positive, "ring_completeness"),
        "tracks_per_recovered_ring": _mean(positive, "tracks_per_recovered_ring"),
        "identity_switches_per_scene": _mean(positive, "identity_switches"),
        "false_positive_tracks_per_scene": _mean(positive, "false_positive_tracks"),
        "mean_instance_purity": _mean(positive, "mean_instance_purity"),
        "negative_scenes_with_tracks": sum(r["tracks"] > 0 for r in negative),
        "negative_scenes": len(negative),
        "median_seconds": float(np.median([r["seconds"] for r in subset]))
        if subset
        else None,
    }


GROUPS = {
    "all": lambda r: True,
    "regular_unoccluded": lambda r: not (
        r["irregular"] or r["occluded"] or r["off_axis"]
    ),
    "irregular": lambda r: r["irregular"],
    "held_out_swirl": lambda r: r["held_out_family"],
    "occluded": lambda r: r["occluded"],
    "off_axis": lambda r: r["off_axis"],
    "blurred": lambda r: r["blurred"],
    "noisy": lambda r: r["noisy"],
    "strong_jpeg": lambda r: r["jpeg_strong"],
    "hair_fields": lambda r: r["hair"],
    "distractor_circles": lambda r: r["distractors"],
    "rings_le_8": lambda r: 0 < r["ring_count"] <= 8,
    "rings_gt_8": lambda r: r["ring_count"] > 8,
}


def _truthy(value) -> bool:
    return value in (True, "True", "true", 1, "1")


def summarise_synthetic(rows: list[dict]) -> dict:
    for row in rows:
        for key in (
            "has_pattern",
            "irregular",
            "held_out_family",
            "occluded",
            "off_axis",
            "blurred",
            "noisy",
            "jpeg_strong",
            "hair",
            "distractors",
            "pattern_found",
        ):
            row[key] = _truthy(row[key])
        for key in ("ring_count", "tracks", "gt_rings_visible", "gt_rings_recovered"):
            row[key] = int(float(row[key] or 0))
        for key in (
            "seconds",
            "f1",
            "precision",
            "recall",
            "identity_switches",
            "false_positive_tracks",
        ):
            if row.get(key) not in (None, ""):
                row[key] = float(row[key])
            else:
                row[key] = None
    summary = {}
    for extractor in sorted({r["extractor"] for r in rows}):
        data = [r for r in rows if r["extractor"] == extractor]
        summary[extractor] = {
            name: _stats([r for r in data if keep(r)]) for name, keep in GROUPS.items()
        }
    return summary


def synthetic(args: argparse.Namespace) -> None:
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    frozen = [ev2._frozen(spec) for spec in args.frozen]
    candidates = [tuple(spec.split("=", 1)) for spec in args.candidate]
    tasks = [
        (index, args.model, candidates, frozen, args.realism, args.split)
        for index in range(args.start, args.start + args.count)
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for result in pool.map(_synthetic_one, tasks) for row in result]
    labels = {r["extractor"] for r in rows}
    for classical in [label for label, _, _ in frozen]:
        for fallback in ("v2.0", "v2.1"):
            if fallback in labels:
                rows += _strategy_a(
                    rows, classical, fallback, f"A:{classical}->{fallback}"
                )
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (out / "synthetic_scores.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    summary = summarise_synthetic(rows)
    meta = {
        "split": args.split,
        "realism": args.realism,
        "scene_indices": [args.start, args.start + args.count - 1],
        "model": args.model,
        "candidates": dict(candidates),
        "frozen": {label: [m, c] for label, m, c in frozen},
        "algorithm": ALGORITHM_VERSION,
    }
    (out / "synthetic_summary.json").write_text(
        json.dumps({"meta": meta, "summary": summary}, indent=2)
    )
    for extractor, groups in summary.items():
        a = groups["all"]
        print(
            f"{extractor:22s} F1 {a['mean_f1'] or 0:.3f} "
            f"P {a['mean_precision'] or 0:.3f} R {a['mean_recall'] or 0:.3f} "
            f"err {a['mean_error_px'] or float('nan'):.3f} "
            f"rec {a['ring_recovery_rate'] or 0:.3f} "
            f"cmp {a['ring_completeness'] or 0:.3f} "
            f"sw {a['identity_switches_per_scene'] or 0:.2f} "
            f"fp {a['false_positive_tracks_per_scene'] or 0:.2f} "
            f"neg {a['negative_scenes_with_tracks']}/{a['negative_scenes']} "
            f"t {a['median_seconds'] or 0:.2f}s"
        )


# --------------------------------------------------------------------------
# real photographs


def hybrid_to_json(output) -> dict:
    e = output.extraction
    return {
        "algorithm": ALGORITHM_VERSION,
        "detector": "hybrid",
        "strategy": output.strategy,
        "model_sha256": output.model_sha256,
        "pattern_found": e.pattern_found,
        "failure_reason": e.failure_reason,
        "core_xy": e.core_xy,
        "period_px": e.period_px,
        "roi_xyxy": list(output.roi_xyxy) if output.roi_xyxy else None,
        "identity_note": (
            "Ordered indices are by mean distance from the pattern core; "
            "physical Placido ring identity is not established."
        ),
        "source_codes": {"0": "network_ridge", "1": "intensity_ridge_confirmed"},
        "rings": [
            {
                "ordered_index": r.ordered_index,
                "association": r.association,
                "closed": r.closed,
                "visible_length_px": r.visible_length_px,
                "inferred_length_px": r.inferred_length_px,
                "angular_coverage_fraction": r.angular_coverage_fraction,
                "mean_distance_from_core_px": r.mean_distance_from_core_px,
                "mean_probability": r.mean_probability,
                "mean_uncertainty": r.mean_uncertainty,
                "observed_segments_xy": [np.round(s, 3).tolist() for s in r.segments],
                "segment_sources": [s.tolist() for s in r.segment_sources],
                "segment_probability": [
                    np.round(p, 3).tolist() for p in r.segment_probability
                ],
                "inferred_links": [
                    {
                        "start_xy": k.start_xy,
                        "end_xy": k.end_xy,
                        "gap_px": k.gap_px,
                        "display_path_xy": None
                        if k.path_xy is None
                        else np.round(k.path_xy, 2).tolist(),
                    }
                    for k in r.links
                ],
            }
            for r in e.rings
        ],
        "diagnostics": e.diagnostics,
        "timings_s": output.timings_s,
    }


def _save_maps(output, folder: Path, image_id: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in (
        ("ridge", output.ridge_probability),
        ("uncertainty", output.uncertainty),
        ("pattern", output.pattern_probability),
    ):
        if data is not None:
            cv2.imwrite(
                str(folder / f"{image_id}_{name}.png"),
                np.clip(np.round(data * 255), 0, 255).astype(np.uint8),
            )


def real_metrics(image, output, harness, seconds, peak) -> dict:
    extraction = output.extraction
    tracks = _tracks(output)
    gray = (
        cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    )
    points = sum(len(s) for t in tracks for s in t)
    classical = sum(
        int(np.sum(s == 1)) for r in extraction.rings for s in r.segment_sources
    )
    row = {
        "algorithm": ALGORITHM_VERSION,
        "strategy": output.strategy,
        "model_sha256": output.model_sha256 or "",
        "pattern_found": extraction.pattern_found,
        "failure_reason": extraction.failure_reason or "",
        "core_x_px": extraction.core_xy[0] if extraction.core_xy else None,
        "core_y_px": extraction.core_xy[1] if extraction.core_xy else None,
        "period_px": extraction.period_px,
        "roi": "x".join(str(v) for v in output.roi_xyxy) if output.roi_xyxy else "",
        "roi_status": output.diagnostics.get("roi", ""),
        "visible_length_px": sum(r.visible_length_px for r in extraction.rings),
        "inferred_length_px": sum(r.inferred_length_px for r in extraction.rings),
        "classical_point_fraction": classical / points if points else None,
        "closed_rings": sum(r.closed for r in extraction.rings),
        "local_arcs": sum(r.association == "local_arc" for r in extraction.rings),
        "image_crossings": crossing_count(tracks),
        "on_ridge_fraction": ev2.on_ridge_fraction(gray, tracks),
        "mean_ring_probability": float(
            np.mean([r.mean_probability for r in extraction.rings])
        )
        if extraction.rings
        else None,
        "mean_ring_uncertainty": float(
            np.mean([r.mean_uncertainty for r in extraction.rings])
        )
        if extraction.rings
        else None,
        "total_s": round(seconds, 4),
        "peak_python_mib": round(peak / 2**20, 1),
        **{f"t_{k}": round(v, 4) for k, v in output.timings_s.items()},
    }
    if extraction.core_xy is not None and tracks:
        row.update(
            harness.image_metrics(ev2.polar_binned(tracks, extraction.core_xy), 1.0)
        )
    else:
        row.update(harness.image_metrics(SimpleNamespace(rings=[]), 1.0))
    return row


def _real_one(task) -> list[dict]:
    path, image_id, model_path, out = task
    harness = ev2._v1_harness()
    loaded = load_image(path, ImageLoadLimits())
    image = loaded.working_array
    model = ev2._model(model_path)
    rows = []
    for label, settings in (("v2.1", HybridSettings()), ("v2.1-B", STRATEGY_B)):
        tracemalloc.start()
        start = time.perf_counter()
        output = extract_rings_hybrid(image, model, settings)
        elapsed = time.perf_counter() - start
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        rows.append(
            {
                "image_id": image_id,
                "extractor": label,
                "sha256": loaded.original_sha256,
                **real_metrics(image, output, harness, elapsed, peak),
            }
        )
        folder = Path(out) / label
        (folder / "tracks").mkdir(parents=True, exist_ok=True)
        (folder / "tracks" / f"{image_id}.json").write_text(
            json.dumps(hybrid_to_json(output)), encoding="utf-8"
        )
        if label == "v2.1":
            _save_maps(output, folder / "maps", image_id)
    return rows


def real(args: argparse.Namespace) -> None:
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    harness = ev2._v1_harness()
    images = harness._image_list(
        Path(args.images), Path(args.manifest) if args.manifest else None
    )
    if args.shuffle_seed is not None:
        np.random.default_rng(args.shuffle_seed).shuffle(images)
    tasks = [(str(p), image_id, args.model, str(out)) for p, image_id in images]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for result in pool.map(_real_one, tasks) for row in result]
    for label in ("v2.1", "v2.1-B"):
        data = sorted(
            (r for r in rows if r["extractor"] == label), key=lambda r: r["image_id"]
        )
        columns = list(dict.fromkeys(key for row in data for key in row))
        with (out / label / "metrics.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=columns)
            writer.writeheader()
            writer.writerows(data)
    (out / "run.json").write_text(
        json.dumps(
            {
                "algorithm": ALGORITHM_VERSION,
                "model": args.model,
                "model_sha256": ev2._model(args.model).sha256,
                "settings_v2.1": repr(HybridSettings()),
                "settings_v2.1-B": repr(STRATEGY_B),
                "image_count": len(images),
                "shuffle_seed": args.shuffle_seed,
            },
            indent=2,
        )
    )
    print(f"{len(images)} images -> {out}")


# --------------------------------------------------------------------------
# comparison tables


CATEGORIES = {
    "regular (no major issue noted)": lambda c, s: "no_major_issue_noted" in c,
    "irregular or distorted": lambda c, s: "irregular_or_distorted_rings" in c,
    "blurred / defocus": lambda c, s: "defocus_or_no_visible_rings" in c,
    "eyelash interference": lambda c, s: "eyelash_interference" in c,
    "off-axis or eccentric": lambda c, s: "off_axis_or_eccentric_pattern" in c,
    "eyelid occlusion": lambda c, s: "eyelid_occlusion" in c,
    "previously rejected by v1.5.0": lambda c, s: s != "TRACKED",
}

PROXIES = [
    ("images_with_tracks", "Photographs with tracks"),
    ("retained_rings", "Retained tracks"),
    ("rings_ge_80pct_coverage", "Tracks >= 80% coverage"),
    ("median_track_coverage", "Median track coverage"),
    ("visible_length_px", "Traced visible length (px)"),
    ("total_segments", "Observed segments (fragmentation)"),
    ("suspected_switches", "Suspected ring switches (polar proxy)"),
    ("image_crossings", "Image-space crossings"),
    ("track_roughness_px", "Median jaggedness (px)"),
    ("on_ridge_fraction", "Median on-ridge fraction"),
    ("total_s", "Median runtime in run (s)"),
]


# --------------------------------------------------------------------------
# real photographs without annotation: centring and repeatability


def centring_offsets(gray: np.ndarray, segments, period: float) -> np.ndarray:
    """Per traced point, |offset| (px) to the photograph's own bright line.

    Intensity is sampled across the track (along its normal) within 0.45
    period either side; the offset is to the subpixel intensity maximum. NaN
    where the maximum is at the edge of that window: the point is not on a
    bright line. This compares the trace with the photograph, not with the
    network that produced it; it is a consistency measure, not ground truth.
    """

    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 0.8)
    steps = np.arange(-0.45 * period, 0.45 * period + 1e-6, 0.25)
    out = []
    for segment in segments:
        if len(segment) < 5:
            continue
        tangent = np.empty_like(segment)
        tangent[2:-2] = segment[4:] - segment[:-4]
        tangent[:2] = segment[2] - segment[0]
        tangent[-2:] = segment[-1] - segment[-3]
        tangent /= np.linalg.norm(tangent, axis=1, keepdims=True) + 1e-9
        normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
        probe = segment[:, None, :] + normal[:, None, :] * steps[None, :, None]
        values = cv2.remap(
            smooth,
            probe[..., 0].astype(np.float32),
            probe[..., 1].astype(np.float32),
            cv2.INTER_LINEAR,
        )
        peak = values.argmax(axis=1)
        inside = (peak > 0) & (peak < len(steps) - 1)
        k = np.clip(peak, 1, len(steps) - 2)
        rows = np.arange(len(segment))
        a, b, c = values[rows, k - 1], values[rows, k], values[rows, k + 1]
        curve = a - 2 * b + c
        with np.errstate(invalid="ignore", divide="ignore"):
            shift = np.where(np.abs(curve) > 1e-9, 0.5 * (a - c) / curve, 0.0)
        offset = np.abs(steps[k] + np.clip(shift, -1, 1) * 0.25)
        out.append(np.where(inside, offset, np.nan))
    return np.concatenate(out) if out else np.zeros(0)


REPEAT_ROTATION_DEG = 4.0
REPEAT_GAMMA = 0.97
REPEAT_JPEG_QUALITY = 85


def _perturbed(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """A slightly rotated, re-exposed, re-compressed copy and the map back."""

    height, width = image.shape[:2]
    forward = cv2.getRotationMatrix2D((width / 2, height / 2), REPEAT_ROTATION_DEG, 1.0)
    copy = cv2.warpAffine(
        image,
        forward,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT,
    )
    copy = np.clip(255.0 * (copy / 255.0) ** REPEAT_GAMMA, 0, 255).astype(np.uint8)
    _, encoded = cv2.imencode(
        ".jpg", copy, [cv2.IMWRITE_JPEG_QUALITY, REPEAT_JPEG_QUALITY]
    )
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR), cv2.invertAffineTransform(forward)


def _ring_lines(extraction, floor: float, back: np.ndarray | None = None):
    lines = []
    for ring in extraction.rings:
        if ring.angular_coverage_fraction < floor:
            continue
        for segment in ring.segments:
            lines.append(
                segment if back is None else segment @ back[:, :2].T + back[:, 2]
            )
    return lines


def _distances(points: np.ndarray, lines) -> np.ndarray:
    """Distance (px) from each point to the nearest of the polylines ``lines``."""

    lines = [line for line in lines if len(line) > 1]
    vertices = np.vstack(lines)
    first = np.cumsum([0] + [len(line) for line in lines[:-1]])
    is_first = np.zeros(len(vertices), bool)
    is_first[first] = True
    is_last = np.roll(is_first, -1)
    origin = np.floor(np.minimum(points.min(axis=0), vertices.min(axis=0))) - 2
    extent = np.ceil(np.maximum(points.max(axis=0), vertices.max(axis=0)) - origin) + 3
    index = _NearestPoints(vertices - origin, (int(extent[1]), int(extent[0])))
    distance, nearest = index.query(points - origin)

    def to_segment(start: np.ndarray, valid: np.ndarray) -> np.ndarray:
        a = vertices[np.clip(start, 0, len(vertices) - 1)]
        b = vertices[np.clip(start + 1, 0, len(vertices) - 1)]
        ab = b - a
        t = np.einsum("ij,ij->i", points - a, ab) / np.maximum(
            np.einsum("ij,ij->i", ab, ab), 1e-12
        )
        d = np.hypot(*(points - a - np.clip(t, 0, 1)[:, None] * ab).T)
        return np.where(valid, d, np.inf)

    nearest = np.maximum(nearest, 0)
    return np.minimum(
        distance,
        np.minimum(
            to_segment(nearest - 1, ~is_first[nearest]),
            to_segment(nearest, ~is_last[nearest]),
        ),
    )


def _consistency_one(task) -> dict:
    path, image_id, model_path, repeat = task
    image = load_image(path, ImageLoadLimits()).working_array
    model = ev2._model(model_path)
    settings = HybridSettings()
    extraction = extract_rings_hybrid(image, model, settings).extraction
    gray = (
        cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    )
    period = float(extraction.period_px or 8.0)
    offsets = [
        centring_offsets(gray, ring.segments, period) for ring in extraction.rings
    ]
    offsets = np.concatenate(offsets) if offsets else np.zeros(0)
    coverage = [float(r.angular_coverage_fraction) for r in extraction.rings]
    row = {
        "image_id": image_id,
        "confirmed": bool(extraction.pattern_found),
        "tracks": len(coverage),
        "tracks_ge80": int(sum(c >= 0.8 for c in coverage)),
        "rings": int(sum(c >= settings.min_ring_coverage for c in coverage)),
        "points": int(len(offsets)),
        "points_off_bright_line": int(np.isnan(offsets).sum()),
        "centring_px": np.round(offsets[~np.isnan(offsets)], 3).tolist(),
    }
    if repeat:
        copy, back = _perturbed(image)
        again = extract_rings_hybrid(copy, model, settings).extraction
        first = _ring_lines(extraction, settings.min_ring_coverage)
        second = _ring_lines(again, settings.min_ring_coverage, back)
        row["repeat_confirmed"] = bool(again.pattern_found)
        row["repeat_tracks_ge80"] = int(
            sum(r.angular_coverage_fraction >= 0.8 for r in again.rings)
        )
        first = [line for line in first if len(line) > 1]
        second = [line for line in second if len(line) > 1]
        if first and second:
            row["repeat_px"] = np.round(
                np.concatenate(
                    [
                        _distances(np.vstack(first), second),
                        _distances(np.vstack(second), first),
                    ]
                ),
                2,
            ).tolist()
    return row


def _consistency_summary(rows: list[dict]) -> dict:
    def stats(values) -> dict | None:
        values = np.asarray(values, float)
        if not len(values):
            return None
        return {
            "points": int(len(values)),
            "median_px": float(np.median(values)),
            "p90_px": float(np.percentile(values, 90)),
            "p95_px": float(np.percentile(values, 95)),
            "within_1px": float(np.mean(values <= 1.0)),
        }

    points = sum(r["points"] for r in rows)
    summary = {
        "photographs": len(rows),
        "confirmed": sum(r["confirmed"] for r in rows),
        "tracks": sum(r["tracks"] for r in rows),
        "tracks_ge80": sum(r["tracks_ge80"] for r in rows),
        "centring": stats([v for r in rows for v in r["centring_px"]]),
        "points_off_bright_line_fraction": (
            sum(r["points_off_bright_line"] for r in rows) / points if points else None
        ),
    }
    repeated = [r for r in rows if "repeat_confirmed" in r]
    if repeated:
        summary["repeatability"] = {
            "perturbation": {
                "rotation_deg": REPEAT_ROTATION_DEG,
                "gamma": REPEAT_GAMMA,
                "jpeg_quality": REPEAT_JPEG_QUALITY,
            },
            "confirmed_both": sum(
                r["confirmed"] and r["repeat_confirmed"] for r in repeated
            ),
            "confirmation_changed": sum(
                r["confirmed"] != r["repeat_confirmed"] for r in repeated
            ),
            "ring_distance": stats(
                [v for r in repeated for v in r.get("repeat_px", [])]
            ),
            "tracks_ge80": sum(r["tracks_ge80"] for r in repeated),
            "repeat_tracks_ge80": sum(r["repeat_tracks_ge80"] for r in repeated),
        }
    return summary


def consistency(args: argparse.Namespace) -> None:
    """Real photographs, no annotation: is each trace on the photograph's own
    bright line, and does a slightly changed copy give the same rings?"""

    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    images = ev2._v1_harness()._image_list(
        Path(args.images), Path(args.manifest) if args.manifest else None
    )
    tasks = [
        (str(p), image_id, args.model, not args.no_repeat) for p, image_id in images
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = sorted(pool.map(_consistency_one, tasks), key=lambda r: r["image_id"])
    groups = {"all": rows}
    if args.split:
        with Path(args.split).open(encoding="utf-8") as f:
            split = {r["image_id"]: r["split"] for r in csv.DictReader(f)}
        for name in sorted(set(split.values())):
            groups[name] = [r for r in rows if split.get(r["image_id"]) == name]
    report = {
        "algorithm": ALGORITHM_VERSION,
        "summary": {name: _consistency_summary(data) for name, data in groups.items()},
    }
    (out / "consistency_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    (out / "consistency_per_image.json").write_text(json.dumps(rows), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))


def _load_rows(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as handle:
        return {row["image_id"]: row for row in csv.DictReader(handle)}


def _coverages(row: dict) -> list[float]:
    raw = row.get("ring_coverage") or "[]"
    try:
        return [float(v) for v in json.loads(raw.replace("'", '"'))]
    except (ValueError, TypeError):
        return []


def _has_tracks(row: dict | None) -> bool:
    return bool(row) and int(float(row.get("retained_rings") or 0)) > 0


def _table(runs: dict[str, dict[str, dict]], ids: list[str]) -> dict:
    table = {}
    for label, rows in runs.items():
        present = [rows.get(i) for i in ids]
        tracked = [r for r in present if _has_tracks(r)]
        coverages = [c for r in tracked for c in _coverages(r)]

        def total(key, data=tracked):
            return float(sum(ev2._number(r.get(key)) or 0 for r in data))

        def median(key, data=tracked):
            return ev2._median([ev2._number(r.get(key)) for r in data])

        table[label] = {
            "images": len(ids),
            "images_with_tracks": len(tracked),
            "retained_rings": total("retained_rings"),
            "rings_ge_80pct_coverage": total("rings_ge_80pct_coverage"),
            "median_track_coverage": float(np.median(coverages)) if coverages else None,
            "visible_length_px": total("visible_length_px"),
            "total_segments": total("total_segments"),
            "suspected_switches": total("suspected_switches"),
            "image_crossings": total("image_crossings"),
            "track_roughness_px": median("track_roughness_px"),
            "on_ridge_fraction": median("on_ridge_fraction"),
            "total_s": median("total_s", [r for r in present if r]),
        }
    return table


def compare(args: argparse.Namespace) -> None:
    split = _load_rows(Path(args.split))
    review = _load_rows(Path(args.review))
    runs = {}
    for spec in args.run:
        label, files = spec.split("=", 1)
        paths = files.split(":")
        rows = _load_rows(Path(paths[0]))
        for extra in paths[1:]:
            # Extra columns (image-space crossings, on-ridge fraction) for runs
            # whose metrics predate them.
            for image_id, row in _load_rows(Path(extra)).items():
                if image_id in rows:
                    rows[image_id].update(
                        {k: v for k, v in row.items() if v not in (None, "")}
                    )
        runs[label] = rows
    v15 = runs[args.v15_label]
    status = {i: r.get("tracking_status", "") for i, r in v15.items()}
    for fallback in args.strategy_a_fallback:
        runs[f"A: v1.5.0, else {fallback}"] = {
            i: (v15[i] if status.get(i) == "TRACKED" else runs[fallback].get(i))
            for i in v15
        }
    ids = sorted(split)
    result = {
        "note": (
            "Proxies without ground truth. The historical holdout was inspected "
            "during earlier development and is not an untouched test set."
        ),
        "all": _table(runs, ids),
    }
    for name in ("development", "heldout"):
        result[name] = _table(runs, [i for i in ids if split[i]["split"] == name])
    result["by_category"] = {}
    for name, keep in CATEGORIES.items():
        chosen = [
            i for i in ids if keep(review[i]["visual_categories"], status.get(i, ""))
        ]
        result["by_category"][name] = _table(runs, chosen)
    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    labels = list(runs)
    print("proxy".ljust(38) + "".join(label[:16].rjust(17) for label in labels))
    for key, title in PROXIES:
        cells = []
        for label in labels:
            value = result["all"][label][key]
            cells.append(
                (
                    "-"
                    if value is None
                    else f"{value:,.3f}"
                    if value < 10
                    else f"{value:,.0f}"
                ).rjust(17)
            )
        print(title.ljust(38) + "".join(cells))
    if args.per_image:
        _per_image(runs, args, ids, review, status, split)


def _per_image(runs, args, ids, review, status, split) -> None:
    """One row per photograph: v1.5.0, v2.0 and v2.1 proxies side by side."""

    new, old_ai, v15 = runs[args.new_label], runs[args.v2_label], runs[args.v15_label]

    def summary(row):
        if not _has_tracks(row):
            return 0, 0.0, 0, 0.0
        cov = _coverages(row)
        return (
            int(float(row["retained_rings"])),
            float(np.median(cov)) if cov else 0.0,
            int(float(row.get("rings_ge_80pct_coverage") or 0)),
            float(row.get("visible_length_px") or 0),
        )

    columns = [
        "image_id",
        "split",
        "visual_categories",
        "v15_status",
        "v15_tracks",
        "v15_median_cov",
        "v15_ge80",
        "v20_tracks",
        "v20_median_cov",
        "v20_ge80",
        "v20_length_px",
        "v21_tracks",
        "v21_median_cov",
        "v21_ge80",
        "v21_length_px",
        "v21_classical_fraction",
        "v21_crossings",
        "v21_switch_proxy",
        "verdict_vs_v15",
        "verdict_vs_v20",
    ]
    rows = []
    for i in ids:
        a, b, c = summary(v15.get(i)), summary(old_ai.get(i)), summary(new.get(i))
        n = new.get(i) or {}

        def verdict(old, ours, length_known: bool):
            # More rings at >= 80 % coverage, or (equal) more traced length by
            # 10 %, is an improvement; the reverse a regression. A proxy only.
            if ours[2] > old[2] or (
                ours[2] == old[2] and length_known and ours[3] > 1.1 * old[3]
            ):
                return "improved"
            if ours[2] < old[2] or (
                ours[2] == old[2] and length_known and ours[3] < 0.9 * old[3]
            ):
                return "regressed"
            return "similar"

        v15_length = ev2._number((v15.get(i) or {}).get("visible_length_px"))
        a = (*a[:3], v15_length or 0.0)
        rows.append(
            {
                "image_id": i,
                "split": split[i]["split"],
                "visual_categories": review[i]["visual_categories"],
                "v15_status": status.get(i, ""),
                "v15_tracks": a[0],
                "v15_median_cov": round(a[1], 3),
                "v15_ge80": a[2],
                "v20_tracks": b[0],
                "v20_median_cov": round(b[1], 3),
                "v20_ge80": b[2],
                "v20_length_px": round(b[3]),
                "v21_tracks": c[0],
                "v21_median_cov": round(c[1], 3),
                "v21_ge80": c[2],
                "v21_length_px": round(c[3]),
                "v21_classical_fraction": n.get("classical_point_fraction", ""),
                "v21_crossings": n.get("image_crossings", ""),
                "v21_switch_proxy": n.get("suspected_switches", ""),
                "verdict_vs_v15": verdict(a, c, v15_length is not None),
                "verdict_vs_v20": verdict(b, c, True),
            }
        )
    with Path(args.per_image).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    for key in ("verdict_vs_v15", "verdict_vs_v20"):
        counts = {
            v: sum(r[key] == v for r in rows)
            for v in ("improved", "similar", "regressed")
        }
        print(key, counts)


# --------------------------------------------------------------------------
# runtime and memory


def _benchmark_worker(task) -> dict:
    import resource

    label, paths, model_path, frozen = task
    if frozen:
        module = ev2._module_from(
            frozen[0],
            f"corneal_screening.image_processing._b_{label.replace('.', '_')}",
        )
        config = load_application_configuration(frozen[1]).experimental
    model = ev2._model(model_path) if model_path else None
    seconds, stages = [], {}
    for path in paths:
        start = time.perf_counter()
        image = load_image(path, ImageLoadLimits()).working_array
        decoded = time.perf_counter()
        if frozen:
            ev2.v1_tracks(module, image, config)
        elif label.startswith("v2.0"):
            extract_rings(image, "ai", model)
        else:
            output = extract_rings_hybrid(image, model)
            for key, value in output.timings_s.items():
                stages.setdefault(key, []).append(value)
        end = time.perf_counter()
        seconds.append(end - decoded)
        stages.setdefault("decode_s", []).append(decoded - start)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "extractor": label,
        "images": len(paths),
        "median_s": float(np.median(seconds)),
        "p95_s": float(np.percentile(seconds, 95)),
        "max_s": float(np.max(seconds)),
        "peak_rss_mib": usage.ru_maxrss / 1024.0,
        "median_stage_s": {k: float(np.median(v)) for k, v in stages.items()},
    }


def benchmark(args: argparse.Namespace) -> None:
    """Sequential runtime and peak RSS, one extractor per fresh process."""

    import os

    paths = sorted(
        p for p in Path(args.images).iterdir() if p.suffix.lower() in {".jpg", ".png"}
    )
    sample = [
        str(p)
        for p in np.random.default_rng(args.seed).permutation(paths)[: args.count]
    ]
    tasks = [("v2.0", sample, args.model, None), ("v2.1", sample, args.model, None)]
    for spec in args.frozen:
        label, module_path, config_path = ev2._frozen(spec)
        tasks.insert(0, (label, sample, None, (module_path, config_path)))
    rows = []
    for task in tasks:
        with ProcessPoolExecutor(max_workers=1) as pool:
            rows.append(pool.submit(_benchmark_worker, task).result())
        print(json.dumps(rows[-1]))
    Path(args.output).write_text(
        json.dumps(
            {
                "cpu_count": os.cpu_count(),
                "opencv_threads": cv2.getNumThreads(),
                "sample_seed": args.seed,
                "sample_size": len(sample),
                "results": rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )


# --------------------------------------------------------------------------
# anti-hardcoding and generalisation checks


def _signature(output) -> dict:
    e = output.extraction
    tracks = _tracks(output)
    return {
        "tracks": len(tracks),
        "points": int(sum(len(s) for t in tracks for s in t)),
        "length": float(sum(r.visible_length_px for r in e.rings)),
        "core": None if e.core_xy is None else [float(v) for v in e.core_xy],
        "all_points": np.vstack([s for t in tracks for s in t])
        if tracks
        else np.zeros((0, 2)),
    }


def _match_fraction(a: np.ndarray, b: np.ndarray, tolerance: float = 1.0) -> float:
    """Fraction of points of ``a`` within ``tolerance`` px of a point of ``b``."""

    if not len(a) or not len(b):
        return float(len(a) == len(b))
    origin = np.floor(np.minimum(a.min(axis=0), b.min(axis=0))) - 2
    extent = np.ceil(np.maximum(a.max(axis=0), b.max(axis=0)) - origin) + 3
    index = _NearestPoints(b - origin, (int(extent[1]), int(extent[0])))
    distance, _ = index.query(a - origin)
    return float(np.mean(distance <= tolerance))


def robustness(args: argparse.Namespace) -> None:
    model = ev2._model(args.model)
    harness = ev2._v1_harness()
    images = harness._image_list(Path(args.images), Path(args.manifest))
    rng = np.random.default_rng(args.seed)
    chosen = [images[i] for i in rng.choice(len(images), args.count, replace=False)]
    report: dict = {"images": [image_id for _, image_id in chosen], "checks": {}}

    def run(image):
        return extract_rings_hybrid(image, model)

    renamed, reordered, rescaled, cropped, rotated, photometric = [], [], [], [], [], []
    with tempfile.TemporaryDirectory() as tmp:
        for path, image_id in chosen:
            image = load_image(path, ImageLoadLimits()).working_array
            base = _signature(run(image))
            # Renamed copy: same bytes under a meaningless name.
            alias = Path(tmp) / f"x{rng.integers(1e9)}.jpg"
            shutil.copyfile(path, alias)
            again = _signature(run(load_image(alias, ImageLoadLimits()).working_array))
            renamed.append(
                bool(
                    again["tracks"] == base["tracks"]
                    and np.array_equal(again["all_points"], base["all_points"])
                )
            )
            # Exact transforms: 180-degree rotation and a crop (pure shift).
            h, w = image.shape[:2]
            rot = _signature(run(np.ascontiguousarray(image[::-1, ::-1])))
            mapped = np.stack(
                [w - 1 - rot["all_points"][:, 0], h - 1 - rot["all_points"][:, 1]], 1
            )
            rotated.append(
                {
                    "image": image_id,
                    "track_ratio": rot["tracks"] / max(base["tracks"], 1),
                    "length_ratio": rot["length"] / max(base["length"], 1),
                    "points_within_1px": _match_fraction(base["all_points"], mapped),
                }
            )
            if base["core"]:
                cx, cy = base["core"]
                dx = int(max(0, min(cx - 0.6 * min(h, w) / 2, w // 5)))
                dy = int(max(0, min(cy - 0.6 * min(h, w) / 2, h // 5)))
                crop = _signature(run(np.ascontiguousarray(image[dy:, dx:])))
                shifted = crop["all_points"] + [dx, dy]
                cropped.append(
                    {
                        "image": image_id,
                        "offset": [dx, dy],
                        "length_ratio": crop["length"] / max(base["length"], 1),
                        "points_within_1px": _match_fraction(
                            base["all_points"], shifted
                        ),
                    }
                )
            for scale in (0.75, 1.25):
                small = cv2.resize(
                    image,
                    None,
                    fx=scale,
                    fy=scale,
                    interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC,
                )
                result = _signature(run(small))
                rescaled.append(
                    {
                        "image": image_id,
                        "scale": scale,
                        "track_ratio": result["tracks"] / max(base["tracks"], 1),
                        "length_ratio_scaled": result["length"]
                        / max(base["length"] * scale, 1),
                        "points_within_1px": _match_fraction(
                            base["all_points"] * scale, result["all_points"], 1.0
                        ),
                    }
                )
            for name, changed in (
                ("brightness_x1.3", np.clip(image.astype(np.float32) * 1.3, 0, 255)),
                ("brightness_x0.7", image.astype(np.float32) * 0.7),
                (
                    "contrast_x0.6",
                    (image.astype(np.float32) - 128) * 0.6 + 128,
                ),
            ):
                result = _signature(run(changed.astype(np.uint8)))
                photometric.append(
                    {
                        "image": image_id,
                        "change": name,
                        "length_ratio": result["length"] / max(base["length"], 1),
                        "points_within_1px": _match_fraction(
                            base["all_points"], result["all_points"]
                        ),
                    }
                )
            reordered.append((image_id, base["tracks"], base["points"]))
    # Shuffled order: the same images in reverse order give identical results.
    again = []
    for path, image_id in reversed(chosen):
        signature = _signature(run(load_image(path, ImageLoadLimits()).working_array))
        again.append((image_id, signature["tracks"], signature["points"]))
    report["checks"]["renamed_identical"] = renamed
    report["checks"]["reverse_order_identical"] = sorted(again) == sorted(reordered)
    report["checks"]["rotated_180"] = rotated
    report["checks"]["cropped"] = cropped
    report["checks"]["rescaled"] = rescaled
    report["checks"]["photometric"] = photometric
    # Negatives: blank, noise, synthetic scenes without a pattern (hair fields,
    # lashes, distractor circles), and a non-eye circular distractor image.
    negatives = {}
    blank = np.full((720, 1280, 3), 128, np.uint8)
    negatives["blank"] = len(run(blank).extraction.rings)
    noise = np.random.default_rng(1).integers(0, 256, (720, 1280, 3), dtype=np.uint8)
    negatives["uniform_noise"] = len(run(noise).extraction.rings)
    circles = np.full((720, 1280, 3), 40, np.uint8)
    for k, (x, y) in enumerate(((300, 300), (800, 400), (1000, 200))):
        for r in range(10, 120, 9 + k):
            cv2.circle(circles, (x, y), r, (220, 220, 220), 2, cv2.LINE_AA)
    cv2.putText(circles, "TEXT 123", (100, 650), 0, 3, (230, 230, 230), 6)
    negatives["drawn_circles_and_text"] = len(run(circles).extraction.rings)
    synthetic_negatives = []
    for index in range(args.synthetic_negatives * 20):
        if len(synthetic_negatives) >= args.synthetic_negatives:
            break
        seed = split_seed("test", 10_000 + index)
        scene = generate_scene(seed, "test", (480, 640), realism=2)
        if scene.has_pattern:
            continue
        synthetic_negatives.append(
            {
                "seed": seed,
                "hair_fields": scene.parameters.get("hair_fields", 0),
                "distractor_circles": scene.parameters.get("distractor_circles", 0),
                "tracks": len(run(scene.image_bgr).extraction.rings),
            }
        )
    negatives["synthetic_no_pattern_realism2"] = synthetic_negatives
    report["checks"]["negatives"] = negatives
    Path(args.output).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {k: v for k, v in report["checks"].items() if k != "negatives"}, default=str
        )[:2000]
    )
    print("negatives", json.dumps(negatives)[:1500])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    syn = commands.add_parser("synthetic")
    syn.add_argument("output")
    syn.add_argument("--count", type=int, default=300)
    syn.add_argument("--start", type=int, default=0)
    syn.add_argument("--model", required=True)
    syn.add_argument("--candidate", action="append", default=[], help="LABEL=ONNX")
    syn.add_argument("--frozen", action="append", default=[])
    syn.add_argument("--realism", type=int, choices=(1, 2), default=1)
    syn.add_argument("--workers", type=int, default=4)
    syn.add_argument(
        "--split",
        choices=("validation", "test"),
        default="test",
        help="validation for development; test only for the final benchmark",
    )
    rl = commands.add_parser("real")
    rl.add_argument("images")
    rl.add_argument("output")
    rl.add_argument("--manifest")
    rl.add_argument("--model", required=True)
    rl.add_argument("--workers", type=int, default=3)
    rl.add_argument("--shuffle-seed", type=int)
    cmp = commands.add_parser("compare")
    cmp.add_argument("output")
    cmp.add_argument("--split", required=True)
    cmp.add_argument("--review", required=True, help="visual category CSV")
    cmp.add_argument("--run", action="append", required=True, help="LABEL=CSV[:CSV]")
    cmp.add_argument("--v15-label", default="v1.5.0")
    cmp.add_argument("--v2-label", default="v2.0")
    cmp.add_argument("--new-label", default="v2.1")
    cmp.add_argument("--strategy-a-fallback", action="append", default=[])
    cmp.add_argument("--per-image")
    bench = commands.add_parser("benchmark")
    bench.add_argument("images")
    bench.add_argument("output")
    bench.add_argument("--model", required=True)
    bench.add_argument("--frozen", action="append", default=[])
    bench.add_argument("--count", type=int, default=30)
    bench.add_argument("--seed", type=int, default=11)
    con = commands.add_parser("consistency")
    con.add_argument("images")
    con.add_argument("output")
    con.add_argument("--manifest")
    con.add_argument("--split", help="CSV with image_id and split columns")
    con.add_argument("--model", required=True)
    con.add_argument("--workers", type=int, default=3)
    con.add_argument("--no-repeat", action="store_true")
    rob = commands.add_parser("robustness")
    rob.add_argument("images")
    rob.add_argument("output")
    rob.add_argument("--manifest", required=True)
    rob.add_argument("--model", required=True)
    rob.add_argument("--count", type=int, default=8)
    rob.add_argument("--seed", type=int, default=5)
    rob.add_argument("--synthetic-negatives", type=int, default=20)
    args = parser.parse_args()
    {
        "synthetic": synthetic,
        "real": real,
        "compare": compare,
        "benchmark": benchmark,
        "robustness": robustness,
        "consistency": consistency,
    }[args.command](args)


if __name__ == "__main__":
    main()
