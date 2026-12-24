"""Compare ring extractors on synthetic ground truth and real photographs.

``synthetic`` scores every extractor against exact synthetic centrelines on
the held-out *test* split (seeds disjoint from training and validation; it
also contains the "swirl" deformation family never seen in training)::

    python scripts/evaluate_v2.py synthetic OUT --count 300 \
        --model models/ring_unet.onnx \
        --frozen v1.3.0=FILE.py:CONFIG.yaml --frozen v1.5.0=FILE.py:CONFIG.yaml

``real`` runs v2 on a folder of photographs (read-only), writes proxy
metrics computed with the *same* functions used for v1.x
(``scripts/evaluate_real_images.py``), high-resolution visualisations and
track JSON::

    python scripts/evaluate_v2.py real IMAGES OUT --manifest CSV --model M.onnx

``compare`` tabulates the proxies of several runs by development and holdout
split::

    python scripts/evaluate_v2.py compare OUT.json --split split.csv \
        --run v1.5.0=metrics.csv:extras.csv --run v2.0-ai=OUT/metrics.csv

All real-image figures are proxies without ground truth. Outputs contain
photographs and belong under the Git-ignored ``artifacts/`` directory.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
import tracemalloc
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace

import cv2
import numpy as np

from corneal_screening.config import load_application_configuration
from corneal_screening.contracts import CentreStatus
from corneal_screening.image_processing.image_io import ImageLoadLimits, load_image
from corneal_screening.ring_extraction.evaluation import crossing_count, score_tracks
from corneal_screening.ring_extraction.extractor import extract_rings
from corneal_screening.ring_extraction.segmentation import RingSegmentationModel
from corneal_screening.ring_extraction.synthetic import generate_scene, split_seed

ROOT = Path(__file__).resolve().parents[1]
_MODEL_CACHE: dict[str, RingSegmentationModel] = {}


def _module_from(path: str, name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _v1_harness() -> ModuleType:
    return _module_from(str(ROOT / "scripts/evaluate_real_images.py"), "_v1_eval")


def _model(path: str | None) -> RingSegmentationModel | None:
    if path is None:
        return None
    if path not in _MODEL_CACHE:
        _MODEL_CACHE[path] = RingSegmentationModel.load(path)
    return _MODEL_CACHE[path]


# --------------------------------------------------------------------------
# adapters: every extractor -> list of tracks (list of observed polylines)


def v1_tracks(module: ModuleType, image: np.ndarray, config):
    centre = module.estimate_centre(image, config)
    if centre.status is not CentreStatus.DETECTED:
        return [], None, None
    polar = module.sample_polar(image, centre, config)
    candidates = module.detect_ring_candidates(polar, config)
    tracking = module.track_ring_candidates(candidates, config)
    angles = np.radians(np.asarray(tracking.angle_samples_deg or [], float))
    tracks = []
    for ring in tracking.rings:
        radii = np.array([np.nan if r is None else r for r in ring.radii_px], float)
        points = np.stack(
            [
                centre.x_px + radii * np.cos(angles),
                centre.y_px + radii * np.sin(angles),
            ],
            axis=1,
        )
        observed = ~np.isnan(radii)
        polylines, current = [], []
        for index in range(len(radii)):
            if observed[index]:
                current.append(points[index])
            elif current:
                polylines.append(np.array(current))
                current = []
        if current:
            if polylines and observed[0] and observed[-1]:
                polylines[0] = np.vstack([np.array(current), polylines[0]])
            else:
                polylines.append(np.array(current))
        tracks.append(polylines)
    return tracks, (centre.x_px, centre.y_px), tracking


def v2_tracks(output):
    return [list(ring.segments) for ring in output.extraction.rings]


def _frozen(spec: str) -> tuple[str, str, str]:
    label, files = spec.split("=", 1)
    module_path, config_path = files.split(":", 1)
    return label, module_path, config_path


# --------------------------------------------------------------------------
# synthetic ground-truth comparison


def _synthetic_one(task) -> list[dict]:
    index, model_path, frozen = task
    seed = split_seed("test", index)
    rng = np.random.default_rng(seed + 99)
    size = (int(rng.integers(300, 641)), int(rng.integers(300, 641)))
    scene = generate_scene(seed, "test", size)
    params = scene.parameters
    common = {
        "index": index,
        "seed": seed,
        "height": size[0],
        "width": size[1],
        "has_pattern": scene.has_pattern,
        "deformations": "|".join(params["deformations"]) or "none",
        "irregular": any(
            d in params["deformations"]
            for d in ("local_bumps", "sector_irregular", "swirl")
        ),
        "held_out_family": "swirl" in params["deformations"],
        "occluded": bool(scene.occlusion_mask.any()),
        "off_axis": params["pattern_offset_fraction"] >= 0.25,
        "period_px": params["period_px"],
        "jpeg_quality": params["jpeg_quality"],
    }
    rows = []
    extractors = [("v2.0-ai", "ai"), ("v2.0-classical", "classical")]
    for label, detector in extractors:
        if detector == "ai" and model_path is None:
            continue
        start = time.perf_counter()
        output = extract_rings(scene.image_bgr, detector, _model(model_path))
        elapsed = time.perf_counter() - start
        rows.append(
            {
                **common,
                "extractor": label,
                "pattern_found": output.extraction.pattern_found,
                "seconds": elapsed,
                **score_tracks(v2_tracks(output), scene),
            }
        )
    for label, module_path, config_path in frozen:
        module = _module_from(
            module_path,
            f"corneal_screening.image_processing._f_{label.replace('.', '_')}",
        )
        config = load_application_configuration(config_path).experimental
        start = time.perf_counter()
        try:
            tracks, _, _ = v1_tracks(module, scene.image_bgr, config)
        except (ValueError, cv2.error):
            tracks = []
        elapsed = time.perf_counter() - start
        rows.append(
            {
                **common,
                "extractor": label,
                "pattern_found": bool(tracks),
                "seconds": elapsed,
                **score_tracks(tracks, scene),
            }
        )
    return rows


def _summarise(rows: list[dict]) -> dict:
    def stats(subset):
        positive = [r for r in subset if r["has_pattern"]]
        negative = [r for r in subset if not r["has_pattern"]]

        def mean(key, data):
            values = [r[key] for r in data if r[key] is not None]
            return float(np.mean(values)) if values else None

        visible = sum(r["gt_rings_visible"] for r in positive)
        return {
            "scenes": len(subset),
            "positive_scenes": len(positive),
            "mean_precision": mean("precision", positive),
            "mean_recall": mean("recall", positive),
            "mean_f1": mean(
                "f1",
                [
                    {**r, "f1": r["f1"] if r["f1"] is not None else 0.0}
                    for r in positive
                ],
            ),
            "mean_dice": mean("dice", positive),
            "mean_iou": mean("iou", positive),
            "mean_error_px": mean("mean_error_px", positive),
            "median_error_px": mean("median_error_px", positive),
            "p95_error_px": mean("p95_error_px", positive),
            "ring_recovery_rate": (
                sum(r["gt_rings_recovered"] for r in positive) / visible
                if visible
                else None
            ),
            "identity_switches_per_scene": mean("identity_switches", positive),
            "mean_instance_purity": mean("mean_instance_purity", positive),
            "false_positive_tracks_per_scene": mean("false_positive_tracks", positive),
            "missed_segments_per_scene": mean("missed_visible_segments", positive),
            "negative_scenes_with_tracks": sum(r["tracks"] > 0 for r in negative),
            "negative_scenes": len(negative),
            "median_seconds": float(np.median([r["seconds"] for r in subset]))
            if subset
            else None,
        }

    summary = {}
    for extractor in sorted({r["extractor"] for r in rows}):
        data = [r for r in rows if r["extractor"] == extractor]
        summary[extractor] = {
            "all": stats(data),
            "irregular": stats([r for r in data if r["irregular"]]),
            "held_out_swirl": stats([r for r in data if r["held_out_family"]]),
            "occluded": stats([r for r in data if r["occluded"]]),
            "off_axis": stats([r for r in data if r["off_axis"]]),
            "regular_unoccluded": stats(
                [
                    r
                    for r in data
                    if not r["irregular"] and not r["occluded"] and not r["off_axis"]
                ]
            ),
        }
    return summary


def synthetic(args: argparse.Namespace) -> None:
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    frozen = [_frozen(spec) for spec in args.frozen]
    tasks = [(index, args.model, frozen) for index in range(args.count)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = [row for result in pool.map(_synthetic_one, tasks) for row in result]
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (out / "synthetic_scores.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    summary = _summarise(rows)
    (out / "synthetic_summary.json").write_text(json.dumps(summary, indent=2))
    for extractor, groups in summary.items():
        a = groups["all"]
        print(
            f"{extractor:16s} F1 {a['mean_f1']:.3f} P {a['mean_precision'] or 0:.3f} "
            f"R {a['mean_recall'] or 0:.3f} "
            f"err {a['mean_error_px'] or float('nan'):.3f}px "
            f"rec {a['ring_recovery_rate'] or 0:.3f} "
            f"sw {a['identity_switches_per_scene'] or 0:.2f} "
            f"neg-FP {a['negative_scenes_with_tracks']}/{a['negative_scenes']} "
            f"t {a['median_seconds']:.2f}s"
        )


# --------------------------------------------------------------------------
# real images: proxies with the v1.x metric code, plus fidelity proxies


def polar_binned(tracks, reference, bins: int = 360):
    """Median radius of each track per 1-degree bin about ``reference``."""

    rings = []
    for track in tracks:
        radii = [None] * bins
        if not track:
            rings.append(SimpleNamespace(radii_px=radii))
            continue
        points = np.vstack(track)
        offset = points - np.asarray(reference)
        angle = (np.degrees(np.arctan2(offset[:, 1], offset[:, 0])) % 360).astype(
            int
        ) % bins
        radius = np.hypot(*offset.T)
        for b in np.unique(angle):
            radii[b] = float(np.median(radius[angle == b]))
        rings.append(SimpleNamespace(radii_px=radii, mean=float(np.mean(radius))))
    order = (
        np.argsort(
            [
                np.nanmean([r if r is not None else np.nan for r in ring.radii_px])
                for ring in rings
            ]
        )
        if rings
        else []
    )
    return SimpleNamespace(rings=[rings[i] for i in order])


def on_ridge_fraction(gray: np.ndarray, tracks) -> float | None:
    """Fraction of observed points within 1 px of an intensity maximum across the track.

    Uses the photograph only (Gaussian sigma 1), not any extractor's map.
    """

    smooth = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), 1.0)
    hits = total = 0
    for track in tracks:
        for line in track:
            if len(line) < 3:
                continue
            tangent = np.gradient(line, axis=0)
            tangent /= np.linalg.norm(tangent, axis=1, keepdims=True) + 1e-9
            normal = np.stack([-tangent[:, 1], tangent[:, 0]], axis=1)
            offsets = np.arange(-3.0, 3.01, 0.25)
            probe = line[:, None, :] + normal[:, None, :] * offsets[None, :, None]
            values = cv2.remap(
                smooth,
                probe[..., 0].astype(np.float32),
                probe[..., 1].astype(np.float32),
                cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REPLICATE,
            )
            peak = offsets[np.argmax(values, axis=1)]
            hits += int(np.sum(np.abs(peak) <= 1.0))
            total += len(line)
    return hits / total if total else None


def _real_one(task) -> dict:
    path, image_id, model_path, out = task
    from corneal_screening.ring_extraction.visualize import render_review

    harness = _v1_harness()
    loaded = load_image(path, ImageLoadLimits())
    image = loaded.working_array
    tracemalloc.start()
    start = time.perf_counter()
    output = extract_rings(
        image, "ai" if model_path else "classical", _model(model_path)
    )
    elapsed = time.perf_counter() - start
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    extraction = output.extraction
    tracks = v2_tracks(output)
    gray = (
        cv2.cvtColor(image[:, :, :3], cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    )
    row = {
        "image_id": image_id,
        "sha256": loaded.original_sha256,
        "algorithm": "experimental-v2.0.0",
        "detector": output.detector,
        "model_sha256": output.model_sha256 or "",
        "pattern_found": extraction.pattern_found,
        "failure_reason": extraction.failure_reason or "",
        "core_x_px": extraction.core_xy[0] if extraction.core_xy else None,
        "core_y_px": extraction.core_xy[1] if extraction.core_xy else None,
        "period_px": extraction.period_px,
        "visible_length_px": sum(r.visible_length_px for r in extraction.rings),
        "inferred_length_px": sum(r.inferred_length_px for r in extraction.rings),
        "closed_rings": sum(r.closed for r in extraction.rings),
        "ambiguous_ends": len(extraction.ambiguous_ends_xy),
        "rejected_links": len(extraction.rejected_links),
        "image_crossings": crossing_count(tracks),
        "on_ridge_fraction": on_ridge_fraction(gray, tracks),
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
        "total_s": round(elapsed, 4),
        "peak_python_mib": round(peak / 2**20, 1),
    }
    if extraction.core_xy is not None and tracks:
        row.update(harness.image_metrics(polar_binned(tracks, extraction.core_xy), 1.0))
    else:
        row.update(harness.image_metrics(SimpleNamespace(rings=[]), 1.0))
    out_dir = Path(out)
    render_review(image, output, out_dir / "panels" / f"{image_id}", image_id)
    (out_dir / "tracks" / f"{image_id}.json").write_text(
        json.dumps(extraction_to_json(output)), encoding="utf-8"
    )
    return row


def extraction_to_json(output) -> dict:
    e = output.extraction
    return {
        "algorithm": "experimental-v2.0.0",
        "detector": output.detector,
        "model_sha256": output.model_sha256,
        "pattern_found": e.pattern_found,
        "failure_reason": e.failure_reason,
        "core_xy": e.core_xy,
        "period_px": e.period_px,
        "identity_note": (
            "Ordered indices are by mean distance from the pattern core; "
            "physical Placido ring identity is not established."
        ),
        "rings": [
            {
                "ordered_index": r.ordered_index,
                "closed": r.closed,
                "visible_length_px": r.visible_length_px,
                "inferred_length_px": r.inferred_length_px,
                "angular_coverage_fraction": r.angular_coverage_fraction,
                "mean_distance_from_core_px": r.mean_distance_from_core_px,
                "mean_probability": r.mean_probability,
                "mean_uncertainty": r.mean_uncertainty,
                "observed_segments_xy": [np.round(s, 3).tolist() for s in r.segments],
                "inferred_links": [
                    {"start_xy": k.start_xy, "end_xy": k.end_xy, "gap_px": k.gap_px}
                    for k in r.links
                ],
            }
            for r in e.rings
        ],
        "ambiguous_ends_xy": e.ambiguous_ends_xy,
        "diagnostics": e.diagnostics,
        "timings_s": output.timings_s,
    }


def real(args: argparse.Namespace) -> None:
    out = Path(args.output)
    (out / "panels").mkdir(parents=True, exist_ok=True)
    (out / "tracks").mkdir(parents=True, exist_ok=True)
    harness = _v1_harness()
    images = harness._image_list(
        Path(args.images), Path(args.manifest) if args.manifest else None
    )
    if args.shuffle_seed is not None:
        np.random.default_rng(args.shuffle_seed).shuffle(images)
    tasks = [(str(path), image_id, args.model, str(out)) for path, image_id in images]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(_real_one, tasks))
    rows.sort(key=lambda row: row["image_id"])
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    (out / "run.json").write_text(
        json.dumps(
            {
                "algorithm": "experimental-v2.0.0",
                "detector": "ai" if args.model else "classical",
                "model": args.model,
                "image_count": len(rows),
            },
            indent=2,
        )
    )
    print(f"{len(rows)} images -> {out}")


def v1_real_extras(args: argparse.Namespace) -> None:
    """Image-space crossings and on-ridge fraction for stored v1.x track JSON."""

    harness = _v1_harness()
    images = dict(
        (image_id, path)
        for path, image_id in harness._image_list(
            Path(args.images), Path(args.manifest)
        )
    )
    rows = []
    for track_file in sorted(Path(args.run, "tracks").glob("*.json")):
        image_id = track_file.stem
        data = json.loads(track_file.read_text())
        centre = data["centre"]
        tracking = data["ring_tracking"]
        tracks = []
        if centre["status"] == "DETECTED" and tracking.get("angle_samples_deg"):
            angles = np.radians(np.array(tracking["angle_samples_deg"], float))
            for ring in tracking["rings"]:
                radii = np.array(
                    [np.nan if r is None else r for r in ring["radii_px"]], float
                )
                pts = np.stack(
                    [
                        centre["x_px"] + radii * np.cos(angles),
                        centre["y_px"] + radii * np.sin(angles),
                    ],
                    axis=1,
                )
                observed = ~np.isnan(radii)
                lines, current = [], []
                for i in range(len(radii)):
                    if observed[i]:
                        current.append(pts[i])
                    elif current:
                        lines.append(np.array(current))
                        current = []
                if current:
                    lines.append(np.array(current))
                tracks.append(lines)
        gray = cv2.cvtColor(
            load_image(images[image_id], ImageLoadLimits()).working_array[:, :, :3],
            cv2.COLOR_BGR2GRAY,
        )
        rows.append(
            {
                "image_id": image_id,
                "image_crossings": crossing_count(tracks),
                "on_ridge_fraction": on_ridge_fraction(gray, tracks),
                "visible_length_px": float(
                    sum(
                        np.sum(np.hypot(*np.diff(line, axis=0).T))
                        for t in tracks
                        for line in t
                        if len(line) > 1
                    )
                ),
            }
        )
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} rows -> {output}")


def _benchmark_worker(task) -> dict:
    """Time one extractor on images sequentially, in its own process."""

    import resource

    label, paths, model_path, frozen = task
    if frozen:
        module = _module_from(
            frozen[0],
            f"corneal_screening.image_processing._b_{label.replace('.', '_')}",
        )
        config = load_application_configuration(frozen[1]).experimental
    seconds = []
    for path in paths:
        image = load_image(path, ImageLoadLimits()).working_array
        start = time.perf_counter()
        if frozen:
            v1_tracks(module, image, config)
        else:
            extract_rings(
                image, "ai" if model_path else "classical", _model(model_path)
            )
        seconds.append(time.perf_counter() - start)
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "extractor": label,
        "images": len(paths),
        "median_s": float(np.median(seconds)),
        "p95_s": float(np.percentile(seconds, 95)),
        "max_s": float(np.max(seconds)),
        "peak_rss_mib": usage.ru_maxrss / 1024.0,
    }


def benchmark(args: argparse.Namespace) -> None:
    """Sequential runtime and peak memory on a seeded sample, one extractor
    per fresh process, one process at a time (run on an otherwise idle
    machine)."""

    import os

    paths = sorted(
        p for p in Path(args.images).iterdir() if p.suffix.lower() in {".jpg", ".png"}
    )
    rng = np.random.default_rng(args.seed)
    sample = [str(p) for p in rng.permutation(paths)[: args.count]]
    tasks = [("v2-classical", sample, None, None)]
    if args.model:
        tasks.insert(0, ("v2-ai", sample, args.model, None))
    for spec in args.frozen:
        label, module_path, config_path = _frozen(spec)
        tasks.append((label, sample, None, (module_path, config_path)))
    rows = []
    for task in tasks:
        with ProcessPoolExecutor(max_workers=1) as pool:
            rows.append(pool.submit(_benchmark_worker, task).result())
        print(json.dumps(rows[-1]))
    result = {
        "cpu_count": os.cpu_count(),
        "opencv_threads": cv2.getNumThreads(),
        "sample_seed": args.seed,
        "results": rows,
    }
    Path(args.output).write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"-> {args.output}")


def _number(value: str | None) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return None if np.isnan(number) else number


def _median(values) -> float | None:
    values = [v for v in values if v is not None]
    return float(np.median(values)) if values else None


def compare(args: argparse.Namespace) -> None:
    """Summarise real-photograph proxies of several runs per split."""
    split = {
        row["image_id"]: row["split"]
        for row in csv.DictReader(Path(args.split).open(encoding="utf-8"))
    }
    summary: dict[str, dict] = {}
    for spec in args.run:
        label, _, paths = spec.partition("=")
        metrics_path, _, extras_path = paths.partition(":")
        rows = {
            row["image_id"]: row
            for row in csv.DictReader(Path(metrics_path).open(encoding="utf-8"))
        }
        if extras_path:
            for row in csv.DictReader(Path(extras_path).open(encoding="utf-8")):
                rows.get(row["image_id"], {}).update(row)
        summary[label] = {}
        for group in ("all", "development", "heldout"):
            data = [
                row
                for image_id, row in sorted(rows.items())
                if group == "all" or split.get(image_id) == group
            ]
            v2 = "pattern_found" in data[0]
            found = [
                row
                for row in data
                if (
                    row["pattern_found"] == "True"
                    if v2
                    else row["tracking_status"] == "TRACKED"
                )
            ]

            def total(key, subset=data):
                return sum(_number(row.get(key)) or 0 for row in subset)

            summary[label][group] = {
                "images": len(data),
                "v1_centres_accepted": None
                if v2
                else sum(row["centre_status"] == "DETECTED" for row in data),
                "images_with_rings": len(found),
                "retained_ring_tracks": int(total("retained_rings")),
                "tracks_ge_80pct_coverage": int(total("rings_ge_80pct_coverage")),
                "suspected_switches_polar_proxy": int(total("suspected_switches")),
                "order_violations": int(total("order_violations")),
                "image_space_crossings": int(total("image_crossings")),
                "visible_traced_length_px": round(total("visible_length_px")),
                "inferred_bridge_length_px": round(total("inferred_length_px"))
                if v2
                else None,
                "median_on_ridge_fraction": _median(
                    _number(row.get("on_ridge_fraction")) for row in found
                ),
                "median_track_roughness_px": _median(
                    _number(row.get("track_roughness_px")) for row in found
                ),
                "median_mean_coverage": _median(
                    _number(row.get("mean_ring_coverage")) for row in found
                ),
                "median_seconds": _median(_number(row.get("total_s")) for row in data),
                "peak_python_mib": max(
                    (_number(row.get("peak_python_mib")) or 0 for row in data),
                    default=None,
                )
                or None,
            }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    keys = list(next(iter(summary.values()))["all"])
    for group in ("all", "development", "heldout"):
        print(f"== {group}")
        print("metric".ljust(32) + "".join(label.rjust(16) for label in summary))
        for key in keys:
            cells = []
            for label in summary:
                value = summary[label][group][key]
                cells.append(
                    "-"
                    if value is None
                    else (f"{value:.3f}" if isinstance(value, float) else str(value))
                )
            print(key.ljust(32) + "".join(cell.rjust(16) for cell in cells))
    print(f"-> {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    syn = commands.add_parser("synthetic")
    syn.add_argument("output")
    syn.add_argument("--count", type=int, default=300)
    syn.add_argument("--model")
    syn.add_argument(
        "--frozen", action="append", default=[], help="LABEL=module.py:config.yaml"
    )
    syn.add_argument("--workers", type=int, default=6)
    rl = commands.add_parser("real")
    rl.add_argument("images")
    rl.add_argument("output")
    rl.add_argument("--manifest")
    rl.add_argument("--model")
    rl.add_argument("--workers", type=int, default=4)
    rl.add_argument("--shuffle-seed", type=int)
    ex = commands.add_parser("v1-extras")
    ex.add_argument("run")
    ex.add_argument("images")
    ex.add_argument("--manifest", required=True)
    ex.add_argument("--output", required=True, help="CSV path (never inside RUN)")
    cmp = commands.add_parser("compare")
    cmp.add_argument("output", help="JSON summary path")
    cmp.add_argument("--split", required=True, help="audit split.csv")
    cmp.add_argument(
        "--run", action="append", required=True, help="LABEL=metrics.csv[:extras.csv]"
    )
    bench = commands.add_parser("benchmark")
    bench.add_argument("images")
    bench.add_argument("output", help="JSON path")
    bench.add_argument("--model")
    bench.add_argument("--frozen", action="append", default=[])
    bench.add_argument("--count", type=int, default=30)
    bench.add_argument("--seed", type=int, default=11)
    arguments = parser.parse_args()
    {
        "synthetic": synthetic,
        "real": real,
        "v1-extras": v1_real_extras,
        "compare": compare,
        "benchmark": benchmark,
    }[arguments.command](arguments)


if __name__ == "__main__":
    main()
