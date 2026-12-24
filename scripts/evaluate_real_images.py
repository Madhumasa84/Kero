"""Evaluate an experimental ring-extraction algorithm on a local image folder.

The script is a local engineering harness. It reads images without modifying
them, runs the experimental stages directly (bypassing request metadata) and
writes per-image metrics plus review panels to an output directory that should
live under the Git-ignored ``artifacts/`` folder. Nothing is uploaded.

``run`` evaluates one algorithm module (default: the installed package; use
``--algorithm`` to load a frozen copy of ``experimental.py``) with one
configuration file. ``compare`` combines two finished runs into a table and
side-by-side images. All metrics are proxies computed without ground truth;
they describe the extracted tracks and are not accuracy measurements.

Examples::

    python scripts/evaluate_real_images.py run IMAGES OUT/baseline \
        --algorithm frozen/experimental.py --config frozen/application.yaml
    python scripts/evaluate_real_images.py run IMAGES OUT/improved
    python scripts/evaluate_real_images.py compare OUT/baseline OUT/improved OUT/cmp
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import ModuleType

import cv2
import numpy as np

from corneal_screening.config import load_application_configuration
from corneal_screening.contracts import CentreStatus, ExperimentalConfiguration
from corneal_screening.image_processing.image_io import ImageLoadLimits, load_image

ROOT = Path(__file__).resolve().parents[1]
# A change of more than this between consecutive observations of one track is
# counted as a suspected switch to a neighbouring ring (a proxy, not an error).
SWITCH_STEP_PX = 2.5
PANEL_TILE = 480
TRACK_COLOURS = [
    (255, 64, 64),
    (64, 200, 64),
    (64, 128, 255),
    (0, 220, 255),
    (255, 0, 255),
    (255, 255, 0),
    (0, 140, 255),
    (180, 105, 255),
    (128, 255, 128),
    (255, 160, 122),
    (200, 200, 200),
    (60, 180, 180),
]


def _load_algorithm(path: str | None) -> ModuleType:
    if path is None:
        from corneal_screening.image_processing import experimental

        return experimental
    # Load inside the package so the frozen copy's relative imports resolve.
    name = "corneal_screening.image_processing._evaluated_" + Path(path).stem
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise SystemExit(f"Cannot load algorithm module {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _configuration(path: str | None) -> ExperimentalConfiguration:
    config_path = Path(path) if path else ROOT / "configs/application.yaml"
    return load_application_configuration(config_path).experimental


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Circular runs of True as (start, length)."""

    count = len(mask)
    if mask.all():
        return [(0, count)]
    if not mask.any():
        return []
    start = int(np.argmin(mask))  # begin scanning at a False entry
    runs: list[tuple[int, int]] = []
    length = 0
    for offset in range(1, count + 1):
        index = (start + offset) % count
        if mask[index]:
            length += 1
        elif length:
            runs.append(((index - length) % count, length))
            length = 0
    if length:
        runs.append(((start + 1 + count - length) % count, length))
    return runs


def ring_metrics(radii: list[float | None], degrees_per_sample: float) -> dict:
    """Continuity proxies for one retained track."""

    values = np.array([np.nan if r is None else r for r in radii], dtype=float)
    observed = ~np.isnan(values)
    gaps = _runs(~observed)
    indices = np.flatnonzero(observed)
    switches = 0
    if len(indices) > 1:
        ordered = np.append(indices, indices[0] + len(values))
        for left, right in zip(ordered[:-1], ordered[1:], strict=True):
            step = abs(values[right % len(values)] - values[left])
            missing = right - left - 1
            if step > SWITCH_STEP_PX + 0.5 * missing:
                switches += 1
    return {
        "coverage": float(observed.mean()),
        "segments": len(_runs(observed)),
        "longest_gap_deg": max((g for _, g in gaps), default=0) * degrees_per_sample,
        "suspected_switches": switches,
        "mean_radius_px": float(np.nanmean(values)),
    }


def image_metrics(tracking, degrees_per_sample: float) -> dict:
    rings = tracking.rings
    per_ring = [ring_metrics(ring.radii_px, degrees_per_sample) for ring in rings]
    radii = np.array(
        [[np.nan if r is None else r for r in ring.radii_px] for ring in rings],
        dtype=float,
    ).reshape(len(rings), -1 if rings else 0)
    # Two rings never cross. For each pair of tracks, count the shared angles
    # where their radial order disagrees with the pair's majority order or the
    # radii nearly coincide (< 1 px). Pairing by shared angle, not by mean
    # radius, keeps fragments of an eccentric pattern from counting falsely.
    order_violations = 0
    for first in range(len(radii)):
        for second in range(first + 1, len(radii)):
            both = ~np.isnan(radii[first]) & ~np.isnan(radii[second])
            if not both.any():
                continue
            difference = radii[second][both] - radii[first][both]
            majority = 1.0 if np.sum(difference > 0) >= np.sum(difference < 0) else -1.0
            order_violations += int(
                np.sum((difference * majority < 0) | (np.abs(difference) < 1.0))
            )
    pair_cv: list[float] = []
    for inner, outer in zip(radii[:-1], radii[1:], strict=True):
        both = ~np.isnan(inner) & ~np.isnan(outer)
        gap = outer[both] - inner[both]
        if len(gap) >= 10 and np.mean(gap) > 0:
            pair_cv.append(float(np.std(gap) / np.mean(gap)))
    means = [m["mean_radius_px"] for m in per_ring]
    spacing = np.diff(means) if len(means) > 1 else np.array([])
    # A closed ring returns to its starting radius at 360 degrees; a track whose
    # ends near the seam differ by over half a ring spacing has changed ring.
    half_spacing = 0.5 * (float(np.median(spacing)) if len(spacing) else 9.0)
    open_rings = 0
    for track in radii:
        head = track[:6][~np.isnan(track[:6])]
        tail = track[-6:][~np.isnan(track[-6:])]
        if len(head) and len(tail) and abs(head[0] - tail[-1]) > half_spacing:
            open_rings += 1
    # Mean absolute second difference between consecutive observations: track
    # roughness, which includes compression artefacts and pixel quantisation.
    second = np.abs(radii[:, :-2] - 2 * radii[:, 1:-1] + radii[:, 2:])
    second = second[~np.isnan(second)]
    cells = radii.size
    return {
        "retained_rings": len(rings),
        "ring_coverage": [round(m["coverage"], 3) for m in per_ring],
        "ring_mean_radii_px": [round(m["mean_radius_px"], 2) for m in per_ring],
        "mean_ring_coverage": float(np.mean([m["coverage"] for m in per_ring]))
        if per_ring
        else None,
        "rings_ge_80pct_coverage": sum(m["coverage"] >= 0.8 for m in per_ring),
        "missing_cell_fraction": float(np.isnan(radii).sum() / cells)
        if cells
        else None,
        "total_segments": sum(m["segments"] for m in per_ring),
        "max_gap_deg": max((m["longest_gap_deg"] for m in per_ring), default=None),
        "suspected_switches": sum(m["suspected_switches"] for m in per_ring),
        "order_violations": order_violations,
        "open_rings": open_rings,
        "track_roughness_px": float(second.mean()) if second.size else None,
        "mean_spacing_px": float(np.mean(spacing)) if len(spacing) else None,
        "spacing_cv": float(np.std(spacing) / np.mean(spacing))
        if len(spacing) > 1 and np.mean(spacing) > 0
        else None,
        "median_angular_spacing_cv": float(np.median(pair_cv)) if pair_cv else None,
        "innermost_radius_px": means[0] if means else None,
        "outermost_radius_px": means[-1] if means else None,
    }


def _crop_box(centre_xy, extent: float, shape) -> tuple[int, int, int, int]:
    half = max(60.0, extent * 1.25)
    x0 = int(max(0, centre_xy[0] - half))
    y0 = int(max(0, centre_xy[1] - half))
    x1 = int(min(shape[1], centre_xy[0] + half))
    y1 = int(min(shape[0], centre_xy[1] + half))
    return x0, y0, x1, y1


def _tile(image: np.ndarray, title: str) -> np.ndarray:
    height, width = image.shape[:2]
    scale = PANEL_TILE / max(height, width)
    resized = cv2.resize(
        image,
        (max(1, round(width * scale)), max(1, round(height * scale))),
        interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_NEAREST,
    )
    tile = np.full((PANEL_TILE + 28, PANEL_TILE, 3), 32, np.uint8)
    tile[28 : 28 + resized.shape[0], : resized.shape[1]] = resized
    cv2.putText(
        tile, title, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1
    )
    return tile


def _point(centre, angle_deg: float, radius: float, origin=(0, 0), scale=1.0):
    radians = np.deg2rad(angle_deg)
    return (
        round((centre[0] + radius * np.cos(radians) - origin[0]) * scale),
        round((centre[1] + radius * np.sin(radians) - origin[1]) * scale),
    )


def render_panel(
    image: np.ndarray, centre, polar, candidates, tracking, label: str
) -> np.ndarray:
    """Six-tile review panel: original, centre, overlay, polar, tracks, gaps."""

    base = (
        image[:, :, :3].copy()
        if image.ndim == 3
        else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    )
    detected = centre.status is CentreStatus.DETECTED
    diagnostics = centre.diagnostics
    cxy = (
        (centre.x_px, centre.y_px)
        if detected
        else (
            (diagnostics.candidate_x_px, diagnostics.candidate_y_px)
            if diagnostics and diagnostics.candidate_x_px is not None
            else None
        )
    )
    radii_all = [r.mean_radius_px for r in tracking.rings]
    support = diagnostics.supporting_bright_ring_radii_px if diagnostics else []
    extent = max([*radii_all, *support, 80.0])
    overview = base.copy()
    if cxy is not None:
        box = _crop_box(cxy, extent, base.shape)
        cv2.rectangle(overview, box[:2], box[2:], (0, 255, 255), 4)
        cv2.drawMarker(
            overview,
            (round(cxy[0]), round(cxy[1])),
            (0, 255, 255) if detected else (0, 0, 255),
            cv2.MARKER_CROSS,
            60,
            5,
        )
    else:
        box = (0, 0, base.shape[1], base.shape[0])
    x0, y0, x1, y1 = box
    crop = base[y0:y1, x0:x1]
    zoom = PANEL_TILE / max(1, max(crop.shape[:2]))
    crop_big = cv2.resize(
        crop, (round(crop.shape[1] * zoom), round(crop.shape[0] * zoom))
    )
    centre_view = crop_big.copy()
    overlay_view = crop_big.copy()
    track_view = (
        cv2.cvtColor(cv2.cvtColor(crop_big, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
        * 0.6
    ).astype(np.uint8)
    gap_view = track_view.copy()
    if cxy is not None:
        marker = _point(cxy, 0, 0, (x0, y0), zoom)
        colour = (0, 255, 255) if detected else (0, 0, 255)
        cv2.drawMarker(centre_view, marker, colour, cv2.MARKER_CROSS, 30, 2)
        for radius in support:
            cv2.circle(
                centre_view,
                marker,
                round(radius * zoom),
                (255, 255, 0),
                1,
                cv2.LINE_AA,
            )
    if detected and candidates is not None:
        for angle, radii in zip(
            candidates.angles_deg, candidates.radii_by_angle_px, strict=True
        ):
            for radius in radii:
                cv2.circle(
                    overlay_view,
                    _point(cxy, angle, radius, (x0, y0), zoom),
                    1,
                    (0, 165, 255),
                    -1,
                )
    angles = tracking.angle_samples_deg or []
    for number, ring in enumerate(tracking.rings):
        colour = TRACK_COLOURS[number % len(TRACK_COLOURS)]
        values = ring.radii_px
        for index, radius in enumerate(values):
            following = values[(index + 1) % len(values)]
            if radius is None:
                continue
            point = _point(cxy, angles[index], radius, (x0, y0), zoom)
            if following is not None:
                nxt = _point(
                    cxy, angles[(index + 1) % len(values)], following, (x0, y0), zoom
                )
                if abs(following - radius) > SWITCH_STEP_PX:
                    cv2.line(gap_view, point, nxt, (255, 0, 255), 3, cv2.LINE_AA)
                cv2.line(track_view, point, nxt, colour, 2, cv2.LINE_AA)
                cv2.line(overlay_view, point, nxt, (0, 255, 0), 1, cv2.LINE_AA)
            else:
                cv2.circle(track_view, point, 2, colour, -1)
        # Missing observations: red arcs at the ring's mean radius.
        for index, radius in enumerate(values):
            if radius is None:
                point = _point(cxy, angles[index], ring.mean_radius_px, (x0, y0), zoom)
                cv2.circle(gap_view, point, 2, (0, 0, 255), -1)
            else:
                point = _point(cxy, angles[index], radius, (x0, y0), zoom)
                cv2.circle(gap_view, point, 1, (0, 200, 0), -1)
    if polar is not None:
        polar_img = cv2.normalize(polar.values, None, 0, 255, cv2.NORM_MINMAX).astype(
            np.uint8
        )
        polar_img = cv2.cvtColor(polar_img, cv2.COLOR_GRAY2BGR)
        polar_img[~polar.valid] = (60, 0, 0)
        step = float(polar.radii_px[1] - polar.radii_px[0])
        for number, ring in enumerate(tracking.rings):
            colour = TRACK_COLOURS[number % len(TRACK_COLOURS)]
            for index, radius in enumerate(ring.radii_px):
                if radius is not None:
                    column = round((radius - float(polar.radii_px[0])) / step)
                    if 0 <= column < polar_img.shape[1]:
                        polar_img[index, column] = colour
        polar_tile = polar_img
    else:
        polar_tile = np.zeros((90, 360, 3), np.uint8)
        cv2.putText(
            polar_tile,
            "no polar sample",
            (10, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            1,
        )
    status = "centre OK" if detected else f"centre FAILED ({centre.failure_reason})"
    tiles = [
        _tile(overview, f"1 original {label}"),
        _tile(centre_view, f"2 centre: {status}"),
        _tile(overlay_view, "3 candidates (orange) + tracks (green)"),
        _tile(polar_tile, "4 polar ridge view (x=radius, y=angle)"),
        _tile(track_view, f"5 tracks: {len(tracking.rings)} retained"),
        _tile(gap_view, "6 red=missing magenta=jump>2.5px"),
    ]
    return np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])


def evaluate_one(task: tuple) -> dict:
    image_path, image_id, algorithm_path, config_path, out_dir = task
    algorithm = _load_algorithm(algorithm_path)
    configuration = _configuration(config_path)
    loaded = load_image(image_path, ImageLoadLimits())
    image = loaded.working_array
    timings: dict[str, float] = {}

    def timed(name, function, *args):
        start = time.perf_counter()
        try:
            return function(*args)
        finally:
            timings[name] = round(time.perf_counter() - start, 4)

    centre = timed("centre_s", algorithm.estimate_centre, image, configuration)
    polar = candidates = None
    tracking = algorithm.RingTrackingInformation()
    error = None
    if centre.status is CentreStatus.DETECTED:
        try:
            polar = timed(
                "polar_s", algorithm.sample_polar, image, centre, configuration
            )
            candidates = timed(
                "candidates_s", algorithm.detect_ring_candidates, polar, configuration
            )
            tracking = timed(
                "tracking_s", algorithm.track_ring_candidates, candidates, configuration
            )
        except (ValueError, cv2.error) as exc:
            error = f"{type(exc).__name__}: {exc}"
    degrees = 360.0 / configuration.polar_angle_samples
    row = {
        "image_id": image_id,
        "sha256": loaded.original_sha256,
        "configuration_version": configuration.configuration_version,
        "centre_status": centre.status.value,
        "centre_failure": centre.failure_reason.value if centre.failure_reason else "",
        "centre_x_px": centre.x_px,
        "centre_y_px": centre.y_px,
        "candidate_x_px": centre.diagnostics.candidate_x_px
        if centre.diagnostics
        else None,
        "candidate_y_px": centre.diagnostics.candidate_y_px
        if centre.diagnostics
        else None,
        "supporting_bright_rings": len(
            centre.diagnostics.supporting_bright_ring_radii_px
        )
        if centre.diagnostics
        else 0,
        # Absent (None) for algorithms that predate the coherence diagnostic.
        "ring_coherence": centre.diagnostics.ring_coherence
        if centre.diagnostics
        else None,
        "tracking_status": tracking.status.value,
        "failure_reasons": "|".join(r.value for r in tracking.failure_reasons)
        + (f"|{error}" if error else ""),
        "angular_candidate_coverage": tracking.angular_coverage_fraction,
        "missing_sector_count": tracking.missing_sector_count,
        "median_candidates_per_angle": float(
            np.median([len(r) for r in candidates.radii_by_angle_px])
        )
        if candidates
        else None,
        **image_metrics(tracking, degrees),
        **timings,
        "total_s": round(sum(timings.values()), 4),
    }
    panel = render_panel(image, centre, polar, candidates, tracking, image_id)
    cv2.imwrite(
        str(Path(out_dir) / "panels" / f"{image_id}.jpg"),
        panel,
        [cv2.IMWRITE_JPEG_QUALITY, 88],
    )
    (Path(out_dir) / "tracks" / f"{image_id}.json").write_text(
        json.dumps(
            {
                "centre": centre.model_dump(mode="json"),
                "ring_tracking": tracking.model_dump(mode="json"),
            }
        ),
        encoding="utf-8",
    )
    return row


def _image_list(images: Path, manifest: Path | None) -> list[tuple[Path, str]]:
    if manifest:
        with manifest.open(newline="", encoding="utf-8") as handle:
            return [
                (images / row["file"], row["image_id"])
                for row in csv.DictReader(handle)
            ]
    files = sorted(
        p for p in images.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    return [(path, f"IMG{index:03d}") for index, path in enumerate(files, 1)]


def run(args: argparse.Namespace) -> None:
    out = Path(args.output)
    (out / "panels").mkdir(parents=True, exist_ok=True)
    (out / "tracks").mkdir(parents=True, exist_ok=True)
    algorithm = str(Path(args.algorithm).resolve()) if args.algorithm else None
    tasks = [
        (str(path), image_id, algorithm, args.config, str(out))
        for path, image_id in _image_list(
            Path(args.images), Path(args.manifest) if args.manifest else None
        )
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(evaluate_one, tasks))
    rows.sort(key=lambda row: row["image_id"])
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (out / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    (out / "run.json").write_text(
        json.dumps(
            {
                "algorithm": args.algorithm or "installed package",
                "config": args.config or "configs/application.yaml",
                "configuration_version": rows[0]["configuration_version"]
                if rows
                else None,
                "image_count": len(rows),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"{len(rows)} images -> {out}")


def _number(value: str) -> float | None:
    return float(value) if value not in ("", "None") else None


def compare(args: argparse.Namespace) -> None:
    before_dir, after_dir, out = Path(args.before), Path(args.after), Path(args.output)
    (out / "side_by_side").mkdir(parents=True, exist_ok=True)

    def read(directory: Path) -> dict[str, dict]:
        with (directory / "metrics.csv").open(newline="", encoding="utf-8") as handle:
            return {row["image_id"]: row for row in csv.DictReader(handle)}

    before, after = read(before_dir), read(after_dir)
    keys = [
        "centre_status",
        "retained_rings",
        "rings_ge_80pct_coverage",
        "mean_ring_coverage",
        "suspected_switches",
        "order_violations",
        "open_rings",
        "track_roughness_px",
        "mean_spacing_px",
        "total_s",
    ]
    rows = []
    for image_id in sorted(before):
        row = {"image_id": image_id}
        for key in keys:
            row[f"before_{key}"] = before[image_id].get(key, "")
            row[f"after_{key}"] = after.get(image_id, {}).get(key, "")
        bx, by = (
            _number(before[image_id]["centre_x_px"]),
            _number(before[image_id]["centre_y_px"]),
        )
        ax, ay = (
            _number(after[image_id]["centre_x_px"]),
            _number(after[image_id]["centre_y_px"]),
        )
        row["centre_shift_px"] = (
            round(float(np.hypot(ax - bx, ay - by)), 2)
            if None not in (ax, ay, bx, by)
            else ""
        )
        rows.append(row)
        left = cv2.imread(str(before_dir / "panels" / f"{image_id}.jpg"))
        right = cv2.imread(str(after_dir / "panels" / f"{image_id}.jpg"))
        if left is not None and right is not None:
            bar = np.full((left.shape[0], 12, 3), 255, np.uint8)
            cv2.putText(
                left,
                "BEFORE",
                (10, left.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2,
            )
            cv2.putText(
                right,
                "AFTER",
                (10, right.shape[0] - 12),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 200, 0),
                2,
            )
            joined = np.hstack([left, bar, right])
            cv2.imwrite(
                str(out / "side_by_side" / f"{image_id}.jpg"),
                cv2.resize(joined, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA),
                [cv2.IMWRITE_JPEG_QUALITY, 85],
            )
    with (out / "comparison.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} images compared -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    run_parser = commands.add_parser("run")
    run_parser.add_argument("images")
    run_parser.add_argument("output")
    run_parser.add_argument("--algorithm", help="frozen experimental.py to evaluate")
    run_parser.add_argument("--config", help="application.yaml with experimental")
    run_parser.add_argument("--manifest", help="CSV with file,image_id columns")
    run_parser.add_argument("--workers", type=int, default=4)
    compare_parser = commands.add_parser("compare")
    compare_parser.add_argument("before")
    compare_parser.add_argument("after")
    compare_parser.add_argument("output")
    arguments = parser.parse_args()
    {"run": run, "compare": compare}[arguments.command](arguments)


if __name__ == "__main__":
    main()
