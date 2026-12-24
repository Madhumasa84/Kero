"""Build a local, offline HTML gallery comparing v1.5.0 and v2 ring extraction.

The gallery links to review images produced by ``scripts/evaluate_v2.py real``
and the v1.5.0 panels from ``scripts/evaluate_real_images.py``. Nothing is
uploaded; the HTML uses relative paths and has no external dependencies.

Change categories are image-space *proxies* (traced length, fidelity to the
photograph's ridges), not accuracy: no verified ground truth exists for the
real photographs. A longer trace can also mean more false positives.

Usage::

    python scripts/build_v2_gallery.py OUT_DIR \
        --v2 artifacts/v2-ai-evaluation/real_v2_ai \
        [--v2-alt artifacts/v2-ai-evaluation/real_v2_classical] \
        --v15 artifacts/v2-ai-evaluation/baseline_v1_5_0/reproduced \
        --v15-extras artifacts/v2-ai-evaluation/v1_image_space/v1.5.0.csv \
        --audit artifacts/real-eye-evaluation/audit \
        [--visual-review REVIEW.csv]
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
from pathlib import Path

LAYERS = [
    "original.png",
    "enhanced.png",
    "probability.png",
    "uncertainty.png",
    "raw_ridges.png",
    "tracks.png",
    "polar.png",
    "spacing.png",
    "panel.jpg",
    "overview.jpg",
]


def _read(path: Path) -> dict[str, dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return {row["image_id"]: row for row in csv.DictReader(handle)}


def _num(value, cast=float):
    try:
        return cast(value)
    except (TypeError, ValueError):
        return None


def change_category(v15_length, v15_ridge, v2_length, v2_ridge) -> str:
    """Proxy comparison of traced visible length and on-ridge fraction."""

    v15_length, v2_length = v15_length or 0.0, v2_length or 0.0
    if v15_length < 1 and v2_length < 1:
        return "both_empty"
    if v15_length < 1:
        return "v2_only"
    if v2_length < 1:
        return "v15_only"
    fidelity_drop = (
        v15_ridge is not None and v2_ridge is not None and v2_ridge < v15_ridge - 0.1
    )
    if fidelity_drop or v2_length < 0.67 * v15_length:
        return "less_or_worse_trace"
    if v2_length > 1.5 * v15_length:
        return "more_trace"
    return "similar"


def build(args: argparse.Namespace) -> Path:
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    audit = Path(args.audit)
    split = _read(audit / "split.csv")
    names = _read(audit / "pseudonym_map.csv")
    with (audit / "technical_inventory.csv").open(newline="", encoding="utf-8") as h:
        inventory = {row["file"]: row for row in csv.DictReader(h)}
    v15 = _read(Path(args.v15) / "metrics.csv")
    v15_extra = _read(Path(args.v15_extras))
    v2 = _read(Path(args.v2) / "metrics.csv")
    alt = _read(Path(args.v2_alt) / "metrics.csv") if args.v2_alt else {}
    review = _read(Path(args.visual_review)) if args.visual_review else {}
    uncertainties = sorted(
        u
        for u in (_num(r["mean_ring_uncertainty"]) for r in v2.values())
        if u is not None
    )
    high_uncertainty = (
        uncertainties[int(0.8 * (len(uncertainties) - 1))] if uncertainties else 1.0
    )

    def rel(path: Path) -> str:
        return Path(os.path.relpath(path, out)).as_posix()

    records = []
    for image_id in sorted(v2):
        a, b, e = v15.get(image_id, {}), v2[image_id], v15_extra.get(image_id, {})
        info = inventory.get(names.get(image_id, {}).get("file", ""), {})
        v2_length = _num(b.get("visible_length_px"))
        v2_ridge = _num(b.get("on_ridge_fraction"))
        v15_length = _num(e.get("visible_length_px"))
        v15_ridge = _num(e.get("on_ridge_fraction"))
        uncertainty = _num(b.get("mean_ring_uncertainty"))
        layers = Path(args.v2) / "panels" / image_id
        record = {
            "id": image_id,
            "split": split.get(image_id, {}).get("split", ""),
            "session": split.get(image_id, {}).get("session_id", ""),
            "laplacian": _num(info.get("laplacian_var")),
            "contrast": _num(info.get("contrast_std")),
            "v15": {
                "centre": a.get("centre_status"),
                "tracking": a.get("tracking_status"),
                "rings": _num(a.get("retained_rings"), int) or 0,
                "rings80": _num(a.get("rings_ge_80pct_coverage"), int) or 0,
                "switches": _num(a.get("suspected_switches"), int) or 0,
                "length": v15_length,
                "on_ridge": v15_ridge,
            },
            "v2": {
                "found": b.get("pattern_found") == "True",
                "failure": b.get("failure_reason") or "",
                "rings": _num(b.get("retained_rings"), int) or 0,
                "rings80": _num(b.get("rings_ge_80pct_coverage"), int) or 0,
                "switches": _num(b.get("suspected_switches"), int) or 0,
                "length": v2_length,
                "inferred": _num(b.get("inferred_length_px")),
                "ambiguous": _num(b.get("ambiguous_ends"), int) or 0,
                "crossings": _num(b.get("image_crossings"), int) or 0,
                "uncertainty": uncertainty,
                "on_ridge": v2_ridge,
                "detector": b.get("detector"),
            },
            "alt": (
                {
                    "rings": _num(alt[image_id].get("retained_rings"), int) or 0,
                    "length": _num(alt[image_id].get("visible_length_px")),
                    "detector": alt[image_id].get("detector"),
                }
                if image_id in alt
                else None
            ),
            "change": change_category(v15_length, v15_ridge, v2_length, v2_ridge),
            "uncertain": uncertainty is not None and uncertainty >= high_uncertainty,
            "visual": [
                c
                for c in review.get(image_id, {})
                .get("visual_categories", "")
                .split("|")
                if c
            ],
            "layers": {
                name.split(".")[0]: rel(layers / name)
                for name in LAYERS
                if (layers / name).is_file()
            },
            "v15_panel": rel(Path(args.v15) / "panels" / f"{image_id}.jpg"),
            "alt_panel": (
                rel(Path(args.v2_alt) / "panels" / image_id / "tracks_on_original.png")
                if args.v2_alt
                else None
            ),
            "thumb": rel(layers / "tracks_on_original.png"),
        }
        records.append(record)
    template = (Path(__file__).with_name("v2_gallery_template.html")).read_text(
        encoding="utf-8"
    )
    page = template.replace(
        "/*DATA*/", json.dumps(records, separators=(",", ":")).replace("</", "<\\/")
    ).replace("{{TITLE}}", html.escape(args.title))
    index = out / "index.html"
    index.write_text(page, encoding="utf-8")
    counts: dict[str, int] = {}
    for r in records:
        counts[r["change"]] = counts.get(r["change"], 0) + 1
    print(f"{len(records)} images -> {index}; change categories {counts}")
    return index


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("output")
    parser.add_argument("--v2", required=True)
    parser.add_argument("--v2-alt")
    parser.add_argument("--v15", required=True)
    parser.add_argument("--v15-extras", required=True)
    parser.add_argument("--audit", required=True)
    parser.add_argument("--visual-review")
    parser.add_argument(
        "--title", default="KERASCAN v1.5.0 vs v2 ring extraction (engineering review)"
    )
    build(parser.parse_args())


if __name__ == "__main__":
    main()
