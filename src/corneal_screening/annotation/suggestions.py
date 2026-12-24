"""Turn v2 extraction output into *unverified* annotation suggestions.

Only observed ridge segments become suggestions; inferred bridges are never
offered as centreline. Every object is marked ``model_suggestion`` and the
annotation record cannot be verified until a person accepts, edits or deletes
each one.
"""

from __future__ import annotations

import json
from pathlib import Path


def suggestions_from_extraction(data: dict, max_points: int = 400) -> dict:
    objects = []
    for ring in data.get("rings", []):
        label = min(64, int(ring["ordered_index"]))
        for k, segment in enumerate(ring.get("observed_segments_xy", [])):
            if len(segment) < 2:
                continue
            step = max(1, len(segment) // max_points)
            points = segment[::step]
            if points[-1] != segment[-1]:
                points = [*points, segment[-1]]
            objects.append(
                {
                    "id": f"s{label}_{k}",
                    "kind": "ring_centreline",
                    "ring_label": label,
                    "points": [[float(x), float(y)] for x, y in points],
                    "closed": False,
                    "provenance": "model_suggestion",
                    "source_model_sha256": data.get("model_sha256"),
                }
            )
    return {
        "unverified": True,
        "source_algorithm": data.get("algorithm"),
        "detector": data.get("detector"),
        "note": (
            "Model predictions for review. They are not ground truth and ring "
            "labels are display order, not physical ring identity."
        ),
        "objects": objects,
    }


def write_suggestions(tracks_dir: Path, output_dir: Path, image_ids=None) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for path in sorted(Path(tracks_dir).glob("*.json")):
        if image_ids is not None and path.stem not in image_ids:
            continue
        data = suggestions_from_extraction(json.loads(path.read_text()))
        (output_dir / path.name).write_text(json.dumps(data), encoding="utf-8")
        count += 1
    return count
