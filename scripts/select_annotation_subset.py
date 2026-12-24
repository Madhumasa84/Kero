"""Select a diverse development subset for human ring annotation.

Only images in the *development* split are eligible. Near-duplicates
(perceptual dHash distance <= 12, from the technical inventory) form groups,
and at most one image per group is chosen, with a per-session cap, so the
subset spans capture conditions rather than repeating one burst.

Categories come from measured properties, not hand labels:

* ``blurred``: Laplacian variance in the lowest quartile;
* ``low_contrast``: grey-level standard deviation in the lowest quartile;
* ``unlocalised``: v1.5.0 found no reliable centre (off-axis, distorted,
  absent or obscured patterns);
* ``fragmented``: v1.5.0 found a centre but at most two tracks reach 80 %
  angular coverage (occlusion, irregular or broken rings);
* ``easy``: at least eight v1.5.0 tracks reach 80 % coverage.

Usage::

    python scripts/select_annotation_subset.py AUDIT_DIR V15_METRICS OUT.csv --target 40
"""

from __future__ import annotations

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np


def _hamming(a: str, b: str) -> int:
    return sum(x != y for x, y in zip(a, b, strict=True))


def select(audit: Path, metrics: Path, target: int, per_session: int) -> list[dict]:
    split = {r["image_id"]: r for r in csv.DictReader((audit / "split.csv").open())}
    names = {
        r["image_id"]: r["file"]
        for r in csv.DictReader((audit / "pseudonym_map.csv").open())
    }
    inventory = {
        r["file"]: r for r in csv.DictReader((audit / "technical_inventory.csv").open())
    }
    v15 = {r["image_id"]: r for r in csv.DictReader(metrics.open())}
    ids = sorted(i for i, r in split.items() if r["split"] == "development")
    info = {i: inventory[names[i]] for i in ids}
    lap = np.array([float(info[i]["laplacian_var"]) for i in ids])
    con = np.array([float(info[i]["contrast_std"]) for i in ids])
    lap_q, con_q = np.quantile(lap, 0.25), np.quantile(con, 0.25)
    # Near-duplicate groups (union-find on dHash distance).
    parent = {i: i for i in ids}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a_index, a in enumerate(ids):
        for b in ids[a_index + 1 :]:
            if _hamming(info[a]["dhash"], info[b]["dhash"]) <= 12:
                parent[root(a)] = root(b)
    rows = []
    for i in ids:
        m = v15[i]
        detected = m["centre_status"] == "DETECTED"
        high = int(m["rings_ge_80pct_coverage"] or 0)
        categories = []
        if float(info[i]["laplacian_var"]) <= lap_q:
            categories.append("blurred")
        if float(info[i]["contrast_std"]) <= con_q:
            categories.append("low_contrast")
        if not detected:
            categories.append("unlocalised")
        elif high <= 2:
            categories.append("fragmented")
        if high >= 8:
            categories.append("easy")
        rows.append(
            {
                "image_id": i,
                "session_id": split[i]["session_id"],
                "near_duplicate_group": root(i),
                "categories": categories or ["intermediate"],
                "laplacian_var": float(info[i]["laplacian_var"]),
                "contrast_std": float(info[i]["contrast_std"]),
                "v15_centre": m["centre_status"],
                "v15_rings_ge_80pct": high,
                # Deterministic pseudo-random order within categories.
                "order": hashlib.sha256(i.encode()).hexdigest(),
            }
        )
    order = [
        "unlocalised",
        "fragmented",
        "blurred",
        "low_contrast",
        "easy",
        "intermediate",
    ]
    queues = {
        c: sorted((r for r in rows if c in r["categories"]), key=lambda r: r["order"])
        for c in order
    }
    chosen, groups, sessions = [], set(), {}
    while len(chosen) < target and any(queues.values()):
        for category in order:
            queue = queues[category]
            while queue:
                row = queue.pop(0)
                if (
                    row["image_id"] in {c["image_id"] for c in chosen}
                    or row["near_duplicate_group"] in groups
                    or sessions.get(row["session_id"], 0) >= per_session
                ):
                    continue
                chosen.append({**row, "category": category})
                groups.add(row["near_duplicate_group"])
                sessions[row["session_id"]] = sessions.get(row["session_id"], 0) + 1
                break
            if len(chosen) >= target:
                break
    return chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("audit", type=Path)
    parser.add_argument("v15_metrics", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--target", type=int, default=40)
    parser.add_argument("--per-session", type=int, default=6)
    parser.add_argument(
        "--suggestions-from",
        type=Path,
        help="tracks/ directory of an evaluate_v2.py real run (optional)",
    )
    parser.add_argument("--suggestions-out", type=Path)
    args = parser.parse_args()
    chosen = select(args.audit, args.v15_metrics, args.target, args.per_session)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "image_id",
        "session_id",
        "category",
        "categories",
        "near_duplicate_group",
        "laplacian_var",
        "contrast_std",
        "v15_centre",
        "v15_rings_ge_80pct",
    ]
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in chosen:
            writer.writerow({**row, "categories": "|".join(row["categories"])})
    counts: dict[str, int] = {}
    for row in chosen:
        counts[row["category"]] = counts.get(row["category"], 0) + 1
    print(f"{len(chosen)} images -> {args.output}: {counts}")
    if args.suggestions_from is not None:
        from corneal_screening.annotation.suggestions import write_suggestions

        target = args.suggestions_out or args.output.parent / "suggestions"
        written = write_suggestions(
            args.suggestions_from, target, {row["image_id"] for row in chosen}
        )
        print(f"{written} unverified suggestion files -> {target}")


if __name__ == "__main__":
    main()
