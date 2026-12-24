import csv
import json
import os
import subprocess
import sys


def _script(project_root, *args):
    return subprocess.run(
        [sys.executable, str(project_root / "scripts/evaluate_real_images.py"), *args],
        cwd=project_root,
        env={**os.environ, "PYTHONPATH": str(project_root / "src")},
        capture_output=True,
        text=True,
        check=True,
    )


def test_run_and_compare_use_pseudonymous_ids_only(project_root, tmp_path):
    images = project_root / "tests/fixtures/images/acceptable"
    source = next(images.glob("*_synthetic_test.png"))
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(f"file,image_id\n{source.name},IMG001\n", encoding="utf-8")
    run = tmp_path / "run"

    _script(
        project_root,
        "run",
        str(images),
        str(run),
        "--manifest",
        str(manifest),
        "--workers",
        "1",
    )
    _script(project_root, "compare", str(run), str(run), str(tmp_path / "compare"))

    with (run / "metrics.csv").open(newline="", encoding="utf-8") as handle:
        (row,) = list(csv.DictReader(handle))
    assert row["image_id"] == "IMG001"
    assert row["centre_status"] == "DETECTED"
    assert int(row["retained_rings"]) == 6
    assert row["open_rings"] == "0"
    tracks = json.loads((run / "tracks/IMG001.json").read_text(encoding="utf-8"))
    assert set(tracks) == {"centre", "ring_tracking"}
    assert (run / "panels/IMG001.jpg").is_file()
    assert (tmp_path / "compare/side_by_side/IMG001.jpg").is_file()
    # Outputs are named by pseudonym; the source file name never appears.
    written = [path.name for path in tmp_path.rglob("*") if path != manifest]
    assert not any(source.stem in name for name in written)
    assert source.name not in (run / "metrics.csv").read_text(encoding="utf-8")
