import csv
import hashlib
import io
import os
import subprocess
import sys


def test_report_matches_original_images_and_reports_missing_measurements(project_root):
    completed = subprocess.run(
        [sys.executable, str(project_root / "scripts/review_synthetic_fixtures.py")],
        cwd=project_root,
        env={**os.environ, "PYTHONPATH": str(project_root / "src")},
        capture_output=True,
        text=True,
        check=True,
    )
    rows = list(csv.DictReader(io.StringIO(completed.stdout)))
    with (project_root / "tests/fixtures/test_image_inventory.csv").open(
        newline=""
    ) as f:
        inventory = list(csv.DictReader(f))
    assert len(rows) == len(inventory) == 9
    for row, source in zip(rows, inventory, strict=True):
        assert row["fixture_id"] == source["fixture_id"]
        assert row["category"] == source["expected_category"]
        original = (project_root / source["image_path"]).read_bytes()
        assert row["original_sha256"] == hashlib.sha256(original).hexdigest()
        if row["category"] == "corrupted":
            assert row["status"] == "RECAPTURE_REQUIRED"
            assert "IMAGE_LOADING" in row["failed_stages"]
        else:
            assert row["status"] == "MANUAL_REVIEW"
        if row["category"] == "acceptable":
            assert (float(row["centre_x_px"]), float(row["centre_y_px"])) == (80, 60)
            assert abs(float(row["mean_spacing_px"]) - 8) < 0.1
            assert int(row["tracked_rings"]) > 1
        if row["category"] in {"blurred", "non_eye", "corrupted"}:
            assert (
                row["centre_x_px"]
                == row["tracked_rings"]
                == row["mean_spacing_px"]
                == ""
            )
