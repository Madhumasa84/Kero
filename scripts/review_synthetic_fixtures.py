"""Run the experimental pipeline on the checked-in synthetic fixture inventory."""

import csv
import json
import sys
from pathlib import Path

from corneal_screening.application.service import AnalysisService
from corneal_screening.config import load_default_runtime
from corneal_screening.contracts import AnalysisRequest

ROOT = Path(__file__).resolve().parents[1]


def review_inventory():
    application, registry = load_default_runtime(ROOT)
    service = AnalysisService(
        registry,
        software_version=application.software_version,
        experimental_configuration=application.experimental,
    )
    fixtures = ROOT / "tests/fixtures"
    with (fixtures / "test_image_inventory.csv").open(
        newline="", encoding="utf-8"
    ) as f:
        for row in csv.DictReader(f):
            image = (ROOT / row["image_path"]).resolve()
            sidecar = (ROOT / row["metadata_path"]).resolve()
            if (
                not image.is_relative_to((fixtures / "images").resolve())
                or sidecar != image.with_suffix(".json")
                or row["synthetic_test_image"] != "true"
                or not image.stem.endswith("_synthetic_test")
            ):
                raise ValueError(
                    "Inventory entry must reference a paired synthetic fixture."
                )
            data = json.loads(sidecar.read_text(encoding="utf-8"))
            if (
                data["synthetic_test_image"] is not True
                or data["expected_test_category"] != row["expected_category"]
            ):
                raise ValueError(f"Inconsistent synthetic metadata for {image.name}")
            fields = {
                key: data[key]
                for key in (
                    "anonymous_patient_id",
                    "eye",
                    "capture_session_id",
                    "device_version",
                    "operator_id",
                    "capture_timestamp",
                )
            }
            result = service.analyze(
                image, AnalysisRequest(**fields, analysis_mode="EXPERIMENTAL")
            )
            yield {
                "fixture_id": row["fixture_id"],
                "category": row["expected_category"],
                "status": result.status.value,
                "original_sha256": result.original_image_sha256,
                "centre_x_px": result.centre_information.x_px,
                "centre_y_px": result.centre_information.y_px,
                "tracked_rings": result.ring_tracking.tracked_ring_count,
                "mean_spacing_px": result.features.mean_ring_spacing_px,
                "failed_stages": "|".join(
                    stage.stage_name.value
                    for stage in result.stage_execution
                    if stage.state.value == "FAILED"
                ),
            }


if __name__ == "__main__":
    rows = list(review_inventory())
    if not rows:
        sys.exit("Synthetic fixture inventory is empty.")
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
