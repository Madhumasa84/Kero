"""Local annotation server: provenance rules, revisions, masks, path safety."""

import csv
import json

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from corneal_screening.annotation.export import render_masks
from corneal_screening.annotation.models import AnnotationRecord
from corneal_screening.annotation.server import create_app


@pytest.fixture()
def client(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    image = np.zeros((60, 80, 3), np.uint8)
    cv2.circle(image, (40, 30), 15, (255, 255, 255), 2)
    cv2.imwrite(str(images / "capture one.png"), image)
    manifest = tmp_path / "manifest.csv"
    with manifest.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_id", "file"])
        writer.writerow(["IMG001", "capture one.png"])
    suggestions = tmp_path / "suggestions"
    suggestions.mkdir()
    (suggestions / "IMG001.json").write_text(
        json.dumps(
            {
                "objects": [
                    {
                        "id": "s1",
                        "kind": "ring_centreline",
                        "ring_label": 1,
                        "points": [[25.0, 30.0], [40.0, 15.0], [55.0, 30.0]],
                        "closed": False,
                        "provenance": "model_suggestion",
                    }
                ]
            }
        )
    )
    app = create_app(images, manifest, tmp_path / "records", suggestions)
    return TestClient(app), tmp_path


def _line(provenance="human", label=1):
    return {
        "id": "a",
        "kind": "ring_centreline",
        "ring_label": label,
        "points": [[25.0, 30.0], [40.0, 15.0], [55.0, 30.0]],
        "closed": False,
        "provenance": provenance,
    }


def test_new_record_uses_original_image_coordinates_and_checksum(client):
    api, _ = client
    record = api.get("/api/annotations/IMG001").json()
    assert (record["image_width"], record["image_height"]) == (80, 60)
    assert len(record["image_sha256"]) == 64
    assert record["status"] == "draft"
    assert api.get("/api/images").json()[0]["has_suggestions"] is True


def test_save_appends_revisions_and_keeps_history(client):
    api, root = client
    record = api.get("/api/annotations/IMG001").json()
    record["objects"] = [_line()]
    first = api.put("/api/annotations/IMG001", json=record)
    assert first.status_code == 200
    record = first.json()
    record["centre"] = {"x": 40.0, "y": 30.0}
    second = api.put("/api/annotations/IMG001", json=record, params={"note": "centre"})
    assert [r["revision"] for r in second.json()["revisions"]] == [1, 2]
    assert (root / "records" / "history" / "IMG001" / "rev_0001.json").is_file()


def test_unreviewed_suggestions_cannot_be_verified(client):
    api, _ = client
    record = api.get("/api/annotations/IMG001").json()
    record.update(
        status="verified", annotator="annotator-1", objects=[_line("model_suggestion")]
    )
    response = api.put("/api/annotations/IMG001", json=record)
    assert response.status_code == 422
    assert "unreviewed model suggestions" in response.text
    record["objects"] = [_line("model_suggestion_accepted")]
    assert api.put("/api/annotations/IMG001", json=record).status_code == 200


def test_verified_record_needs_an_annotator(client):
    api, _ = client
    record = api.get("/api/annotations/IMG001").json()
    record.update(status="verified", annotator=" ", objects=[_line()])
    assert api.put("/api/annotations/IMG001", json=record).status_code == 422


def test_record_for_another_image_is_refused(client):
    api, _ = client
    record = api.get("/api/annotations/IMG001").json()
    record["image_sha256"] = "0" * 64
    assert api.put("/api/annotations/IMG001", json=record).status_code == 409


def test_unknown_or_traversal_ids_are_not_served(client):
    api, _ = client
    assert api.get("/api/images/IMG999/file").status_code == 404
    assert api.get("/api/images/..%2Fmanifest.csv/file").status_code == 404
    assert api.get("/api/annotations/IMG999").status_code == 404
    assert api.post("/api/annotations/IMG999/export").status_code == 404


def test_export_writes_masks_at_original_resolution(client):
    api, root = client
    record = api.get("/api/annotations/IMG001").json()
    record["objects"] = [
        _line(label=3),
        {
            "id": "occ",
            "kind": "occluded_region",
            "points": [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]],
            "closed": True,
            "provenance": "human",
        },
    ]
    api.put("/api/annotations/IMG001", json=record)
    written = api.post("/api/annotations/IMG001/export").json()["written"]
    assert "IMG001_instance.png" in written
    instance = cv2.imread(
        str(root / "records" / "masks" / "IMG001_instance.png"), cv2.IMREAD_UNCHANGED
    )
    assert instance.shape == (60, 80) and instance.max() == 3
    masks = render_masks(AnnotationRecord.model_validate(record | {"revisions": []}))
    assert masks["occluded"][2, 5] == 1 and masks["centreline"][30, 25] == 1


def test_invalid_geometry_is_rejected():
    base = {
        "schema": "kerascan-ring-annotation/1",
        "image_id": "IMG001",
        "image_sha256": "a" * 64,
        "image_width": 10,
        "image_height": 10,
    }
    with pytest.raises(ValidationError):
        AnnotationRecord.model_validate(
            base
            | {
                "objects": [
                    {"id": "r", "kind": "uncertain_region", "points": [[1, 1], [2, 2]]}
                ]
            }
        )
    with pytest.raises(ValidationError):
        AnnotationRecord.model_validate(
            base
            | {
                "objects": [
                    {"id": "r", "kind": "ring_centreline", "points": [[1, 1], [1e9, 2]]}
                ]
            }
        )


def test_suggestions_keep_only_observed_segments_and_stay_unverified():
    from corneal_screening.annotation.suggestions import suggestions_from_extraction

    data = {
        "algorithm": "experimental-v2.0.0",
        "detector": "ai",
        "model_sha256": "a" * 64,
        "rings": [
            {
                "ordered_index": 2,
                "observed_segments_xy": [[[1.0, 2.0], [3.0, 4.0]], [[9.0, 9.0]]],
                "inferred_links": [{"start_xy": [3, 4], "end_xy": [8, 8]}],
            }
        ],
    }
    result = suggestions_from_extraction(data)
    assert result["unverified"] is True
    assert len(result["objects"]) == 1  # single-point segment and link dropped
    obj = result["objects"][0]
    assert obj["provenance"] == "model_suggestion" and obj["ring_label"] == 2
    assert obj["points"] == [[1.0, 2.0], [3.0, 4.0]]
