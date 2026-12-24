from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import re
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest

from corneal_screening.application.api import create_app
from corneal_screening.contracts import AnalysisMode


def _app(application_config, registry, tmp_path: Path, max_request_bytes=None):
    storage = application_config.storage.model_copy(
        update={"temporary_directory": str(tmp_path / "temporary")}
    )
    updates = {"storage": storage}
    if max_request_bytes is not None:
        updates["max_request_bytes"] = max_request_bytes
    application = application_config.model_copy(update=updates)
    return create_app(application=application, registry=registry)


def _metadata_json(metadata):
    return json.dumps(metadata.model_dump(mode="json"))


def _request(app, method, path, **kwargs):
    async def send():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            return await client.request(method, path, **kwargs)

    return asyncio.run(send())


def test_health_and_device_listing(application_config, registry, tmp_path):
    app = _app(application_config, registry, tmp_path)

    health = _request(app, "GET", "/health")
    devices = _request(app, "GET", "/devices")

    assert health.status_code == 200
    assert health.json()["analysis_mode"] == "MOCK"
    assert devices.status_code == 200
    assert devices.json()["devices"][0]["device_version"] == "device_v1"
    assert devices.json()["devices"][0]["calibration_status"] == "UNVALIDATED"


def test_review_page_is_served_from_the_api_origin(
    application_config, registry, tmp_path
):
    app = _app(application_config, registry, tmp_path)

    root = _request(app, "GET", "/")
    page = _request(app, "GET", "/ui/")

    assert root.status_code == 307
    assert root.headers["location"] == "ui/"
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    # The page must work offline: every asset it loads comes from this service.
    loaded = re.findall(r'(?:src|href)="([^"]+)"', page.text)
    assert {"app.css", "app.js"} <= set(loaded)
    assert not [url for url in loaded if url.startswith(("http", "//"))]
    for asset, media_type in (("app.css", "text/css"), ("app.js", "text/javascript")):
        response = _request(app, "GET", f"/ui/{asset}")
        assert response.status_code == 200
        assert response.headers["content-type"].startswith(media_type)


def test_upload_returns_shared_mock_result(
    application_config, registry, tmp_path, metadata, jpeg_bytes
):
    app = _app(application_config, registry, tmp_path)

    response = _request(
        app,
        "POST",
        "/analyze",
        files={"image": ("capture.jpg", jpeg_bytes, "image/jpeg")},
        data={"metadata": _metadata_json(metadata)},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "MANUAL_REVIEW"
    assert body["analysis_mode"] == "MOCK"
    assert "Mock result: image analysis has not been performed." in body["message"]


def test_experimental_api_returns_shared_result_and_opt_in_inline_overlays(
    application_config, registry, tmp_path, metadata
):
    app = _app(application_config, registry, tmp_path)
    image = np.zeros((384, 384, 3), dtype=np.uint8)
    for radius in (35, 55, 75, 95, 115, 135):
        cv2.circle(image, (173, 204), radius, (220, 220, 220), 2, cv2.LINE_AA)
    success, encoded = cv2.imencode(".png", image)
    assert success
    image_bytes = encoded.tobytes()
    experimental = metadata.model_copy(
        update={"analysis_mode": AnalysisMode.EXPERIMENTAL}
    )
    fields = {"image": ("synthetic.png", image_bytes, "image/png")}
    data = {"metadata": _metadata_json(experimental)}

    default_response = _request(app, "POST", "/analyze", files=fields, data=data)
    overlay_response = _request(
        app,
        "POST",
        "/analyze?include_overlays=true",
        files=fields,
        data=data,
    )

    assert default_response.status_code == 200, default_response.text
    default_body = default_response.json()
    assert default_body["analysis_mode"] == "EXPERIMENTAL"
    assert default_body["status"] == "MANUAL_REVIEW"
    assert (
        default_body["original_image_sha256"] == hashlib.sha256(image_bytes).hexdigest()
    )
    assert default_body["artifact_references"] == []
    assert overlay_response.status_code == 200
    references = overlay_response.json()["artifact_references"]
    assert {reference["artifact_type"] for reference in references} == {
        "centre_overlay",
        "ring_candidate_overlay",
        "polar_view",
    }
    for reference in references:
        decoded = base64.b64decode(reference["data_base64"])
        assert reference["retained"] is False
        assert hashlib.sha256(decoded).hexdigest() == reference["sha256"]


def test_invalid_metadata_returns_structured_validation_error(
    application_config, registry, tmp_path, metadata, jpeg_bytes
):
    app = _app(application_config, registry, tmp_path)
    invalid = metadata.model_dump(mode="json")
    invalid["eye"] = "LEFT"

    response = _request(
        app,
        "POST",
        "/analyze",
        files={"image": ("capture.jpg", jpeg_bytes, "image/jpeg")},
        data={"metadata": json.dumps(invalid)},
    )

    assert response.status_code == 422
    assert response.json()["code"] == "INVALID_METADATA"
    assert response.json()["errors"][0]["location"] == ["eye"]


def test_unknown_device_is_blocked(
    application_config, registry, tmp_path, metadata, jpeg_bytes
):
    app = _app(application_config, registry, tmp_path)
    unknown = metadata.model_dump(mode="json")
    unknown["device_version"] = "device_missing"

    response = _request(
        app,
        "POST",
        "/analyze",
        files={"image": ("capture.jpg", jpeg_bytes, "image/jpeg")},
        data={"metadata": json.dumps(unknown)},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "BLOCKED"
    assert "DEVICE_UNKNOWN" in response.json()["reason_codes"]


def test_temporary_upload_directory_is_cleaned_after_success_and_failure(
    application_config, registry, tmp_path, metadata, jpeg_bytes
):
    app = _app(application_config, registry, tmp_path)
    temporary_parent = tmp_path / "temporary"

    success = _request(
        app,
        "POST",
        "/analyze",
        files={"image": ("capture.jpg", jpeg_bytes, "image/jpeg")},
        data={"metadata": _metadata_json(metadata)},
    )
    failure = _request(
        app,
        "POST",
        "/analyze",
        files={"image": ("capture.jpg", b"corrupt", "image/jpeg")},
        data={"metadata": _metadata_json(metadata)},
    )

    assert success.status_code == 200
    assert failure.status_code == 200
    assert failure.json()["status"] == "RECAPTURE_REQUIRED"
    assert temporary_parent.is_dir()
    assert list(temporary_parent.iterdir()) == []


def test_upload_limit_returns_error_and_cleans_temp(
    application_config, registry, tmp_path, metadata, jpeg_bytes
):
    app = _app(application_config, registry, tmp_path, max_request_bytes=10)
    temporary_parent = tmp_path / "temporary"

    response = _request(
        app,
        "POST",
        "/analyze",
        files={"image": ("capture.jpg", jpeg_bytes, "image/jpeg")},
        data={"metadata": _metadata_json(metadata)},
    )

    assert response.status_code == 413
    assert response.json()["code"] == "REQUEST_TOO_LARGE"
    assert not temporary_parent.exists()


def test_chunked_request_limit_runs_before_multipart_parsing(
    application_config, registry, tmp_path
):
    app = _app(application_config, registry, tmp_path, max_request_bytes=64)
    boundary = b"limit-test"
    body_bytes = (
        b"--" + boundary + b"\r\n"
        b'Content-Disposition: form-data; name="metadata"\r\n\r\n'
        b"{}\r\n"
        b"--" + boundary + b"\r\n"
        b'Content-Disposition: form-data; name="image"; filename="capture.png"\r\n'
        b"Content-Type: image/png\r\n\r\n"
        + b"x" * (1024 * 1024)
        + b"\r\n--"
        + boundary
        + b"--\r\n"
    )

    class OversizedBody(httpx.AsyncByteStream):
        def __init__(self):
            self.yielded_chunks = 0

        async def __aiter__(self):
            self.yielded_chunks += 1
            yield body_bytes[:64]
            self.yielded_chunks += 1
            yield body_bytes[64:65]
            self.yielded_chunks += 1
            yield body_bytes[65:]

        async def aclose(self):
            return None

    body = OversizedBody()

    async def send():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            return await client.post(
                "/analyze",
                headers={"content-type": "multipart/form-data; boundary=limit-test"},
                content=body,
            )

    response = asyncio.run(send())

    assert response.status_code == 413
    assert response.json()["code"] == "REQUEST_TOO_LARGE"
    assert body.yielded_chunks == 2


@pytest.mark.parametrize(
    ("filename", "reason"),
    [
        ("capture.jpg", "IMAGE_EXTENSION_CONTENT_MISMATCH"),
        ("capture.gif", "IMAGE_UNSUPPORTED_FORMAT"),
    ],
)
def test_content_type_cannot_hide_invalid_upload_extension(
    application_config, registry, tmp_path, metadata, png_bytes, filename, reason
):
    app = _app(application_config, registry, tmp_path)

    response = _request(
        app,
        "POST",
        "/analyze",
        files={"image": (filename, png_bytes, "image/png")},
        data={"metadata": _metadata_json(metadata)},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "RECAPTURE_REQUIRED"
    assert reason in body["reason_codes"]
    assert not list((tmp_path / "temporary").iterdir())


def test_valid_filename_is_used_when_upload_mime_type_is_incorrect(
    application_config, registry, tmp_path, metadata, png_bytes
):
    app = _app(application_config, registry, tmp_path)

    response = _request(
        app,
        "POST",
        "/analyze",
        files={"image": ("capture.png", png_bytes, "image/jpeg")},
        data={"metadata": _metadata_json(metadata)},
    )

    assert response.status_code == 200
    assert response.json()["status"] == "MANUAL_REVIEW"
    assert (
        response.json()["original_image_sha256"]
        == hashlib.sha256(png_bytes).hexdigest()
    )


@pytest.mark.parametrize(
    "metadata_json",
    ["[" * 2000 + "0" + "]" * 2000, '{"eye":' + "1" * 5000 + "}"],
    ids=["deep_nesting", "oversized_integer"],
)
def test_metadata_exceeding_json_parser_limits_returns_validation_error(
    application_config, registry, tmp_path, jpeg_bytes, metadata_json
):
    app = _app(application_config, registry, tmp_path)

    response = _request(
        app,
        "POST",
        "/analyze",
        files={"image": ("capture.jpg", jpeg_bytes, "image/jpeg")},
        data={"metadata": metadata_json},
    )

    assert response.status_code == 422
    assert response.json()["code"] == "INVALID_METADATA"
    assert not (tmp_path / "temporary").exists()


def test_experimental_ai_mode_through_the_api(
    application_config, registry, tmp_path, metadata
):
    image = np.full((320, 360, 3), 30, np.uint8)
    for radius in range(30, 140, 12):
        cv2.circle(image, (181, 162), radius, (220, 220, 220), 3, cv2.LINE_AA)
    png_bytes = cv2.imencode(".png", image)[1].tobytes()
    request = metadata.model_copy(
        update={"analysis_mode": AnalysisMode.EXPERIMENTAL_AI}
    )
    classical = application_config.model_copy(
        update={
            "ring_extraction": application_config.ring_extraction.model_copy(
                update={"detector": "classical"}
            )
        }
    )
    app = _app(classical, registry, tmp_path)
    body = _request(
        app,
        "POST",
        "/analyze",
        files={"image": ("capture.png", png_bytes, "image/png")},
        data={"metadata": _metadata_json(request)},
    ).json()
    assert body["analysis_mode"] == "EXPERIMENTAL_AI"
    assert body["status"] == "MANUAL_REVIEW"
    assert body["image_space_rings"]["status"] == "TRACKED"
    assert body["image_space_rings"]["ring_identity_established"] is False
    assert body["original_image_sha256"] == hashlib.sha256(png_bytes).hexdigest()

    missing = application_config.model_copy(
        update={
            "ring_extraction": application_config.ring_extraction.model_copy(
                update={"detector": "ai", "model_path": str(tmp_path / "none.onnx")}
            )
        }
    )
    body = _request(
        _app(missing, registry, tmp_path),
        "POST",
        "/analyze",
        files={"image": ("capture.png", png_bytes, "image/png")},
        data={"metadata": _metadata_json(request)},
    ).json()
    assert "SEGMENTATION_MODEL_UNAVAILABLE" in body["reason_codes"]
    assert body["image_space_rings"] is None
