from __future__ import annotations

import asyncio
import struct
import zlib
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import pytest

st = pytest.importorskip("streamlit")

from streamlit.proto.Common_pb2 import FileURLs  # noqa: E402
from streamlit.runtime.uploaded_file_manager import (  # noqa: E402
    UploadedFile,
    UploadedFileRec,
)
from streamlit.testing.v1 import AppTest  # noqa: E402

from corneal_screening.application.api import create_app  # noqa: E402

APP_PATH = (
    Path(__file__).resolve().parents[2]
    / "src"
    / "corneal_screening"
    / "application"
    / "app.py"
)


@pytest.fixture
def local_api(monkeypatch, application_config, registry):
    app = create_app(application=application_config, registry=registry)

    def request(method, url, **kwargs):
        async def send():
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                return await client.request(method, urlsplit(url).path, **kwargs)

        return asyncio.run(send())

    monkeypatch.setattr(
        httpx, "get", lambda url, **kwargs: request("GET", url, **kwargs)
    )
    monkeypatch.setattr(
        httpx, "post", lambda url, **kwargs: request("POST", url, **kwargs)
    )
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _upload(monkeypatch, payload):
    upload = UploadedFile(
        UploadedFileRec("ui-upload", "capture.png", "image/png", payload), FileURLs()
    )
    monkeypatch.setattr(st, "file_uploader", lambda *args, **kwargs: upload)
    return AppTest.from_file(str(APP_PATH), default_timeout=30).run()


@pytest.mark.parametrize("payload_kind", ["unrecognized", "truncated_png"])
def test_corrupt_preview_keeps_submission_available_for_recapture_result(
    local_api, monkeypatch, png_bytes, payload_kind
):
    payload = b"not a PNG image" if payload_kind == "unrecognized" else png_bytes[:60]
    ui = _upload(monkeypatch, payload)

    assert not ui.exception
    assert any("preview" in entry.value.lower() for entry in ui.warning)
    assert any("JPG or PNG" in entry.value for entry in ui.warning)
    assert not ui.button[0].disabled

    ui.text_input[0].set_value("P001")
    ui.text_input[1].set_value("ui-session")
    ui.text_input[2].set_value("ui-operator")
    ui.selectbox[0].set_value("OD")
    ui.selectbox[1].set_value("device_v1")
    ui.button[0].click().run()

    assert not ui.exception
    assert any("RECAPTURE_REQUIRED" in entry.value for entry in ui.warning)
    assert any("IMAGE_CORRUPT" in entry.value for entry in ui.markdown)


def test_valid_png_preview_renders_and_keeps_submission_available(
    local_api, monkeypatch, png_bytes
):
    ui = _upload(monkeypatch, png_bytes)

    assert not ui.exception
    assert not ui.error
    assert not ui.warning
    assert len(ui.get("image")) == 1
    assert not ui.button[0].disabled


def test_oversized_png_header_keeps_the_form_available(
    local_api, monkeypatch, png_bytes
):
    ihdr = struct.pack(">II", 20_000, 20_000) + png_bytes[24:29]
    chunk = b"IHDR" + ihdr
    payload = (
        png_bytes[:12] + chunk + struct.pack(">I", zlib.crc32(chunk)) + png_bytes[33:]
    )

    ui = _upload(monkeypatch, payload)

    assert not ui.exception
    assert any("preview" in entry.value.lower() for entry in ui.warning)
    assert not ui.button[0].disabled


@pytest.mark.parametrize("category", ["acceptable", "blurred"])
def test_experimental_review_with_overlays(
    local_api, monkeypatch, project_root, category
):
    path = next((project_root / "tests/fixtures/images" / category).glob("*.png"))
    ui = _upload(monkeypatch, path.read_bytes())
    ui.radio[0].set_value("EXPERIMENTAL")
    ui.checkbox[0].set_value(True)
    ui.text_input[0].set_value("P001")
    ui.text_input[1].set_value("S01")
    ui.text_input[2].set_value("OP001")
    ui.selectbox[0].set_value("OD")
    ui.selectbox[1].select_index(1)
    ui.button[0].click().run()

    assert not ui.error and not ui.exception
    assert any("MANUAL_REVIEW" in item.value for item in ui.warning)
    metrics = {item.label: item.value for item in ui.metric}
    if category == "acceptable":
        # Rings are drawn 8 px apart; subpixel peaks may differ by hundredths.
        assert metrics["Mean spacing"].endswith(" px")
        assert abs(float(metrics["Mean spacing"].removesuffix(" px")) - 8.0) < 0.1
        assert metrics["Centre (x, y) in px"] == "(80.0, 60.0)"
        assert int(metrics["Tracked rings"]) > 1
        assert ui.table and len(ui.get("image")) > 1
    else:
        assert set(metrics.values()) == {"Unavailable"}
        assert any("CENTRE_DETECTION" in item.value for item in ui.markdown)
