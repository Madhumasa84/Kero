from __future__ import annotations

import base64
import hashlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from corneal_screening.contracts import ReasonCode
from corneal_screening.image_processing import (
    ImageLoadError,
    ImageLoadLimits,
    load_image,
)

KNOWN_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)
KNOWN_PNG_SHA256 = "431ced6916a2a21a156e38701afe55bbd7f88969fbbfc56d7fe099d47f265460"


def assert_image_error(path: Path, code: ReasonCode, limits=None) -> ImageLoadError:
    with pytest.raises(ImageLoadError) as raised:
        load_image(path, limits)

    assert raised.value.code == code
    assert raised.value.message
    assert raised.value.instruction

    return raised.value


def test_loads_valid_jpeg_and_preserves_source(valid_jpeg_path: Path):
    before = valid_jpeg_path.read_bytes()
    loaded = load_image(valid_jpeg_path)

    assert loaded.image_format.value == "JPEG"
    assert loaded.width_px == 16
    assert loaded.height_px == 12
    assert loaded.channel_count == 3
    assert loaded.original_bytes == before
    assert loaded.working_array.flags.writeable is False
    assert valid_jpeg_path.read_bytes() == before


def test_loads_valid_png(valid_png_path: Path):
    loaded = load_image(valid_png_path)

    assert loaded.image_format.value == "PNG"
    assert (loaded.width_px, loaded.height_px, loaded.channel_count) == (10, 8, 3)
    assert loaded.orientation_transformation == "none"


def test_known_fixture_hash(tmp_path: Path):
    path = tmp_path / "known.png"
    path.write_bytes(KNOWN_PNG)

    loaded = load_image(path)

    assert hashlib.sha256(KNOWN_PNG).hexdigest() == KNOWN_PNG_SHA256
    assert loaded.original_sha256 == KNOWN_PNG_SHA256


def test_missing_file_has_typed_error(tmp_path: Path):
    error = assert_image_error(tmp_path / "missing.jpg", ReasonCode.IMAGE_READ_ERROR)

    assert "existing" in error.instruction


def test_empty_file_has_typed_error(tmp_path: Path):
    path = tmp_path / "empty.jpg"
    path.write_bytes(b"")

    error = assert_image_error(path, ReasonCode.IMAGE_EMPTY)

    assert error.original_sha256 == hashlib.sha256(b"").hexdigest()


def test_corrupt_file_has_typed_error(tmp_path: Path):
    path = tmp_path / "corrupt.jpg"
    path.write_bytes(b"not an image")

    assert_image_error(path, ReasonCode.IMAGE_CORRUPT)


def test_unsupported_extension_is_rejected(tmp_path: Path, png_bytes: bytes):
    path = tmp_path / "capture.gif"
    path.write_bytes(png_bytes)

    assert_image_error(path, ReasonCode.IMAGE_UNSUPPORTED_FORMAT)


def test_extension_content_mismatch_is_rejected(tmp_path: Path, png_bytes: bytes):
    path = tmp_path / "capture.jpg"
    path.write_bytes(png_bytes)

    assert_image_error(path, ReasonCode.IMAGE_EXTENSION_CONTENT_MISMATCH)


def test_upload_size_limit_is_enforced(valid_jpeg_path: Path):
    size = valid_jpeg_path.stat().st_size
    limits = ImageLoadLimits(max_upload_bytes=size - 1)

    error = assert_image_error(valid_jpeg_path, ReasonCode.IMAGE_TOO_LARGE, limits)

    assert str(size) in error.message


def test_decoded_dimension_limit_is_enforced(valid_png_path: Path):
    limits = ImageLoadLimits(max_decoded_width_px=9)

    assert_image_error(valid_png_path, ReasonCode.IMAGE_DIMENSIONS_EXCEEDED, limits)


def test_upload_size_exactly_at_limit_is_accepted(valid_jpeg_path: Path):
    size = valid_jpeg_path.stat().st_size

    loaded = load_image(
        valid_jpeg_path,
        ImageLoadLimits(max_upload_bytes=size),
    )

    assert loaded.original_size_bytes == size


def test_decoded_height_limit_is_enforced(valid_png_path: Path):
    limits = ImageLoadLimits(max_decoded_height_px=7)

    assert_image_error(
        valid_png_path,
        ReasonCode.IMAGE_DIMENSIONS_EXCEEDED,
        limits,
    )


def test_jpeg_extension_is_accepted(tmp_path: Path, jpeg_bytes: bytes):
    path = tmp_path / "synthetic_capture.jpeg"
    path.write_bytes(jpeg_bytes)

    loaded = load_image(path)

    assert loaded.image_format.value == "JPEG"


def test_decoded_pixel_limit_is_enforced(valid_png_path: Path):
    limits = ImageLoadLimits(max_decoded_pixels=79)

    assert_image_error(
        valid_png_path,
        ReasonCode.IMAGE_DIMENSIONS_EXCEEDED,
        limits,
    )


def test_exact_dimension_and_pixel_limits_are_accepted(valid_png_path: Path):
    limits = ImageLoadLimits(
        max_decoded_width_px=10,
        max_decoded_height_px=8,
        max_decoded_pixels=80,
    )

    loaded = load_image(valid_png_path, limits)

    assert (loaded.width_px, loaded.height_px) == (10, 8)


def test_grayscale_png_reports_one_channel(tmp_path: Path):
    image = np.full((6, 7), 128, dtype=np.uint8)
    success, encoded = cv2.imencode(".png", image)

    assert success

    path = tmp_path / "synthetic_grayscale.png"
    path.write_bytes(encoded.tobytes())

    loaded = load_image(path)

    assert loaded.channel_count == 1
    assert loaded.working_array.flags.writeable is False


def test_alpha_png_reports_four_channels(tmp_path: Path):
    image = np.zeros((6, 7, 4), dtype=np.uint8)
    image[:, :, 3] = 255
    success, encoded = cv2.imencode(".png", image)

    assert success

    path = tmp_path / "synthetic_alpha.png"
    path.write_bytes(encoded.tobytes())

    loaded = load_image(path)

    assert loaded.channel_count == 4
    assert loaded.working_array.flags.writeable is False


def test_upload_limit_bounds_the_file_read(valid_png_path: Path, monkeypatch):
    limit = 16
    open_file = Path.open
    read_sizes = []

    class TrackedFile:
        def __init__(self, source):
            self.source = source

        def __enter__(self):
            self.source.__enter__()
            return self

        def __exit__(self, *args):
            return self.source.__exit__(*args)

        def read(self, size=-1):
            read_sizes.append(size)
            return self.source.read(size)

    def tracked_open(path, *args, **kwargs):
        return TrackedFile(open_file(path, *args, **kwargs))

    monkeypatch.setattr(Path, "open", tracked_open)

    error = assert_image_error(
        valid_png_path,
        ReasonCode.IMAGE_TOO_LARGE,
        ImageLoadLimits(max_upload_bytes=limit),
    )

    assert read_sizes and all(0 < size <= limit + 1 for size in read_sizes)
    assert error.original_sha256 is None


@pytest.mark.parametrize("image_format", ["png", "jpg"])
@pytest.mark.parametrize(
    "limit",
    [
        {"max_decoded_width_px": 9},
        {"max_decoded_height_px": 7},
        {"max_decoded_pixels": 79},
    ],
)
def test_dimension_limits_reject_before_decoding(
    tmp_path: Path, monkeypatch, image_format, limit
):
    image = np.zeros((8, 10, 3), dtype=np.uint8)
    success, encoded = cv2.imencode(f".{image_format}", image)
    assert success
    path = tmp_path / f"capture.{image_format}"
    path.write_bytes(encoded.tobytes())

    def unexpected_decode(*args, **kwargs):
        pytest.fail("oversized image reached the decoder")

    monkeypatch.setattr(cv2, "imdecode", unexpected_decode)

    assert_image_error(
        path, ReasonCode.IMAGE_DIMENSIONS_EXCEEDED, ImageLoadLimits(**limit)
    )


def test_overlong_image_path_has_typed_read_error(tmp_path: Path):
    path = tmp_path / ("a" * 256 + ".jpg")

    assert_image_error(path, ReasonCode.IMAGE_READ_ERROR)


@pytest.mark.parametrize("operation", ["exists", "is_file", "open"])
def test_file_system_errors_are_typed(valid_png_path: Path, monkeypatch, operation):
    def unreadable(*args, **kwargs):
        raise PermissionError("test access denied")

    monkeypatch.setattr(Path, operation, unreadable)

    assert_image_error(valid_png_path, ReasonCode.IMAGE_READ_ERROR)


@pytest.mark.parametrize(
    "field_name",
    [
        "max_upload_bytes",
        "max_decoded_width_px",
        "max_decoded_height_px",
        "max_decoded_pixels",
    ],
)
@pytest.mark.parametrize(
    "value", [True, False, 0, -1, 1.0, 0.5, float("nan"), float("inf"), "2", None]
)
def test_image_limits_require_positive_integers(field_name, value):
    with pytest.raises(ValueError, match="positive integer"):
        ImageLoadLimits(**{field_name: value})


def test_postdecode_dimensions_are_still_checked(valid_png_path: Path, monkeypatch):
    def larger_decode(*args, **kwargs):
        return np.zeros((9, 10, 3), dtype=np.uint8)

    monkeypatch.setattr(cv2, "imdecode", larger_decode)

    assert_image_error(
        valid_png_path,
        ReasonCode.IMAGE_DIMENSIONS_EXCEEDED,
        ImageLoadLimits(max_decoded_height_px=8),
    )


def test_progressive_jpeg_remains_supported(tmp_path: Path):
    image = np.full((8, 10, 3), 100, dtype=np.uint8)
    success, encoded = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_PROGRESSIVE, 1])
    assert success
    path = tmp_path / "progressive.jpg"
    path.write_bytes(encoded.tobytes())

    loaded = load_image(path)

    assert (loaded.width_px, loaded.height_px, loaded.channel_count) == (10, 8, 3)


def test_jpeg_metadata_segments_are_skipped(valid_jpeg_path: Path):
    content = valid_jpeg_path.read_bytes()
    # A comment may contain bytes that resemble a different frame header.
    comment = b"\xff\xc0\x00\x0b\x08\x7f\xff\x7f\xff\x01\x01\x11\x00"
    segment = b"\xff\xfe" + (len(comment) + 2).to_bytes(2, "big") + comment
    valid_jpeg_path.write_bytes(content[:2] + segment + content[2:])

    loaded = load_image(valid_jpeg_path)

    assert (loaded.width_px, loaded.height_px) == (16, 12)


def test_sixteen_bit_png_preserves_dtype(tmp_path: Path):
    image = np.full((8, 10, 4), 50000, dtype=np.uint16)
    success, encoded = cv2.imencode(".png", image)
    assert success
    path = tmp_path / "sixteen-bit.png"
    path.write_bytes(encoded.tobytes())

    loaded = load_image(path)

    assert loaded.working_array.dtype == np.uint16
    np.testing.assert_array_equal(loaded.working_array, image)
