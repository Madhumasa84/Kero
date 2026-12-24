"""FastAPI application for the offline local analysis service."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from threading import BoundedSemaphore, Lock

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError

from ..config import DeviceRegistry, load_default_runtime
from ..contracts import (
    AnalysisRequest,
    AnalysisResult,
    DeviceListing,
    DeviceListResponse,
)
from .service import AnalysisService

WEB_DIRECTORY = Path(__file__).with_name("web")


class UploadTooLargeError(ValueError):
    """Raised while streaming an upload beyond the application hard limit."""


class AnalysisRequestMiddleware:
    """Bound request size and queued uploads before multipart parsing."""

    def __init__(self, app, *, max_bytes: int, max_pending: int) -> None:
        self.app = app
        self.max_bytes = max_bytes
        self.slots = BoundedSemaphore(max_pending)

    async def __call__(self, scope, receive, send) -> None:
        # /analyze is the only POST endpoint. Also cover mounted deployments.
        if scope["type"] != "http" or scope["method"] != "POST":
            await self.app(scope, receive, send)
            return

        async def no_store_send(message) -> None:
            if message["type"] == "http.response.start":
                message["headers"] = [
                    (name, value)
                    for name, value in message.get("headers", ())
                    if name.lower() != b"cache-control"
                ] + [(b"cache-control", b"no-store")]
            await send(message)

        if not self.slots.acquire(blocking=False):
            response = JSONResponse(
                status_code=503,
                headers={"Retry-After": "1"},
                content={
                    "code": "ANALYSIS_BUSY",
                    "message": "The local analysis queue is full. Try again shortly.",
                },
            )
            await response(scope, receive, no_store_send)
            return
        try:
            await self._handle_request(scope, receive, no_store_send)
        finally:
            self.slots.release()

    async def _handle_request(self, scope, receive, send) -> None:
        async def reject() -> None:
            response = JSONResponse(
                status_code=413,
                content={
                    "code": "REQUEST_TOO_LARGE",
                    "message": "request body exceeds the application request limit",
                    "instruction": "Choose a smaller image or reduce the request size.",
                },
            )
            await response(scope, receive, send)

        for header_name, header_value in scope.get("headers", ()):
            if header_name.lower() == b"content-length":
                try:
                    content_length = int(header_value)
                except ValueError:
                    break
                if content_length > self.max_bytes:
                    await reject()
                    return
                break

        received = 0
        rejected = False

        async def limited_receive():
            nonlocal received, rejected
            message = await receive()
            if message["type"] == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_bytes:
                    rejected = True
                    await reject()
                    return {"type": "http.disconnect"}
            return message

        async def limited_send(message) -> None:
            if not rejected:
                await send(message)

        try:
            await self.app(scope, limited_receive, limited_send)
        except Exception:
            if not rejected:
                raise


class ApiRuntime:
    def __init__(
        self,
        application,
        registry: DeviceRegistry,
    ) -> None:
        self.application = application
        self.registry = registry
        self._analysis_lock = Lock()
        self.service = AnalysisService(
            registry,
            software_version=application.software_version,
            experimental_configuration=application.experimental,
            ring_extraction_configuration=application.ring_extraction,
        )

    def analyze(
        self,
        image_path: Path,
        metadata: AnalysisRequest,
        *,
        include_overlays: bool,
    ) -> AnalysisResult:
        # Keep pixel-heavy work serialized while the event loop serves requests.
        with self._analysis_lock:
            return self.service.analyze(
                image_path, metadata, include_overlays=include_overlays
            )


class _TemporaryUpload:
    """Transfer temporary-file cleanup to an analysis worker when it starts."""

    def __init__(self, parent: Path | None, suffix: str) -> None:
        self.directory = tempfile.TemporaryDirectory(
            prefix="kerascan-upload-", dir=str(parent) if parent else None
        )
        self.path = Path(self.directory.name) / f"image{suffix}"
        self._lock = Lock()
        self._started = False
        self._released = False

    def analyze(
        self, runtime: ApiRuntime, metadata: AnalysisRequest, *, include_overlays: bool
    ) -> AnalysisResult:
        with self._lock:
            if self._released:
                raise RuntimeError("upload was released before analysis started")
            self._started = True
        try:
            return runtime.analyze(
                self.path, metadata, include_overlays=include_overlays
            )
        finally:
            self.directory.cleanup()

    def release(self) -> None:
        with self._lock:
            if self._started or self._released:
                return
            self._released = True
        self.directory.cleanup()


def _validation_details(error: ValidationError) -> list[dict[str, object]]:
    return [
        {
            "location": [str(part) for part in item.get("loc", ())],
            "message": item.get("msg", "invalid value"),
            "type": item.get("type", "value_error"),
        }
        for item in error.errors()
    ]


def _metadata_error(
    message: str, errors: list[dict[str, object]] | None = None
) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "code": "INVALID_METADATA",
            "message": message,
            "errors": errors or [],
            "instruction": (
                "Provide valid JSON metadata with timezone-aware "
                "capture_timestamp and eye OD or OS."
            ),
        },
    )


def _parse_metadata(metadata_json: str) -> AnalysisRequest | JSONResponse:
    try:
        value = json.loads(metadata_json)
    except json.JSONDecodeError as exc:
        return _metadata_error(f"metadata is not valid JSON: {exc.msg}")
    except (ValueError, RecursionError):
        return _metadata_error("metadata exceeds supported JSON parsing limits")
    if not isinstance(value, dict):
        return _metadata_error("metadata must be a JSON object")
    try:
        return AnalysisRequest.model_validate(value)
    except ValidationError as exc:
        return _metadata_error(
            "metadata failed contract validation", _validation_details(exc)
        )


def _upload_suffix(upload: UploadFile) -> str:
    filename_suffix = Path(upload.filename or "").suffix.lower()
    if filename_suffix:
        return (
            filename_suffix if filename_suffix in {".jpg", ".jpeg", ".png"} else ".bin"
        )
    content_type_suffix = {
        "image/jpeg": ".jpg",
        "image/png": ".png",
    }
    if upload.content_type in content_type_suffix:
        return content_type_suffix[upload.content_type]
    return ".bin"


async def _write_upload(upload: UploadFile, destination: Path, max_bytes: int) -> None:
    written = 0
    with destination.open("wb") as target:
        while chunk := await upload.read(1024 * 1024):
            written += len(chunk)
            if written > max_bytes:
                raise UploadTooLargeError
            target.write(chunk)


def create_app(
    *,
    application=None,
    registry: DeviceRegistry | None = None,
    project_root: str | Path | None = None,
) -> FastAPI:
    """Create an app with injectable runtime dependencies for integration tests."""

    if application is None or registry is None:
        loaded_application, loaded_registry = load_default_runtime(project_root)
        application = application or loaded_application
        registry = registry or loaded_registry
    runtime = ApiRuntime(application, registry)

    app = FastAPI(
        title="KERASCAN local analysis API",
        version=application.software_version,
        description=(
            "Offline image-processing prototype. MOCK remains the default; "
            "EXPERIMENTAL returns uncalibrated image-space measurements, "
            "EXPERIMENTAL_AI returns centre-independent ring tracks and "
            "EXPERIMENTAL_HYBRID returns v2.1 hybrid ring tracks, all for "
            "manual review."
        ),
    )
    app.state.runtime = runtime
    app.add_middleware(
        AnalysisRequestMiddleware,
        max_bytes=application.max_request_bytes,
        max_pending=application.max_pending_analyses,
    )

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {
            "status": "ok",
            "service": "kerascan",
            "software_version": application.software_version,
            "analysis_mode": "MOCK",
        }

    @app.get("/devices", response_model=DeviceListResponse)
    async def devices() -> DeviceListResponse:
        return DeviceListResponse(
            devices=[
                DeviceListing(
                    device_version=record.configuration.device_version,
                    display_name=record.configuration.display_name,
                    device_configuration_hash=record.calibration.device_configuration_hash,
                    calibration_status=record.calibration.status,
                    calibration_identifier=record.calibration.calibration_identifier,
                )
                for record in registry.records()
            ]
        )

    @app.post("/analyze", response_model=AnalysisResult)
    async def analyze(
        image: UploadFile = File(  # noqa: B008
            ..., description="JPEG or PNG capture"
        ),
        metadata: str = Form(..., description="JSON-encoded AnalysisRequest"),
        include_overlays: bool = False,
    ) -> AnalysisResult | JSONResponse:
        parsed_metadata = _parse_metadata(metadata)
        if isinstance(parsed_metadata, JSONResponse):
            await image.close()
            return parsed_metadata

        temporary_root = application.storage.temporary_directory
        temporary_parent: Path | None = None

        try:
            if temporary_root is not None:
                temporary_parent = Path(temporary_root)
                temporary_parent.mkdir(parents=True, exist_ok=True)
            temporary_upload = _TemporaryUpload(temporary_parent, _upload_suffix(image))
            try:
                await _write_upload(
                    image,
                    temporary_upload.path,
                    application.max_request_bytes,
                )
                return await run_in_threadpool(
                    temporary_upload.analyze,
                    runtime,
                    parsed_metadata,
                    include_overlays=include_overlays,
                )
            finally:
                temporary_upload.release()
        except UploadTooLargeError:
            return JSONResponse(
                status_code=413,
                content={
                    "code": "IMAGE_TOO_LARGE",
                    "message": "uploaded image exceeds the application upload limit",
                    "instruction": "Choose a smaller JPEG or PNG image.",
                },
            )
        finally:
            await image.close()

    @app.get("/", include_in_schema=False)
    async def review_page() -> RedirectResponse:
        return RedirectResponse("ui/")

    # Same origin as the API, so the page needs no cross-origin access.
    app.mount("/ui", StaticFiles(directory=WEB_DIRECTORY, html=True), name="ui")

    return app


app = create_app()

__all__ = ["app", "create_app"]
