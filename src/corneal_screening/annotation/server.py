"""Local annotation and correction server (loopback only, no uploads).

Images are read from a local folder listed in a manifest with pseudonymous
``image_id`` values; the browser never sees file names or paths. Records are
written atomically under the annotation directory, and every save keeps the
previous version under ``history/`` together with a revision entry.

Run::

    python -m corneal_screening.annotation --images DIR --manifest CSV \
        --annotations artifacts/v2-ai-evaluation/annotation/records \
        [--suggestions DIR] [--subset CSV]
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import cv2
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, Response
from pydantic import ValidationError

from .export import export_masks
from .models import AnnotationRecord, Revision

STATIC = Path(__file__).with_name("static")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def create_app(
    images_dir: Path,
    manifest: Path,
    annotations_dir: Path,
    suggestions_dir: Path | None = None,
    subset: Path | None = None,
) -> FastAPI:
    images_dir, annotations_dir = Path(images_dir), Path(annotations_dir)
    with Path(manifest).open(newline="", encoding="utf-8") as handle:
        files = {
            row["image_id"]: images_dir / row["file"] for row in csv.DictReader(handle)
        }
    categories: dict[str, str] = {}
    if subset is not None:
        with Path(subset).open(newline="", encoding="utf-8") as handle:
            categories = {
                row["image_id"]: row.get("category", "")
                for row in csv.DictReader(handle)
            }
    app = FastAPI(title="KERASCAN ring annotation (local)")
    info_cache: dict[str, tuple[str, int, int]] = {}

    def image_path(image_id: str) -> Path:
        path = files.get(image_id)
        if path is None or not path.is_file():
            raise HTTPException(404, "unknown image")
        return path

    def image_info(image_id: str) -> tuple[str, int, int]:
        if image_id not in info_cache:
            path = image_path(image_id)
            image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if image is None:
                raise HTTPException(422, "image cannot be decoded")
            info_cache[image_id] = (_sha256(path), image.shape[1], image.shape[0])
        return info_cache[image_id]

    def record_path(image_id: str) -> Path:
        return annotations_dir / f"{image_id}.json"

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return (STATIC / "annotator.html").read_text(encoding="utf-8")

    @app.get("/api/images")
    def list_images() -> list[dict]:
        ids = sorted(categories) if categories else sorted(files)
        out = []
        for image_id in ids:
            if image_id not in files:
                continue
            status = None
            if record_path(image_id).is_file():
                status = json.loads(record_path(image_id).read_text())["status"]
            out.append(
                {
                    "image_id": image_id,
                    "status": status,
                    "category": categories.get(image_id, ""),
                    "has_suggestions": bool(
                        suggestions_dir
                        and (Path(suggestions_dir) / f"{image_id}.json").is_file()
                    ),
                }
            )
        return out

    @app.get("/api/images/{image_id}/file")
    def image_file(image_id: str):
        path = image_path(image_id)
        media = "image/png" if path.suffix.lower() == ".png" else "image/jpeg"
        return FileResponse(
            path, media_type=media, headers={"Cache-Control": "no-store"}
        )

    @app.get("/api/annotations/{image_id}")
    def get_record(image_id: str) -> dict:
        sha, width, height = image_info(image_id)
        if record_path(image_id).is_file():
            return json.loads(record_path(image_id).read_text())
        return AnnotationRecord(
            image_id=image_id, image_sha256=sha, image_width=width, image_height=height
        ).model_dump(mode="json", by_alias=True)

    @app.put("/api/annotations/{image_id}")
    def save_record(image_id: str, body: dict, note: str = "") -> dict:
        sha, width, height = image_info(image_id)
        body = {k: v for k, v in body.items() if k != "revisions"}
        previous = None
        if record_path(image_id).is_file():
            previous = json.loads(record_path(image_id).read_text())
        revisions = previous["revisions"] if previous else []
        try:
            record = AnnotationRecord.model_validate({**body, "revisions": revisions})
        except ValidationError as exc:
            raise HTTPException(422, json.loads(exc.json(include_url=False))) from exc
        if record.image_id != image_id or record.image_sha256 != sha:
            raise HTTPException(409, "record does not belong to this image")
        if (record.image_width, record.image_height) != (width, height):
            raise HTTPException(409, "record dimensions do not match the image")
        if previous is not None:
            history = annotations_dir / "history" / image_id
            _atomic_write(
                history / f"rev_{len(revisions):04d}.json",
                json.dumps(previous, indent=1),
            )
        record.revisions.append(
            Revision(
                revision=len(revisions) + 1,
                saved_at=datetime.now(UTC),
                annotator=record.annotator,
                status=record.status,
                object_count=len(record.objects),
                note=note[:500],
            )
        )
        data = record.model_dump(mode="json", by_alias=True)
        _atomic_write(record_path(image_id), json.dumps(data, indent=1))
        return data

    @app.get("/api/suggestions/{image_id}")
    def suggestions(image_id: str) -> dict:
        image_path(image_id)
        if suggestions_dir is None:
            return {"objects": []}
        path = Path(suggestions_dir) / f"{image_id}.json"
        if not path.is_file():
            return {"objects": []}
        return json.loads(path.read_text())

    @app.post("/api/annotations/{image_id}/export")
    def export(image_id: str) -> dict:
        image_path(image_id)
        if not record_path(image_id).is_file():
            raise HTTPException(404, "no saved record")
        record = AnnotationRecord.model_validate(
            json.loads(record_path(image_id).read_text())
        )
        written = export_masks(record, annotations_dir / "masks")
        return {"written": written}

    @app.get("/health")
    def health() -> Response:
        return Response("ok", media_type="text/plain")

    return app
