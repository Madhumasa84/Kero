"""Annotation record contract for Placido ring ground truth.

Coordinates are original-image pixels (x right, y down, pixel centres at
integers), never display coordinates. Every object carries provenance:

* ``human``: drawn by the annotator;
* ``model_suggestion``: an unverified prediction shown as a suggestion;
* ``model_suggestion_accepted``: a suggestion the annotator explicitly
  accepted without changing it;
* ``model_suggestion_edited``: a suggestion the annotator accepted and edited.

A record can only be marked ``verified`` when it has a named annotator and
contains no ``model_suggestion`` objects, so a prediction is never silently
promoted to ground truth.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

SCHEMA = "kerascan-ring-annotation/1"


class AnnotationStatus(str, Enum):
    DRAFT = "draft"
    IN_REVIEW = "in_review"
    VERIFIED = "verified"
    REJECTED = "rejected"


class ObjectKind(str, Enum):
    RING_CENTRELINE = "ring_centreline"
    RING_BOUNDARY = "ring_boundary"
    OCCLUDED_REGION = "occluded_region"
    UNCERTAIN_REGION = "uncertain_region"


class Provenance(str, Enum):
    HUMAN = "human"
    MODEL_SUGGESTION = "model_suggestion"
    MODEL_SUGGESTION_ACCEPTED = "model_suggestion_accepted"
    MODEL_SUGGESTION_EDITED = "model_suggestion_edited"


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Point(_Strict):
    x: float = Field(allow_inf_nan=False)
    y: float = Field(allow_inf_nan=False)


class AnnotationObject(_Strict):
    id: str = Field(min_length=1, max_length=64)
    kind: ObjectKind
    ring_label: int | None = Field(default=None, ge=1, le=64)
    points: list[tuple[float, float]] = Field(min_length=1, max_length=20000)
    closed: bool = False
    provenance: Provenance = Provenance.HUMAN
    source_model_sha256: str | None = Field(default=None, max_length=64)

    @field_validator("points")
    @classmethod
    def _finite(cls, points):
        for x, y in points:
            if not (abs(x) < 1e6 and abs(y) < 1e6):
                raise ValueError("points must be finite image coordinates")
        return points

    @model_validator(mode="after")
    def _shape(self):
        regions = {ObjectKind.OCCLUDED_REGION, ObjectKind.UNCERTAIN_REGION}
        if self.kind in regions and len(self.points) < 3:
            raise ValueError("regions need at least three points")
        if self.kind not in regions and len(self.points) < 2:
            raise ValueError("lines need at least two points")
        return self


class Revision(_Strict):
    revision: int = Field(ge=1)
    saved_at: datetime
    annotator: str = Field(max_length=64)
    status: AnnotationStatus
    object_count: int = Field(ge=0)
    note: str = Field(default="", max_length=500)


class AnnotationRecord(_Strict):
    schema_id: str = Field(default=SCHEMA, alias="schema")
    image_id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    image_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    image_width: int = Field(ge=1)
    image_height: int = Field(ge=1)
    status: AnnotationStatus = AnnotationStatus.DRAFT
    annotator: str = Field(default="", max_length=64)
    centre: Point | None = None
    objects: list[AnnotationObject] = Field(default_factory=list, max_length=2000)
    notes: str = Field(default="", max_length=4000)
    revisions: list[Revision] = Field(default_factory=list)

    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    @model_validator(mode="after")
    def _verification_rules(self):
        if self.status is AnnotationStatus.VERIFIED:
            if not self.annotator.strip():
                raise ValueError("a verified record needs a named annotator")
            if any(o.provenance is Provenance.MODEL_SUGGESTION for o in self.objects):
                raise ValueError(
                    "unreviewed model suggestions remain; accept, edit or delete "
                    "each one before marking the record verified"
                )
        return self
