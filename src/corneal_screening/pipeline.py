"""Shared MOCK and experimental pipeline orchestration."""

from __future__ import annotations

import base64
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

from . import SOFTWARE_VERSION
from .audit.hashing import hash_device_configuration
from .calibration.validation import validate_calibration_package
from .contracts import (
    AnalysisMode,
    AnalysisRequest,
    AnalysisResult,
    ArtifactReference,
    CalibrationStatus,
    CalibrationValidation,
    CentreInformation,
    CentreStatus,
    DeviceConfiguration,
    ExperimentalConfiguration,
    ExtractedRing,
    FeatureMeasurements,
    ImageSpaceRingExtraction,
    InferredRingLink,
    MeasurementValidity,
    Point2D,
    QualityMeasurements,
    ReasonCode,
    ResultStatus,
    RingExtractionConfiguration,
    RingTrackingInformation,
    RingTrackingStatus,
    StageExecution,
    StageName,
    StageState,
)
from .image_processing import (
    ExperimentalArtifacts,
    ImageLoadError,
    ImageLoadLimits,
    LoadedImage,
    assess_quality,
    detect_ring_candidates,
    estimate_centre,
    extract_geometric_features,
    load_image,
    render_experimental_artifacts,
    sample_polar,
    track_ring_candidates,
)
from .referral.policy import decide_mock_outcome
from .ring_extraction import hybrid as ring_hybrid
from .ring_extraction.extractor import (
    ALGORITHM_VERSION,
    ExtractionSettings,
    extract_rings,
)
from .ring_extraction.segmentation import ModelUnavailableError, load_cached_model
from .ring_extraction.visualize import review_overlays


def _now() -> datetime:
    return datetime.now(timezone.utc)  # noqa: UP017


def _stage(
    stage_name: StageName,
    state: StageState,
    message: str,
    reason_codes: list[ReasonCode] | None = None,
) -> StageExecution:
    if state == StageState.NOT_RUN:
        started_at = finished_at = None
    else:
        started_at = _now()
        finished_at = _now()
    return StageExecution(
        stage_name=stage_name,
        state=state,
        started_at=started_at,
        finished_at=finished_at,
        reason_codes=reason_codes or [],
        message=message,
    )


def _unimplemented_stages() -> list[StageExecution]:
    message = "Not implemented in Week 1; no analysis was performed."
    return [
        _stage(
            stage_name,
            StageState.NOT_RUN,
            message,
            [ReasonCode.STAGE_NOT_IMPLEMENTED],
        )
        for stage_name in (
            StageName.QUALITY_ASSESSMENT,
            StageName.CENTRE_DETECTION,
            StageName.SEGMENTATION,
            StageName.POLAR_SAMPLING,
            StageName.RING_TRACKING,
            StageName.FEATURE_EXTRACTION,
        )
    ]


def _blocked_processing_stages(message: str) -> list[StageExecution]:
    return [
        _stage(stage_name, StageState.BLOCKED, message)
        for stage_name in (
            StageName.QUALITY_ASSESSMENT,
            StageName.CENTRE_DETECTION,
            StageName.SEGMENTATION,
            StageName.POLAR_SAMPLING,
            StageName.RING_TRACKING,
            StageName.FEATURE_EXTRACTION,
        )
    ]


def _base_result_kwargs(
    metadata: AnalysisRequest,
    *,
    software_version: str,
    device_configuration_hash: str | None,
    calibration_status: CalibrationStatus,
    calibration_identifier: str | None,
    original_image_sha256: str | None,
    quality_measurements: QualityMeasurements,
    status: ResultStatus,
    reason_codes: list[ReasonCode],
    message: str,
    stages: list[StageExecution],
    processing_configuration_version: str | None = None,
) -> dict:
    return {
        "schema_version": metadata.schema_version,
        "software_version": software_version,
        "analysis_id": uuid4(),
        "analysis_mode": metadata.analysis_mode,
        "timestamp": _now(),
        "anonymous_patient_id": metadata.anonymous_patient_id,
        "eye": metadata.eye,
        "capture_session_id": metadata.capture_session_id,
        "operator_id": metadata.operator_id,
        "capture_timestamp": metadata.capture_timestamp,
        "status": status,
        "reason_codes": reason_codes,
        "message": message,
        "stage_execution": stages,
        "device_version": metadata.device_version,
        "device_configuration_hash": device_configuration_hash,
        "calibration_status": calibration_status,
        "calibration_identifier": calibration_identifier,
        "processing_configuration_version": processing_configuration_version,
        "original_image_sha256": original_image_sha256,
        "quality_measurements": quality_measurements,
        "centre_information": CentreInformation(),
        "ring_tracking": RingTrackingInformation(),
        "features": FeatureMeasurements(),
        "artifact_references": [],
    }


def _image_limits(device_config: DeviceConfiguration) -> ImageLoadLimits:
    limits = device_config.runtime_limits
    return ImageLoadLimits(
        max_upload_bytes=limits.max_upload_bytes,
        max_decoded_width_px=limits.max_decoded_width_px,
        max_decoded_height_px=limits.max_decoded_height_px,
        max_decoded_pixels=limits.max_decoded_pixels,
        supported_extensions=tuple(limits.supported_extensions),
    )


def _quality_from_image(image: LoadedImage) -> QualityMeasurements:
    return QualityMeasurements(
        image_width_px=image.width_px,
        image_height_px=image.height_px,
        channel_count=image.channel_count,
        source_format=image.image_format,
        orientation_transformation=image.orientation_transformation,
    )


def _calibration_stage(calibration: CalibrationValidation) -> StageExecution:
    if calibration.status == CalibrationStatus.VALIDATED and calibration.compatible:
        return _stage(
            StageName.CALIBRATION_VALIDATION,
            StageState.PASSED,
            calibration.message,
        )
    return _stage(
        StageName.CALIBRATION_VALIDATION,
        StageState.FAILED,
        calibration.message,
        calibration.reason_codes,
    )


def _result_for_image_error(
    metadata: AnalysisRequest,
    *,
    software_version: str,
    device_configuration_hash: str,
    calibration: CalibrationValidation,
    error: ImageLoadError,
) -> AnalysisResult:
    stages = [
        _stage(
            StageName.INPUT_VALIDATION,
            StageState.PASSED,
            "Metadata validated before image loading.",
        ),
        _stage(
            StageName.DEVICE_CONFIGURATION_VALIDATION,
            StageState.PASSED,
            "Device configuration matches the request.",
        ),
        _stage(
            StageName.IMAGE_LOADING,
            StageState.FAILED,
            error.message,
            [error.code],
        ),
        _calibration_stage(calibration),
        *_blocked_processing_stages("Blocked because image loading failed."),
        _stage(
            StageName.OUTCOME_POLICY,
            StageState.PASSED,
            "Recapture is required; no clinical decision was generated.",
        ),
    ]
    reasons = [error.code, ReasonCode.CLINICAL_OUTPUT_BLOCKED]
    if calibration.status != CalibrationStatus.VALIDATED:
        reasons.extend(calibration.reason_codes)
    message = f"{error.message} {error.instruction}"
    return AnalysisResult(
        **_base_result_kwargs(
            metadata,
            software_version=software_version,
            device_configuration_hash=device_configuration_hash,
            calibration_status=calibration.status,
            calibration_identifier=calibration.calibration_identifier,
            original_image_sha256=error.original_sha256,
            quality_measurements=QualityMeasurements(),
            status=ResultStatus.RECAPTURE_REQUIRED,
            reason_codes=list(dict.fromkeys(reasons)),
            message=message,
            stages=stages,
        )
    )


def build_unknown_device_result(
    metadata: AnalysisRequest,
    *,
    software_version: str = SOFTWARE_VERSION,
) -> AnalysisResult:
    """Build a schema-valid blocked response without loading an unknown device."""

    stages = [
        _stage(
            StageName.INPUT_VALIDATION,
            StageState.PASSED,
            "Metadata validated before device lookup.",
        ),
        _stage(
            StageName.DEVICE_CONFIGURATION_VALIDATION,
            StageState.FAILED,
            "The requested device version is not configured.",
            [ReasonCode.DEVICE_UNKNOWN],
        ),
        _stage(
            StageName.IMAGE_LOADING,
            StageState.BLOCKED,
            "Blocked because the device configuration is unknown.",
        ),
        _stage(
            StageName.CALIBRATION_VALIDATION,
            StageState.BLOCKED,
            "Blocked because the device configuration is unknown.",
        ),
        *_blocked_processing_stages(
            "Blocked because the device configuration is unknown."
        ),
        _stage(
            StageName.OUTCOME_POLICY,
            StageState.PASSED,
            "Unknown device blocked before any clinical decision.",
        ),
    ]
    return AnalysisResult(
        **_base_result_kwargs(
            metadata,
            software_version=software_version,
            device_configuration_hash=None,
            calibration_status=CalibrationStatus.MISSING,
            calibration_identifier=None,
            original_image_sha256=None,
            quality_measurements=QualityMeasurements(),
            status=ResultStatus.BLOCKED,
            reason_codes=[
                ReasonCode.DEVICE_UNKNOWN,
                ReasonCode.CLINICAL_OUTPUT_BLOCKED,
            ],
            message="The requested device is not configured; analysis is blocked.",
            stages=stages,
        )
    )


def analyze_capture(
    image_path: str | Path,
    metadata: AnalysisRequest,
    device_config: DeviceConfiguration,
    *,
    software_version: str = SOFTWARE_VERSION,
    experimental_configuration: ExperimentalConfiguration | None = None,
    include_overlays: bool = False,
    calibration: CalibrationValidation | None = None,
    ring_extraction_configuration: RingExtractionConfiguration | None = None,
) -> AnalysisResult:
    """Run MOCK or explicitly requested experimental image-space analysis."""

    if not isinstance(metadata, AnalysisRequest):
        metadata = AnalysisRequest.model_validate(metadata)

    device_hash = hash_device_configuration(device_config)
    if metadata.device_version != device_config.device_version:
        calibration = CalibrationValidation(
            status=CalibrationStatus.INVALID,
            calibration_identifier=None,
            device_configuration_hash=device_hash,
            compatible=False,
            reason_codes=[ReasonCode.DEVICE_CONFIGURATION_MISMATCH],
            message=(
                "Request device version does not match the supplied device "
                "configuration."
            ),
        )
        stages = [
            _stage(
                StageName.INPUT_VALIDATION,
                StageState.PASSED,
                "Metadata validated before device configuration validation.",
            ),
            _stage(
                StageName.DEVICE_CONFIGURATION_VALIDATION,
                StageState.FAILED,
                calibration.message,
                calibration.reason_codes,
            ),
            _stage(
                StageName.IMAGE_LOADING,
                StageState.BLOCKED,
                "Blocked because device configuration validation failed.",
            ),
            _stage(
                StageName.CALIBRATION_VALIDATION,
                StageState.BLOCKED,
                "Blocked because device configuration validation failed.",
            ),
            *_blocked_processing_stages(
                "Blocked because device configuration validation failed."
            ),
            _stage(
                StageName.OUTCOME_POLICY,
                StageState.PASSED,
                "Configuration mismatch blocked before any clinical decision.",
            ),
        ]
        return AnalysisResult(
            **_base_result_kwargs(
                metadata,
                software_version=software_version,
                device_configuration_hash=device_hash,
                calibration_status=CalibrationStatus.INVALID,
                calibration_identifier=None,
                original_image_sha256=None,
                quality_measurements=QualityMeasurements(),
                status=ResultStatus.BLOCKED,
                reason_codes=[
                    ReasonCode.DEVICE_CONFIGURATION_MISMATCH,
                    ReasonCode.CLINICAL_OUTPUT_BLOCKED,
                ],
                message=(
                    "Request device version is incompatible with the supplied "
                    "configuration; analysis is blocked."
                ),
                stages=stages,
            )
        )

    if calibration is None or calibration.device_configuration_hash != device_hash:
        calibration = validate_calibration_package(device_config)
    try:
        loaded = load_image(image_path, _image_limits(device_config))
    except ImageLoadError as exc:
        return _result_for_image_error(
            metadata,
            software_version=software_version,
            device_configuration_hash=device_hash,
            calibration=calibration,
            error=exc,
        )

    if metadata.analysis_mode is AnalysisMode.EXPERIMENTAL:
        return _analyze_experimental_image(
            loaded,
            metadata,
            calibration,
            device_hash,
            software_version=software_version,
            configuration=experimental_configuration or ExperimentalConfiguration(),
            include_overlays=include_overlays,
        )

    if metadata.analysis_mode in (
        AnalysisMode.EXPERIMENTAL_AI,
        AnalysisMode.EXPERIMENTAL_HYBRID,
    ):
        return _analyze_ring_extraction_image(
            loaded,
            metadata,
            calibration,
            device_hash,
            software_version=software_version,
            configuration=experimental_configuration or ExperimentalConfiguration(),
            ring_configuration=(
                ring_extraction_configuration or RingExtractionConfiguration()
            ),
            include_overlays=include_overlays,
            hybrid=metadata.analysis_mode is AnalysisMode.EXPERIMENTAL_HYBRID,
        )

    decision = decide_mock_outcome(calibration)
    stages = [
        _stage(
            StageName.INPUT_VALIDATION,
            StageState.PASSED,
            "Metadata validated before analysis.",
        ),
        _stage(
            StageName.DEVICE_CONFIGURATION_VALIDATION,
            StageState.PASSED,
            "Device configuration matches the request.",
        ),
        _stage(
            StageName.IMAGE_LOADING,
            StageState.PASSED,
            "Original image bytes decoded successfully and were not modified.",
        ),
        _calibration_stage(calibration),
        *_unimplemented_stages(),
        _stage(
            StageName.OUTCOME_POLICY,
            StageState.PASSED,
            "Week 1 policy selected manual review for mock mode.",
            list(decision.reason_codes),
        ),
    ]
    return AnalysisResult(
        **_base_result_kwargs(
            metadata,
            software_version=software_version,
            device_configuration_hash=device_hash,
            calibration_status=calibration.status,
            calibration_identifier=calibration.calibration_identifier,
            original_image_sha256=loaded.original_sha256,
            quality_measurements=_quality_from_image(loaded),
            status=decision.status,
            reason_codes=list(decision.reason_codes),
            message=decision.message,
            stages=stages,
        )
    )


def _artifact_reference(artifact_type: str, content: bytes) -> ArtifactReference:
    return ArtifactReference(
        artifact_type=artifact_type,
        media_type="image/png",
        data_base64=base64.b64encode(content).decode("ascii"),
        sha256=hashlib.sha256(content).hexdigest(),
        retained=False,
    )


def _experimental_stages(
    *,
    quality_state: StageState,
    quality_message: str,
    centre: CentreInformation,
    polar_state: StageState,
    polar_message: str,
    tracking: RingTrackingInformation,
    calibration: CalibrationValidation,
    feature_state: StageState,
    feature_message: str,
) -> list[StageExecution]:
    if centre.status is CentreStatus.DETECTED:
        centre_stage = _stage(
            StageName.CENTRE_DETECTION,
            StageState.PASSED,
            "A candidate centre is supported by multiple circular edge bands; "
            "diagnostics are experimental.",
        )
    else:
        centre_stage = _stage(
            StageName.CENTRE_DETECTION,
            StageState.FAILED,
            "No reliable Placido-ring centre was found.",
            [centre.failure_reason or ReasonCode.CENTRE_NOT_FOUND],
        )
    tracking_state = (
        StageState.PASSED
        if tracking.status is RingTrackingStatus.TRACKED
        else (
            StageState.FAILED
            if tracking.status is RingTrackingStatus.FAILED
            else StageState.BLOCKED
        )
    )
    if tracking_state is StageState.PASSED:
        tracking_message = (
            "Ordered radial candidates were tracked with missing angles "
            "preserved as null."
        )
    elif tracking_state is StageState.FAILED:
        tracking_message = (
            "Ring tracking did not meet the configured experimental "
            "progression criteria."
        )
    else:
        tracking_message = (
            "Blocked because a reliable centre or polar sample was unavailable."
        )
    return [
        _stage(StageName.INPUT_VALIDATION, StageState.PASSED, "Metadata validated."),
        _stage(
            StageName.DEVICE_CONFIGURATION_VALIDATION,
            StageState.PASSED,
            "Device configuration matches the request.",
        ),
        _stage(
            StageName.IMAGE_LOADING,
            StageState.PASSED,
            "Original image bytes were hashed and decoded without modification.",
        ),
        _calibration_stage(calibration),
        _stage(
            StageName.QUALITY_ASSESSMENT,
            quality_state,
            quality_message,
        ),
        centre_stage,
        _stage(
            StageName.SEGMENTATION,
            StageState.NOT_RUN,
            "The experimental path samples radial intensity profiles directly; "
            "a separate segmentation stage was not run.",
            [ReasonCode.STAGE_NOT_IMPLEMENTED],
        ),
        _stage(StageName.POLAR_SAMPLING, polar_state, polar_message),
        _stage(
            StageName.RING_TRACKING,
            tracking_state,
            tracking_message,
            tracking.failure_reasons,
        ),
        _stage(StageName.FEATURE_EXTRACTION, feature_state, feature_message),
        _stage(
            StageName.OUTCOME_POLICY,
            StageState.PASSED,
            "Automatic screening and referral recommendations are disabled; "
            "manual review is required.",
            [ReasonCode.CLINICAL_OUTPUT_BLOCKED],
        ),
    ]


def _analyze_experimental_image(
    loaded: LoadedImage,
    metadata: AnalysisRequest,
    calibration: CalibrationValidation,
    device_hash: str,
    *,
    software_version: str,
    configuration: ExperimentalConfiguration,
    include_overlays: bool,
) -> AnalysisResult:
    image = loaded.working_array
    quality = assess_quality(image, configuration).model_copy(
        update={
            "source_format": loaded.image_format,
            "orientation_transformation": loaded.orientation_transformation,
        }
    )
    centre = estimate_centre(image, configuration)
    polar = None
    candidates = None
    tracking = RingTrackingInformation()
    features = FeatureMeasurements()
    artifacts = ExperimentalArtifacts(b"", b"", b"")
    outcome_reasons = list(calibration.reason_codes)

    if centre.status is not CentreStatus.DETECTED:
        quality_stage_state = StageState.PASSED
        quality_message = (
            "Experimental blur, exposure and saturation statistics were "
            "calculated; they have no validated pass/fail thresholds."
        )
        polar_state = StageState.BLOCKED
        polar_message = "Blocked because reliable centre detection failed."
        feature_state = StageState.BLOCKED
        feature_message = (
            "Blocked because ring tracking depends on centre and polar sampling."
        )
        outcome_reasons.append(centre.failure_reason or ReasonCode.CENTRE_NOT_FOUND)
        message = (
            "Experimental analysis stopped because no reliable Placido-ring centre "
            "was found. Manual review is required."
        )
    else:
        quality_stage_state = StageState.PASSED
        quality_message = (
            "Experimental blur, exposure and saturation statistics were "
            "calculated; they have no validated pass/fail thresholds."
        )
        try:
            polar = sample_polar(image, centre, configuration)
            polar_state = StageState.PASSED
        except (ValueError, cv2.error) as exc:
            polar_state = StageState.FAILED
            polar_message = f"Polar sampling failed in a controlled way: {exc}"
            tracking = RingTrackingInformation(
                experimental=True,
                failure_reasons=[ReasonCode.POLAR_SAMPLING_FAILED],
            )
            feature_state = StageState.BLOCKED
            feature_message = "Blocked because polar sampling failed."
            outcome_reasons.append(ReasonCode.POLAR_SAMPLING_FAILED)
            message = (
                "Experimental image analysis failed at polar sampling. "
                "Manual review is required."
            )
        else:
            polar_message = (
                "Image intensities were sampled around the estimated centre."
            )
            try:
                candidates = detect_ring_candidates(polar, configuration)
                tracking = track_ring_candidates(candidates, configuration)
            except (ValueError, cv2.error):
                tracking = RingTrackingInformation(
                    status=RingTrackingStatus.FAILED,
                    experimental=True,
                    failure_reasons=[ReasonCode.RING_CANDIDATES_NOT_FOUND],
                )
                feature_state = StageState.BLOCKED
                feature_message = "Blocked because ring candidate processing failed."
                outcome_reasons.append(ReasonCode.RING_CANDIDATES_NOT_FOUND)
                message = (
                    "Experimental ring candidate processing failed. "
                    "Manual review is required."
                )
            else:
                quality = quality.model_copy(
                    update={
                        "visible_ring_coverage_fraction": (
                            tracking.angular_coverage_fraction
                        ),
                        "missing_sector_count": tracking.missing_sector_count,
                        "sector_count": tracking.sector_count,
                    }
                )
                if tracking.status is RingTrackingStatus.TRACKED:
                    features = extract_geometric_features(tracking)
                    feature_state = StageState.PASSED
                    feature_message = (
                        "Descriptive image-space geometry was calculated in pixels; "
                        "no physical calibration or disease score was applied."
                    )
                    message = (
                        "Experimental image-space analysis completed. Results require "
                        "manual review and are not calibrated or diagnostic."
                    )
                else:
                    feature_state = StageState.BLOCKED
                    feature_message = (
                        "Blocked because ordered ring tracking did not meet the "
                        "configured experimental progression criteria."
                    )
                    outcome_reasons.extend(tracking.failure_reasons)
                    message = (
                        "Centre and ring candidates were measured, but ordered "
                        "tracking did not meet configured experimental progression "
                        "criteria. "
                        "Manual review is required."
                    )

    if include_overlays and centre.status is CentreStatus.DETECTED:
        artifacts = render_experimental_artifacts(
            image, centre, polar, candidates, tracking
        )
    stages = _experimental_stages(
        quality_state=quality_stage_state,
        quality_message=quality_message,
        centre=centre,
        polar_state=polar_state,
        polar_message=polar_message,
        tracking=tracking,
        calibration=calibration,
        feature_state=feature_state,
        feature_message=feature_message,
    )
    artifact_references: list[ArtifactReference] = []
    if include_overlays and centre.status is CentreStatus.DETECTED:
        artifact_references.append(
            _artifact_reference("centre_overlay", artifacts.centre_overlay_png)
        )
        if candidates is not None:
            artifact_references.append(
                _artifact_reference(
                    "ring_candidate_overlay", artifacts.ring_candidate_overlay_png
                )
            )
        if polar is not None:
            artifact_references.append(
                _artifact_reference("polar_view", artifacts.polar_view_png)
            )
    unique_reasons = list(
        dict.fromkeys([*outcome_reasons, ReasonCode.CLINICAL_OUTPUT_BLOCKED])
    )
    result_kwargs = _base_result_kwargs(
        metadata,
        software_version=software_version,
        device_configuration_hash=device_hash,
        calibration_status=calibration.status,
        calibration_identifier=calibration.calibration_identifier,
        original_image_sha256=loaded.original_sha256,
        quality_measurements=quality,
        status=ResultStatus.MANUAL_REVIEW,
        reason_codes=unique_reasons,
        message=message,
        stages=stages,
        processing_configuration_version=configuration.configuration_version,
    )
    result_kwargs.update(
        centre_information=centre,
        ring_tracking=tracking,
        features=features,
        artifact_references=artifact_references,
    )
    return AnalysisResult(**result_kwargs)


def _png(image) -> bytes:
    ok, encoded = cv2.imencode(".png", image)
    if not ok:  # pragma: no cover - encoding a valid uint8 array cannot fail
        raise ValueError("overlay encoding failed")
    return encoded.tobytes()


_SOURCE_NAMES = ("network", "intensity")


def _ring_contract(output, algorithm_version: str) -> ImageSpaceRingExtraction:
    """Contract view of a v2.0 ``ExtractionOutput`` or a v2.1 ``HybridOutput``."""

    extraction = output.extraction
    rings = []
    for ring in extraction.rings:
        spacing = [v for v in ring.local_spacing_px if v == v]  # drop NaN
        sources = None
        if any(np.any(s != 0) for s in ring.segment_sources):
            sources = [[_SOURCE_NAMES[int(v)] for v in s] for s in ring.segment_sources]
        rings.append(
            ExtractedRing(
                ordered_index=ring.ordered_index,
                observed_segments=[
                    [(round(float(x), 3), round(float(y), 3)) for x, y in segment]
                    for segment in ring.segments
                ],
                inferred_links=[
                    InferredRingLink(
                        start=Point2D(x_px=link.start_xy[0], y_px=link.start_xy[1]),
                        end=Point2D(x_px=link.end_xy[0], y_px=link.end_xy[1]),
                        gap_px=link.gap_px,
                        display_path=None
                        if link.path_xy is None
                        else [
                            (round(float(x), 2), round(float(y), 2))
                            for x, y in link.path_xy
                        ],
                    )
                    for link in ring.links
                ],
                closed=ring.closed,
                visible_length_px=ring.visible_length_px,
                inferred_length_px=ring.inferred_length_px,
                angular_coverage_fraction=min(
                    1.0, max(0.0, ring.angular_coverage_fraction)
                ),
                mean_distance_from_core_px=ring.mean_distance_from_core_px,
                median_local_spacing_px=(
                    float(sorted(spacing)[len(spacing) // 2]) if spacing else None
                ),
                mean_ridge_probability=min(1.0, max(0.0, ring.mean_probability)),
                mean_uncertainty=min(1.0, max(0.0, ring.mean_uncertainty)),
                association=ring.association,
                observed_segment_sources=sources,
            )
        )
    # Arcs without enough rings among them (v2.1) are returned for review but
    # are not a tracked ring pattern.
    tracked = bool(rings) and extraction.pattern_found
    if tracked:
        failure_reasons = []
    elif rings:
        failure_reasons = [ReasonCode.RING_TRACKING_INSUFFICIENT]
    else:
        failure_reasons = [ReasonCode.RING_PATTERN_NOT_FOUND]
    core = extraction.core_xy
    region = getattr(output, "roi_xyxy", None)
    return ImageSpaceRingExtraction(
        status=RingTrackingStatus.TRACKED if tracked else RingTrackingStatus.FAILED,
        algorithm_version=algorithm_version,
        detector=output.detector,
        model_sha256=output.model_sha256,
        pattern_core=Point2D(x_px=core[0], y_px=core[1]) if core else None,
        ring_period_px=extraction.period_px,
        rings=rings,
        ambiguous_end_count=len(extraction.ambiguous_ends_xy),
        rejected_link_count=len(extraction.rejected_links),
        rejected_fragment_count=len(extraction.rejected_chains),
        association_strategy=getattr(output, "strategy", None),
        analysed_region_xyxy=tuple(int(v) for v in region) if region else None,
        failure_reasons=failure_reasons,
        validity=(
            MeasurementValidity.MEASURED if tracked else MeasurementValidity.UNAVAILABLE
        ),
    )


def _analyze_ring_extraction_image(
    loaded: LoadedImage,
    metadata: AnalysisRequest,
    calibration: CalibrationValidation,
    device_hash: str,
    *,
    software_version: str,
    configuration: ExperimentalConfiguration,
    ring_configuration: RingExtractionConfiguration,
    include_overlays: bool,
    hybrid: bool = False,
) -> AnalysisResult:
    """Ring extraction in image pixels (explicit EXPERIMENTAL_AI or _HYBRID).

    EXPERIMENTAL_AI (v2.0) links ridge segments without a centre. The v2.1
    hybrid (EXPERIMENTAL_HYBRID) orders the same network evidence, plus
    intensity ridges the network confirms, along rays about the detected
    pattern core. Neither imposes a circle, ellipse or ring count. Output is
    uncalibrated image geometry for manual review only.
    """

    image = loaded.working_array
    quality = assess_quality(image, configuration).model_copy(
        update={
            "source_format": loaded.image_format,
            "orientation_transformation": loaded.orientation_transformation,
        }
    )
    outcome_reasons = list(calibration.reason_codes)
    hybrid_configuration = ring_configuration.hybrid
    detector = "ai" if hybrid else ring_configuration.detector
    model_path, model_sha256 = (
        ring_configuration.model_path,
        (ring_configuration.model_sha256),
    )
    if hybrid and hybrid_configuration.model_path is not None:
        model_path = hybrid_configuration.model_path
        model_sha256 = hybrid_configuration.model_sha256
    model = None
    rings: ImageSpaceRingExtraction | None = None
    artifact_references: list[ArtifactReference] = []
    segmentation_error: str | None = None
    if detector == "ai":
        try:
            if model_path is None:
                message = (
                    "No ring segmentation model is configured "
                    "(ring_extraction.model_path). Train and export one with "
                    "scripts/train_ring_segmentation.py, or set "
                    "ring_extraction.detector to 'classical'."
                )
                raise ModelUnavailableError(message, message)
            model = load_cached_model(model_path, model_sha256)
        except ModelUnavailableError as exc:
            # The public message names the cause but not server paths.
            segmentation_error = exc.public_message

    if segmentation_error is not None:
        segmentation_stage = _stage(
            StageName.SEGMENTATION,
            StageState.FAILED,
            segmentation_error,
            [ReasonCode.SEGMENTATION_MODEL_UNAVAILABLE],
        )
        tracking_stage = _stage(
            StageName.RING_TRACKING,
            StageState.BLOCKED,
            "Blocked because ring segmentation could not run.",
        )
        outcome_reasons.append(ReasonCode.SEGMENTATION_MODEL_UNAVAILABLE)
        message = (
            "AI-assisted ring extraction could not run because the segmentation "
            "model is unavailable. Manual review is required."
        )
    else:
        settings = ExtractionSettings(
            low_threshold=ring_configuration.ridge_low_threshold,
            high_threshold=ring_configuration.ridge_high_threshold,
            min_chain_pattern_probability=(
                ring_configuration.min_chain_pattern_probability
            ),
            flip_tta=ring_configuration.flip_test_time_augmentation,
        )
        if hybrid:
            output = ring_hybrid.extract_rings_hybrid(
                image,
                model,
                ring_hybrid.HybridSettings(
                    extraction=settings,
                    classical_evidence=hybrid_configuration.classical_evidence,
                    roi_search_side_px=hybrid_configuration.roi_search_side_px,
                ),
            )
            rings = _ring_contract(output, ring_hybrid.ALGORITHM_VERSION)
        else:
            output = extract_rings(image, detector, model, settings)
            rings = _ring_contract(output, ALGORITHM_VERSION)
        described = (
            f"the neural ring segmenter (model sha256 {output.model_sha256})"
            if detector == "ai"
            else "the classical multiscale ridge detector"
        )
        segmentation_stage = _stage(
            StageName.SEGMENTATION,
            StageState.PASSED,
            f"Ridge probability was computed at native resolution by {described}.",
        )
        if rings.status is RingTrackingStatus.TRACKED:
            tracking_stage = _stage(
                StageName.RING_TRACKING,
                StageState.PASSED,
                (
                    "Ridge observations were associated ray by ray in radial "
                    "order about the pattern core, with neighbouring-ring "
                    "consistency checks; intensity-only observations are "
                    "labelled, and gaps stay open or are listed as inferred."
                )
                if hybrid and rings.association_strategy == "polar_association"
                else "Subpixel ridge segments were linked into ring tracks without "
                "a centre or shape model; gaps stay open or are listed as inferred.",
            )
            message = (
                "Experimental "
                + ("hybrid" if hybrid else "centre-independent")
                + " ring extraction completed. Ring identity is not established; "
                "results are uncalibrated, not diagnostic, and require manual "
                "review."
            )
        elif rings.rings:
            tracking_stage = _stage(
                StageName.RING_TRACKING,
                StageState.FAILED,
                "Arcs were traced, but too few of them run far enough round "
                "to confirm a ring pattern; they are returned for review only.",
                [ReasonCode.RING_TRACKING_INSUFFICIENT],
            )
            outcome_reasons.append(ReasonCode.RING_TRACKING_INSUFFICIENT)
            message = (
                "A Placido ring pattern could not be confirmed: only short arcs "
                "were traced. Manual review is required."
            )
        else:
            tracking_stage = _stage(
                StageName.RING_TRACKING,
                StageState.FAILED,
                "No set of parallel ring-like ridges was found.",
                [ReasonCode.RING_PATTERN_NOT_FOUND],
            )
            outcome_reasons.append(ReasonCode.RING_PATTERN_NOT_FOUND)
            message = (
                "No Placido ring pattern was extracted. Manual review is required."
            )
        if include_overlays and rings.rings:
            views = review_overlays(image, output)
            for name in ("ring_tracks_overlay", "ring_probability_map"):
                artifact_references.append(_artifact_reference(name, _png(views[name])))

    polar_used = rings is not None and rings.association_strategy == "polar_association"
    stages = [
        _stage(StageName.INPUT_VALIDATION, StageState.PASSED, "Metadata validated."),
        _stage(
            StageName.DEVICE_CONFIGURATION_VALIDATION,
            StageState.PASSED,
            "Device configuration matches the request.",
        ),
        _stage(
            StageName.IMAGE_LOADING,
            StageState.PASSED,
            "Original image bytes were hashed and decoded without modification.",
        ),
        _calibration_stage(calibration),
        _stage(
            StageName.QUALITY_ASSESSMENT,
            StageState.PASSED,
            "Experimental blur, exposure and saturation statistics were "
            "calculated; they have no validated pass/fail thresholds.",
        ),
        _stage(
            StageName.CENTRE_DETECTION,
            StageState.NOT_RUN,
            "No corneal or Placido centre is estimated; the hybrid orders "
            "observations about the detected pattern core, which is not a "
            "validated centre."
            if hybrid
            else "Not required: rings are extracted without a single centre estimate.",
        ),
        segmentation_stage,
        _stage(
            StageName.POLAR_SAMPLING,
            StageState.PASSED if polar_used else StageState.NOT_RUN,
            "Ridge evidence was sampled on rays about the pattern core; reported "
            "points are image coordinates."
            if polar_used
            else "Not used: rings are traced in image coordinates.",
        ),
        tracking_stage,
        _stage(
            StageName.FEATURE_EXTRACTION,
            StageState.NOT_RUN,
            "No keratometric or calibrated features are computed in this mode; "
            "per-ring image-space spacing is reported for review only.",
        ),
        _stage(
            StageName.OUTCOME_POLICY,
            StageState.PASSED,
            "Automatic screening and referral recommendations are disabled; "
            "manual review is required.",
            [ReasonCode.CLINICAL_OUTPUT_BLOCKED],
        ),
    ]
    result_kwargs = _base_result_kwargs(
        metadata,
        software_version=software_version,
        device_configuration_hash=device_hash,
        calibration_status=calibration.status,
        calibration_identifier=calibration.calibration_identifier,
        original_image_sha256=loaded.original_sha256,
        quality_measurements=quality,
        status=ResultStatus.MANUAL_REVIEW,
        reason_codes=list(
            dict.fromkeys([*outcome_reasons, ReasonCode.CLINICAL_OUTPUT_BLOCKED])
        ),
        message=message,
        stages=stages,
        processing_configuration_version=(
            hybrid_configuration.configuration_version
            if hybrid
            else ring_configuration.configuration_version
        ),
    )
    result_kwargs.update(
        image_space_rings=rings, artifact_references=artifact_references
    )
    return AnalysisResult(**result_kwargs)
