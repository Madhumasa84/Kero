"""Explicit EXPERIMENTAL_AI mode: safety, compatibility and model handling."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from corneal_screening.contracts import (
    AnalysisMode,
    AnalysisResult,
    ReasonCode,
    ResultStatus,
    RingExtractionConfiguration,
    RingTrackingStatus,
    StageName,
    StageState,
)
from corneal_screening.pipeline import analyze_capture
from corneal_screening.ring_extraction.segmentation import (
    ModelUnavailableError,
    RingSegmentationModel,
    load_cached_model,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SHIPPED_MODEL = PROJECT_ROOT / "models" / "ring_segmentation" / "ring_unet_v2.onnx"
CLASSICAL = RingExtractionConfiguration(detector="classical")


def _rings(path: Path, offset=(0, 0), size=(360, 420)) -> bytes:
    image = np.full((*size, 3), 35, np.uint8)
    centre = (200 + offset[0], 170 + offset[1])
    for radius in range(28, 140, 13):
        cv2.ellipse(
            image,
            centre,
            (radius, int(radius * 0.86)),
            15,
            0,
            360,
            (225, 225, 225),
            3,
            cv2.LINE_AA,
        )
    cv2.imwrite(str(path), image)
    return path.read_bytes()


def _ai(metadata):
    return metadata.model_copy(update={"analysis_mode": AnalysisMode.EXPERIMENTAL_AI})


def _stages(result):
    return {stage.stage_name: stage for stage in result.stage_execution}


def test_classical_detector_extracts_rings_and_never_gives_clinical_output(
    tmp_path, metadata, device_config
):
    path = tmp_path / "capture.png"
    original = _rings(path)
    result = analyze_capture(
        path,
        _ai(metadata),
        device_config,
        ring_extraction_configuration=CLASSICAL,
        include_overlays=True,
    )
    assert result.status is ResultStatus.MANUAL_REVIEW
    assert ReasonCode.CLINICAL_OUTPUT_BLOCKED in result.reason_codes
    assert result.processing_configuration_version == "experimental-v2.0.0"
    assert result.original_image_sha256 == hashlib.sha256(original).hexdigest()
    assert path.read_bytes() == original
    rings = result.image_space_rings
    assert rings is not None and rings.status is RingTrackingStatus.TRACKED
    assert rings.ring_identity_established is False
    assert len(rings.rings) >= 7
    assert result.features.sim_k1_diopters is None
    stages = _stages(result)
    assert stages[StageName.SEGMENTATION].state is StageState.PASSED
    assert stages[StageName.CENTRE_DETECTION].state is StageState.NOT_RUN
    assert stages[StageName.FEATURE_EXTRACTION].state is StageState.NOT_RUN
    assert {a.artifact_type for a in result.artifact_references} == {
        "ring_tracks_overlay",
        "ring_probability_map",
    }
    # The result round-trips through strict JSON and the contract.
    AnalysisResult.model_validate(json.loads(result.to_json()))


def test_outputs_are_in_original_image_coordinates(tmp_path, metadata, device_config):
    first = analyze_capture(
        _write(tmp_path / "a.png", (0, 0)),
        _ai(metadata),
        device_config,
        ring_extraction_configuration=CLASSICAL,
    ).image_space_rings
    second = analyze_capture(
        _write(tmp_path / "b.png", (17, -9)),
        _ai(metadata),
        device_config,
        ring_extraction_configuration=CLASSICAL,
    ).image_space_rings
    shift = (
        second.pattern_core.x_px - first.pattern_core.x_px,
        second.pattern_core.y_px - first.pattern_core.y_px,
    )
    assert shift == pytest.approx((17, -9), abs=0.1)


def _write(path: Path, offset) -> Path:
    _rings(path, offset)
    return path


def test_blank_image_reports_pattern_not_found(tmp_path, metadata, device_config):
    path = tmp_path / "blank.png"
    cv2.imwrite(str(path), np.full((300, 300, 3), 80, np.uint8))
    result = analyze_capture(
        path, _ai(metadata), device_config, ring_extraction_configuration=CLASSICAL
    )
    assert result.image_space_rings.status is RingTrackingStatus.FAILED
    assert ReasonCode.RING_PATTERN_NOT_FOUND in result.reason_codes
    assert _stages(result)[StageName.RING_TRACKING].state is StageState.FAILED


def test_missing_model_is_a_clear_controlled_failure(tmp_path, metadata, device_config):
    path = tmp_path / "capture.png"
    _rings(path)
    for configuration in (
        RingExtractionConfiguration(),  # no model configured
        RingExtractionConfiguration(model_path=str(tmp_path / "absent.onnx")),
    ):
        result = analyze_capture(
            path,
            _ai(metadata),
            device_config,
            ring_extraction_configuration=configuration,
        )
        stage = _stages(result)[StageName.SEGMENTATION]
        assert stage.state is StageState.FAILED
        assert ReasonCode.SEGMENTATION_MODEL_UNAVAILABLE in result.reason_codes
        assert "scripts/train_ring_segmentation.py" in stage.message
        assert result.image_space_rings is None
        assert result.status is ResultStatus.MANUAL_REVIEW
        # Results go to API clients: server paths must not appear in them.
        assert str(tmp_path) not in result.model_dump_json()


def test_mock_and_classical_v15_results_are_unchanged(
    tmp_path, metadata, device_config
):
    path = tmp_path / "capture.png"
    _rings(path)
    mock = analyze_capture(path, metadata, device_config)
    assert mock.analysis_mode is AnalysisMode.MOCK
    assert mock.image_space_rings is None
    experimental = analyze_capture(
        path,
        metadata.model_copy(update={"analysis_mode": AnalysisMode.EXPERIMENTAL}),
        device_config,
    )
    assert experimental.processing_configuration_version == "experimental-v1.5.0"
    assert experimental.image_space_rings is None


def test_invalid_threshold_configuration_is_rejected():
    with pytest.raises(ValueError):
        RingExtractionConfiguration(ridge_low_threshold=0.6, ridge_high_threshold=0.5)


@pytest.mark.skipif(not SHIPPED_MODEL.is_file(), reason="no exported model shipped")
def test_shipped_model_runs_on_cpu_and_is_checksum_pinned(
    tmp_path, metadata, device_config
):
    model = RingSegmentationModel.load(SHIPPED_MODEL)
    image = np.full((77, 131, 3), 60, np.uint8)  # not a multiple of the stride
    maps = model.predict(image)
    assert maps.centreline_probability.shape == (77, 131)
    assert np.all((maps.uncertainty >= 0) & (maps.uncertainty <= 1))
    with pytest.raises(ModelUnavailableError, match="sha256"):
        load_cached_model(SHIPPED_MODEL, "0" * 64)
    path = tmp_path / "capture.png"
    _rings(path)
    result = analyze_capture(
        path,
        _ai(metadata),
        device_config,
        ring_extraction_configuration=RingExtractionConfiguration(
            model_path=str(SHIPPED_MODEL), model_sha256=model.sha256
        ),
    )
    assert result.image_space_rings.model_sha256 == model.sha256
    assert result.image_space_rings.detector == "ai"


@pytest.mark.skipif(not SHIPPED_MODEL.is_file(), reason="no exported model shipped")
def test_checksum_mismatch_blocks_inference_without_exposing_paths(
    tmp_path, metadata, device_config
):
    path = tmp_path / "capture.png"
    _rings(path)
    result = analyze_capture(
        path,
        _ai(metadata),
        device_config,
        ring_extraction_configuration=RingExtractionConfiguration(
            model_path=str(SHIPPED_MODEL), model_sha256="0" * 64
        ),
    )
    stage = _stages(result)[StageName.SEGMENTATION]
    assert stage.state is StageState.FAILED
    assert "sha256" in stage.message
    assert str(SHIPPED_MODEL.parent) not in result.model_dump_json()
    assert result.image_space_rings is None


def test_model_checksum_must_be_a_sha256_hex_digest():
    with pytest.raises(ValueError):
        RingExtractionConfiguration(model_sha256="not-a-digest")
    RingExtractionConfiguration(model_sha256="a" * 64)


def test_relative_model_path_is_resolved_against_the_project_root(tmp_path):
    import shutil

    from corneal_screening.config import load_default_runtime

    root = Path(__file__).resolve().parents[2]
    shutil.copytree(root / "configs", tmp_path / "configs")
    config = tmp_path / "configs" / "application.yaml"
    text = config.read_text(encoding="utf-8")
    text = text.replace(
        "model_path: models/ring_segmentation/ring_unet_v2.onnx",
        "model_path: weights/ring.onnx",
    )
    config.write_text(text, encoding="utf-8")
    application, _ = load_default_runtime(tmp_path)
    expected = tmp_path.resolve() / "weights" / "ring.onnx"
    assert Path(application.ring_extraction.model_path) == expected


def test_cli_runs_the_optional_mode_and_blocks_clinical_output(tmp_path, capsys):
    from corneal_screening.cli import main

    path = tmp_path / "capture.png"
    _rings(path)
    code = main(
        [
            str(path),
            "--anonymous-patient-id",
            "demo-001",
            "--eye",
            "OD",
            "--capture-session-id",
            "s1",
            "--device-version",
            "device_v1",
            "--operator-id",
            "op1",
            "--capture-timestamp",
            "2026-09-08T12:00:00+05:30",
            "--analysis-mode",
            "EXPERIMENTAL_AI",
        ]
    )
    assert code == 0
    body = json.loads(capsys.readouterr().out)
    assert body["analysis_mode"] == "EXPERIMENTAL_AI"
    assert body["status"] == "MANUAL_REVIEW"
    assert "CLINICAL_OUTPUT_BLOCKED" in body["reason_codes"]
    assert body["processing_configuration_version"] == "experimental-v2.0.0"
