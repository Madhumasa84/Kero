from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import pytest
import yaml

from corneal_screening.application.service import AnalysisService
from corneal_screening.audit.hashing import hash_device_configuration
from corneal_screening.calibration.validation import validate_calibration_package
from corneal_screening.config import (
    ConfigurationError,
    load_default_runtime,
    load_device_configuration,
)
from corneal_screening.contracts import (
    CalibrationStatus,
    GeometrySpecification,
    ReasonCode,
)


def test_device_configuration_hash_is_stable(device_config):
    assert hash_device_configuration(device_config) == hash_device_configuration(
        device_config
    )
    assert (
        hash_device_configuration(device_config)
        == "3c3a05da3516075e902ad60e0798a0c40e6ce211b696d7580f6b5c052157ac4e"
    )


def test_application_ui_change_does_not_change_device_hash(
    device_config, application_config
):
    changed_application = application_config.model_copy(
        update={
            "ui_preferences": application_config.ui_preferences.model_copy(
                update={"theme": "high-contrast"}
            )
        }
    )

    assert changed_application.ui_preferences.theme == "high-contrast"
    assert hash_device_configuration(device_config) == hash_device_configuration(
        device_config
    )


def test_calibration_package_is_unvalidated(device_config):
    summary = validate_calibration_package(device_config)

    assert summary.status is CalibrationStatus.UNVALIDATED
    assert summary.compatible is False
    assert ReasonCode.CALIBRATION_UNVALIDATED in summary.reason_codes


def test_calibration_relevant_device_change_invalidates_old_package(device_config):
    changed_physical = device_config.physical.model_copy(
        update={
            "geometry": GeometrySpecification(
                phone_to_device_geometry=device_config.physical.geometry.phone_to_device_geometry,
                camera_to_attachment_offset_mm=1.0,
                working_distance_mm=device_config.physical.geometry.working_distance_mm,
                orientation_convention=device_config.physical.geometry.orientation_convention,
            )
        }
    )
    changed_config = device_config.model_copy(update={"physical": changed_physical})
    summary = validate_calibration_package(changed_config)

    assert hash_device_configuration(changed_config) != hash_device_configuration(
        device_config
    )
    assert summary.status is CalibrationStatus.INVALID
    assert summary.compatible is False
    assert ReasonCode.DEVICE_CONFIGURATION_MISMATCH in summary.reason_codes


def test_missing_calibration_is_reported(device_config, tmp_path):
    missing = device_config.model_copy(
        update={"calibration_package_path": str(tmp_path / "missing")}
    )

    summary = validate_calibration_package(missing)

    assert summary.status is CalibrationStatus.MISSING
    assert ReasonCode.CALIBRATION_MISSING in summary.reason_codes


@pytest.mark.parametrize(
    "filename",
    [
        "device_manifest.json",
        "camera_intrinsics.json",
        "placido_geometry.json",
        "calibration_results.json",
    ],
)
@pytest.mark.parametrize(
    "payload",
    [
        b"\xffinvalid JSON",
        ("[" * 2000 + "0" + "]" * 2000).encode(),
        ('{"eye":' + "1" * 5000 + "}").encode(),
    ],
    ids=["invalid_utf8", "deep_nesting", "oversized_integer"],
)
def test_invalid_calibration_json_is_reported(
    device_config, tmp_path, filename, payload
):
    package = tmp_path / "calibration"
    shutil.copytree(device_config.calibration_package_path, package)
    (package / filename).write_bytes(payload)

    summary = validate_calibration_package(device_config, package)

    assert summary.status is CalibrationStatus.INVALID
    assert summary.compatible is False
    assert ReasonCode.CALIBRATION_INVALID in summary.reason_codes


def test_absolute_calibration_package_does_not_require_an_inferred_project_root(
    device_config,
):
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", dir="/tmp") as config:
        yaml.safe_dump(device_config.model_dump(mode="json"), config)
        config.flush()

        loaded = load_device_configuration(config.name)

    assert loaded.calibration_package_path == device_config.calibration_package_path


def test_shallow_relative_calibration_package_requests_an_explicit_project_root(
    device_config,
):
    payload = device_config.model_dump(mode="json")
    payload["calibration_package_path"] = "calibration/device_v1"
    with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", dir="/tmp") as config:
        yaml.safe_dump(payload, config)
        config.flush()

        with pytest.raises(ConfigurationError, match="project_root"):
            load_device_configuration(config.name)


def test_conventional_relative_calibration_package_infers_the_project_root(
    project_root,
):
    loaded = load_device_configuration(
        project_root / "configs" / "devices" / "device_v1.yaml"
    )

    assert (
        Path(loaded.calibration_package_path)
        == (project_root / "calibration" / "device_v1").resolve()
    )


def test_load_runtime_from_deployment_root(project_root, tmp_path, monkeypatch):
    deployed = tmp_path / "deployed"
    shutil.copytree(project_root / "configs", deployed / "configs")
    shutil.copytree(project_root / "calibration", deployed / "calibration")
    monkeypatch.setenv("KERASCAN_PROJECT_ROOT", str(deployed))
    monkeypatch.chdir(tmp_path)

    _, registry = load_default_runtime()
    assert registry.get("device_v1").calibration.status is CalibrationStatus.UNVALIDATED
    assert Path(registry.get("device_v1").configuration.calibration_package_path) == (
        deployed / "calibration" / "device_v1"
    )

    monkeypatch.setenv("KERASCAN_PROJECT_ROOT", str(tmp_path / "missing"))
    with pytest.raises(ConfigurationError, match="KERASCAN_PROJECT_ROOT"):
        load_default_runtime()
    assert load_default_runtime(deployed)[1].get("device_v1") is not None


def test_analysis_uses_the_registry_calibration_snapshot(
    project_root, tmp_path, valid_png_path, metadata
):
    shutil.copytree(project_root / "configs", tmp_path / "configs")
    shutil.copytree(project_root / "calibration", tmp_path / "calibration")
    _, registry = load_default_runtime(tmp_path)
    (tmp_path / "calibration").rename(tmp_path / "calibration-backup")

    before_restart = AnalysisService(registry).analyze(valid_png_path, metadata)
    assert before_restart.calibration_status is CalibrationStatus.UNVALIDATED
    assert (
        before_restart.calibration_identifier
        == registry.get(metadata.device_version).calibration.calibration_identifier
    )

    _, reloaded = load_default_runtime(tmp_path)
    after_restart = AnalysisService(reloaded).analyze(valid_png_path, metadata)
    assert after_restart.calibration_status is CalibrationStatus.MISSING
