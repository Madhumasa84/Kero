import re
from pathlib import Path
from typing import Any

ALLOWED_EYES = {"OD", "OS"}
ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def patient_code_error(value: object) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return "Please enter an anonymous patient ID."
    if not re.fullmatch(r"(?:P|SYNTHETIC|synthetic-subject-|demo-)[0-9]+", value):
        return "Use a project-issued patient code such as P001."
    return None


def validate_form(
    metadata: dict[str, Any],
    image_filename: str | None,
    image_bytes: bytes | None,
) -> list[str]:
    """Validate UI input without making any clinical decision."""
    errors: list[str] = []

    if error := patient_code_error(metadata.get("anonymous_patient_id")):
        errors.append(error)

    required_text = (
        ("capture_session_id", "Please enter a capture session ID."),
        ("device_version", "Please select a device version."),
        ("operator_id", "Please enter an operator ID."),
        ("capture_timestamp", "Please enter a capture timestamp."),
    )
    for field, message in required_text:
        value = metadata.get(field)
        if not isinstance(value, str) or not value.strip():
            errors.append(message)

    eye = str(metadata.get("eye") or "").strip()
    if not eye:
        errors.append("Please select the captured eye.")
    elif eye not in ALLOWED_EYES:
        errors.append("Eye must be OD or OS.")

    if not image_filename or image_bytes is None:
        errors.append("Please upload a JPG or PNG image.")
        return errors

    extension = Path(image_filename).suffix.lower()
    if extension not in ALLOWED_IMAGE_EXTENSIONS:
        errors.append("Please upload a JPG or PNG image.")

    if not image_bytes:
        errors.append("The uploaded file is empty or unreadable.")

    return errors
