import base64
import json
from datetime import datetime

import httpx
import streamlit as st
from PIL import Image

from corneal_screening.application.form_validation import validate_form

API_BASE_URL = "http://127.0.0.1:8000"
DISCLAIMER = (
    "Screening/referral support only; not a diagnosis. "
    "Pentacam and clinician review are required for confirmation."
)


@st.cache_data(ttl=30)
def get_devices() -> list[dict]:
    response = httpx.get(f"{API_BASE_URL}/devices", timeout=5.0)
    response.raise_for_status()
    return response.json().get("devices", [])


def submit_analysis(
    metadata: dict,
    filename: str,
    image_bytes: bytes,
    content_type: str,
    include_overlays: bool = False,
) -> dict:
    response = httpx.post(
        f"{API_BASE_URL}/analyze",
        params={"include_overlays": "true"} if include_overlays else None,
        data={"metadata": json.dumps(metadata)},
        files={"image": (filename, image_bytes, content_type)},
        timeout=30.0,
    )

    if response.status_code in {413, 422, 503}:
        detail = response.json()
        message = detail.get("message", "The API rejected the analysis request.")
        errors = detail.get("errors", [])
        raise ValueError(f"{message}: {errors}" if errors else message)

    response.raise_for_status()
    return response.json()


def display_status(status: str) -> None:
    if status == "RECAPTURE_REQUIRED":
        st.warning(f"Status: {status}", icon="🟠")
    elif status == "MANUAL_REVIEW":
        st.warning(f"Status: {status}", icon="🟡")
    elif status == "BLOCKED":
        st.error(f"Status: {status}")
    else:
        st.info(f"Status: {status or 'Unavailable'}")


def display_result(result: dict) -> None:
    st.subheader(f"{result.get('analysis_mode', 'Analysis')} result")

    display_status(result.get("status", "Unavailable"))

    st.write("**Analysis mode:**", result.get("analysis_mode", "Unavailable"))
    st.write("**Message:**", result.get("message", "Unavailable"))
    st.write("**Device version:**", result.get("device_version", "Unavailable"))
    st.write(
        "**Calibration status:**",
        result.get("calibration_status", "Unavailable"),
    )
    st.write(
        "**Original-image SHA-256:**",
        result.get("original_image_sha256") or "Unavailable",
    )

    reason_codes = result.get("reason_codes") or []
    st.write("**Reason codes:**")
    if reason_codes:
        for code in reason_codes:
            st.write(f"- {code}")
    else:
        st.write("Unavailable")

    quality = result.get("quality_measurements") or {}
    st.write(
        "**Quality status:**",
        quality.get("status") or "Unavailable",
    )

    centre = result.get("centre_information") or {}
    st.write(
        "**Centre information:**",
        centre.get("status") or "Unavailable",
    )

    ring_tracking = result.get("ring_tracking") or {}
    st.write(
        "**Ring tracking:**",
        ring_tracking.get("status") or "Unavailable",
    )

    features = result.get("features") or {}
    st.write(
        "**Feature extraction:**",
        features.get("status") or "Unavailable",
    )
    if result.get("analysis_mode") == "EXPERIMENTAL":
        st.subheader("Pixel measurements")
        x, y = centre.get("x_px"), centre.get("y_px")
        columns = st.columns(3)
        columns[0].metric(
            "Centre (x, y) in px",
            f"({x:.1f}, {y:.1f})" if x is not None and y is not None else "Unavailable",
        )
        tracked = ring_tracking.get("tracked_ring_count")
        columns[1].metric(
            "Tracked rings", tracked if tracked is not None else "Unavailable"
        )
        spacing = features.get("mean_ring_spacing_px")
        columns[2].metric(
            "Mean spacing",
            f"{spacing:.2f} px" if spacing is not None else "Unavailable",
        )
        for stage in result["stage_execution"]:
            if stage["state"] == "FAILED":
                st.write(f"**{stage['stage_name']}**", stage["message"])

    if quality.get("experimental"):
        st.caption(
            "Quality values are experimental image statistics. They have no "
            "validated capture-quality thresholds."
        )
        st.json(
            {
                key: quality.get(key)
                for key in (
                    "blur_laplacian_variance",
                    "brightness_mean",
                    "contrast_stddev",
                    "underexposed_pixel_fraction",
                    "saturated_pixel_fraction",
                    "visible_ring_coverage_fraction",
                    "missing_sector_count",
                    "sector_count",
                )
            }
        )
    if centre.get("diagnostics"):
        st.write("**Centre diagnostics:**")
        st.json(centre["diagnostics"])
    if ring_tracking.get("rings"):
        st.table(
            [
                {
                    "Ring": ring["ordered_index"],
                    "Mean radius (px)": ring["mean_radius_px"],
                    "Observed angles (%)": round(100 * ring["coverage_fraction"], 1),
                }
                for ring in ring_tracking["rings"]
            ]
        )
        with st.expander("Per-angle observations"):
            st.json(ring_tracking["rings"])
    rings_v2 = result.get("image_space_rings") or {}
    if rings_v2:
        hybrid = rings_v2.get("detector") == "hybrid"
        st.subheader(
            "Hybrid ring extraction (experimental v2.1)"
            if hybrid
            else "Centre-independent ring extraction (experimental v2)"
        )
        st.caption(
            "Image-pixel ridge tracks only. Ring identity is not established, "
            "dashed links in the overlay are inferred bridges, not observations, "
            "and nothing here is calibrated or diagnostic."
            + (
                " Points marked 'intensity' were located on the photograph's "
                "intensity ridge and confirmed by the network."
                if hybrid
                else ""
            )
        )
        columns = st.columns(3)
        columns[0].metric("Status", rings_v2.get("status") or "Unavailable")
        columns[1].metric("Ring tracks", len(rings_v2.get("rings") or []))
        period = rings_v2.get("ring_period_px")
        columns[2].metric(
            "Typical period", f"{period:.1f} px" if period else "Unavailable"
        )
        if rings_v2.get("rings"):
            st.table(
                [
                    {
                        "Track": ring["ordered_index"],
                        "Visible length (px)": round(ring["visible_length_px"], 1),
                        "Inferred length (px)": round(ring["inferred_length_px"], 1),
                        "Angular coverage (%)": round(
                            100 * ring["angular_coverage_fraction"], 1
                        ),
                        "Median spacing (px)": ring["median_local_spacing_px"],
                        "Mean uncertainty": round(ring["mean_uncertainty"], 3),
                    }
                    for ring in rings_v2["rings"]
                ]
            )
        st.caption(
            f"Detector: {rings_v2.get('detector')}; model sha256: "
            f"{rings_v2.get('model_sha256') or 'none'}; ambiguous ends: "
            f"{rings_v2.get('ambiguous_end_count')}; rejected links: "
            f"{rings_v2.get('rejected_link_count')}."
        )
    if features.get("experimental"):
        st.caption("Geometric features are experimental and measured in image pixels.")
        st.json(features)
    for artifact in result.get("artifact_references") or []:
        encoded = artifact.get("data_base64")
        if not encoded:
            continue
        st.image(
            base64.b64decode(encoded),
            caption=artifact.get("artifact_type", "Review overlay"),
            width="stretch",
        )


st.set_page_config(
    page_title="KERASCAN Experimental Image Review",
    page_icon="👁️",
    layout="centered",
)

st.title("KERASCAN Placido Image Review")
st.caption(DISCLAIMER)
st.info(
    "Prototype only. Every result requires manual review. Experimental outputs "
    "are uncalibrated image-space measurements and are not diagnostic."
)
try:
    devices = get_devices()
except (httpx.HTTPError, ValueError):
    devices = []
    st.error(
        "The local analysis API is unavailable. Start the API on "
        "http://127.0.0.1:8000 and refresh this page."
    )

device_names = {
    device["device_version"]: device.get(
        "display_name",
        device["device_version"],
    )
    for device in devices
}

with st.form("screening_form"):
    analysis_mode = st.radio(
        "Processing mode",
        options=["MOCK", "EXPERIMENTAL", "EXPERIMENTAL_AI", "EXPERIMENTAL_HYBRID"],
        horizontal=True,
        help=(
            "MOCK preserves the Week 1 behavior. EXPERIMENTAL computes uncalibrated "
            "image-space measurements. EXPERIMENTAL_AI traces rings without a "
            "single centre using the optional v2 extractor. EXPERIMENTAL_HYBRID "
            "adds network-confirmed intensity ridges and ordered association "
            "(v2.1). All require manual review."
        ),
    )
    include_overlays = st.checkbox(
        "Return review overlays with this response",
        value=False,
        help=(
            "Overlays are returned inline for this request and are not "
            "retained by the service."
        ),
    )
    anonymous_patient_id = st.text_input(
        "Anonymous patient ID",
        placeholder="P001",
        help="Use an anonymous identifier only. Never enter a real patient name.",
    )

    eye = st.selectbox(
        "Eye captured",
        options=[None, "OD", "OS"],
        format_func=lambda value: {
            None: "Select eye",
            "OD": "OD – Right eye",
            "OS": "OS – Left eye",
        }[value],
    )

    capture_session_id = st.text_input(
        "Capture session ID",
        placeholder="S01",
    )

    device_version = st.selectbox(
        "Device version",
        options=[None, *device_names.keys()],
        format_func=lambda value: (
            "Select device" if value is None else f"{value} – {device_names[value]}"
        ),
    )

    operator_id = st.text_input(
        "Operator ID",
        placeholder="OP001",
    )

    current_local = datetime.now().astimezone()
    capture_date = st.date_input(
        "Capture date",
        value=current_local.date(),
    )
    capture_time = st.time_input(
        "Capture time",
        value=current_local.time().replace(microsecond=0),
    )

    uploaded_image = st.file_uploader(
        "Upload Placido image",
        type=["jpg", "jpeg", "png"],
        help="The original image will be sent without modification.",
    )

    if uploaded_image is not None:
        try:
            st.image(
                uploaded_image,
                caption="Preview only — original upload is not modified",
                width="stretch",
            )
        except (OSError, Image.DecompressionBombError):
            st.warning(
                "The image preview could not be displayed. Choose another JPG or "
                "PNG, or run the pipeline to check this upload."
            )

    analyze_clicked = st.form_submit_button(
        "Run pipeline",
        disabled=not devices,
    )

if analyze_clicked:
    image_bytes = uploaded_image.getvalue() if uploaded_image is not None else None

    capture_timestamp = (
        datetime.combine(capture_date, capture_time).astimezone().isoformat()
    )

    metadata = {
        "schema_version": "1.1.0",
        "anonymous_patient_id": anonymous_patient_id,
        "eye": eye,
        "capture_session_id": capture_session_id,
        "device_version": device_version,
        "operator_id": operator_id,
        "capture_timestamp": capture_timestamp,
        "analysis_mode": analysis_mode,
    }

    errors = validate_form(
        metadata=metadata,
        image_filename=(uploaded_image.name if uploaded_image is not None else None),
        image_bytes=image_bytes,
    )

    if errors:
        for error in errors:
            st.error(error)
    else:
        try:
            result = submit_analysis(
                metadata=metadata,
                filename=uploaded_image.name,
                image_bytes=image_bytes,
                content_type=uploaded_image.type or "application/octet-stream",
                include_overlays=include_overlays,
            )
            display_result(result)
        except ValueError as exc:
            st.error(str(exc))
        except httpx.HTTPError:
            st.error(
                "The local analysis request failed. Confirm that the API "
                "is running and try again."
            )
