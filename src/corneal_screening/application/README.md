# Local review interfaces

## Ring review page

The API serves a review page from its own origin, so one process is enough
and nothing is loaded from the internet:

```bash
uvicorn corneal_screening.application.api:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000/>. Choose or drop a JPEG/PNG photograph, fill in
the capture details and pick a method. The page draws the returned ring
coordinates over the photograph as vectors (zoom with the wheel or `+`/`-`,
drag to pan, `0` for the whole frame, `T` to hide the traces) and lists every
track with how much of its circle was observed. Colour groups tracks by that
coverage for display only (80% and 45%); these are not validated thresholds.
When the hybrid method traces arcs but fewer than three of them run round at
least 45% of the circle, the result carries `RING_TRACKING_INSUFFICIENT` and
the page shows "Ring pattern not confirmed": the arcs are drawn for review
only.
Hovering or selecting a track links the photograph and the table. The result
panel also shows the status and reason codes, image statistics, every pipeline
stage, the record needed to reproduce the analysis and a JSON download.

The page preselects `EXPERIMENTAL_HYBRID`; the API default remains `MOCK`. It
sends the photograph as `capture.<extension>`, so the original file name never
leaves the browser, and it shows the stored pixels without applying a camera
rotation tag, matching the service. Files are in `web/` (plain HTML, CSS and
one JavaScript module; no build step).

## Streamlit interface

This optional UI uploads original JPEG/PNG bytes and metadata to the local
FastAPI service. It defaults to `MOCK`; `EXPERIMENTAL` is an explicit choice
and returns pixel-space measurements for manual review. It does not diagnose,
classify a normal screen or make referral recommendations.

Install the optional UI dependencies after the core, without suppressing the
UI dependency installation:

```bash
python -m pip install -e ".[ui]"
```

Run the API and UI in separate terminals:

```bash
uvicorn corneal_screening.application.api:app --host 127.0.0.1 --port 8000
streamlit run src/corneal_screening/application/app.py
```

Review overlays are optional. When requested, the API includes their PNG bytes
inline in `artifact_references` with `retained: false`; otherwise the list is
empty. See [member3_handoff.md](../../../docs/member3_handoff.md) and
[experimental_pipeline.md](../../../docs/experimental_pipeline.md) for the
shared contract and examples.

## Week 2–3 synthetic review

Select **EXPERIMENTAL**, choose a configured device, and upload the PNG from
`tests/fixtures/images/acceptable/`. Use the matching JSON sidecar for the
capture fields. Enable overlays and run the pipeline to inspect the centre,
tracked rings, mean spacing, per-ring angular coverage and individual angle
observations. Failed stages include their pipeline messages.

From the repository root with the package installed, run the same processing
service across all nine synthetic examples:

```bash
python scripts/review_synthetic_fixtures.py
pytest tests/integration/test_synthetic_review.py tests/integration/test_streamlit_ui.py -v
```

The CSV prints one row per inventory entry. Empty measurements mean unavailable.
The category describes the fabricated input condition. It is supplied by the
fixture inventory and does not represent a classification by the pipeline.
