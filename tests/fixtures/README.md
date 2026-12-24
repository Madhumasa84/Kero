# Image input fixtures

The fixtures cover all eight requested categories. The images are geometric
software examples with invented IDs and timestamps. The ring patterns illustrate
the category names for testing and operator discussion. Week 1 checks file
loading and metadata, so a decodable blurred, off-centre or non-eye image can
still return a mock result.

Each image has the same stem as its JSON metadata file. The
[inventory](test_image_inventory.csv) records both paths relative to the
repository root. Every synthetic file uses `_synthetic_test` in its name and
sets `synthetic_test_image` to `true`.

Use approved local storage for any project-approved de-identified clinical
captures. Keep those captures outside Git, preserve the original bytes and use
the [metadata template](capture_metadata_template.json) with matching anonymous
identifiers and capture details. Never use real patient names or contact details.

From the repository root, with the Python 3.11 dependencies installed, run:

```bash
pytest tests/unit/test_image_io.py -v
```
