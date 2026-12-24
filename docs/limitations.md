# Experimental pipeline limitations

The current centre detector, polar sampler, candidate detector, tracker and
geometric features are exploratory image-processing methods. Their parameters
are versioned under `experimental-v1.5.0` and have not been calibrated or
validated as capture-quality rules.

The checked-in evidence is limited to synthetic circles with known centres,
synthetic obstruction sectors, a uniform no-ring image, serialization checks
and local API integration tests. These inputs establish implementation
behavior and synthetic centre error only. They do not establish accuracy,
repeatability or safety on real device captures.

At integration time, no approved real-device images, confirmed camera/lens
identity, capture settings, physical Placido dimensions, working distance,
device orientation convention or reviewed calibration/repeatability results
were available in the repository. The `device_v1` physical fields remain
`null`, and calibration remains `UNVALIDATED`.

On the clean synthetic fixture with six circles at known centre `(173, 204)` in
a 384×384 image, the current detector returned `(173.0, 204.0)`, for a measured
centre error of `0.00 px` (the test acceptance tolerance is 2 px). This single
idealized result does not estimate error on real captures.

All centre, quality, tracking and geometric outputs require human review.
Pixel measurements must not be interpreted as corneal dimensions, power,
diagnostic evidence or screening outcomes. Automatic negative screening and
referral recommendations remain disabled.

Full-frame regression testing additionally covers 12 deterministic square
images with textured synthetic skin-coloured surroundings, four eye scales,
off-centre placement and a bright rectangular distractor. All five synthetic
rings were recovered in each case. Maximum centre error was 0.5351 px;
maximum error in a track's mean radius was 0.6454 px. Three corresponding
no-ring cases rejected centre estimation. Before these corrections, small
ring regions could be missed or assigned an incorrect centre, and short
boundary fragments could become tracks.

The full suite passed 82 tests after these changes. Local synthetic review
images and detailed measurements are in `artifacts/full-frame-review/`
(ignored by Git). This deliberately saved synthetic demonstration does not
change the API's default no-retention behaviour. The fixtures are simplified
renderings, not representative clinical photographs. Reflections, eyelashes,
colour casts, severe obstruction, thick/blurred rings and very small ring
regions still require testing on approved real captures.

## Real-capture evaluation (v1.4.0)

A local, unannotated set of 169 real webcam photographs (1920×1080 JPEG, one
device, heavy compression artefacts) was used to diagnose and improve ring
extraction. The images, results and the pseudonym map are kept under the
Git-ignored `artifacts/` directory; none are in the repository. Limitations
of that evaluation:

- No ground truth: there are no annotated centres or ring positions and no
  reference topography, so all reported figures are proxy metrics (coverage,
  continuity, closure, roughness) plus visual review. None of them measures
  accuracy.
- Small and correlated: 13 timed capture sessions on 11 dates plus 2 undated
  images. Subject and eye are unknown. The development/held-out split is by
  capture date, but the same person may appear on several dates, and every
  image was viewed during the audit, so the held-out set is not fully
  independent. Thresholds (for example `centre_min_ring_coherence` 0.18) were
  chosen on development images only.
- Strongly distorted or broken patterns (likely irregular corneal surfaces,
  which matter most for screening) are rejected rather than tracked: the
  inner-ring refinement looks for concentric rings. v1.3.0 accepted an
  approximate centre on six of the seven such images but tracked no ring over
  80% of angles; v1.4.0 rejects all seven, so it no longer shows the partial
  fragments. Neither version extracts these patterns usefully; they remain
  manual-review cases.
- Defocused frames and lash-occluded upper sectors still give few or
  fragmented rings. Missing observations are left missing.
- Compression artefacts (16×16 blocks) displace ring segments by about 1–3 px.
  Subpixel peak positions reduce track roughness but cannot recover detail
  lost to compression.
- Ring identity (which physical Placido ring a track is) is not established.
  Tracks are ordered by radius only, and a missing innermost ring shifts the
  numbering.
- The pipeline is about 1.6× slower than v1.3.0 (median ~2 s per frame on a
  loaded workstation).

## Centre-independent ring extraction (experimental-v2.0.0)

- The segmentation model was trained on procedural synthetic scenes only.
  Real-photograph accuracy is unmeasured: no verified ring annotation exists
  yet. The annotation tool and a 40-image development subset are prepared,
  and suggestions in it stay unverified until a person reviews them.
- Ring tracks are image-space arcs. Physical Placido ring identity (which
  mire a track is) is not established, tracks are often fragments of a ring,
  and the ordering core is a display aid, not a corneal apex or vertex.
- Gaps are left open. Inferred bridges are short straight joins reported
  separately and never treated as measurements.
- The pattern selector still accepts eyebrow or eyelash hair in some frames
  (seen in 2 of 169 real photographs) and finds tracks in 2 of 36 synthetic
  negatives. The model's pattern-region output also responds to eyebrows.
- Synthetic scenes do not reproduce every real effect: JPEG blocking with
  merged neighbouring ridges, and ring spacing that changes strongly across
  a pattern, were found only on real photographs.
- On sharp, regular, centred patterns v1.5.0 often recovers more complete,
  closed rings than v2.0.
- Runtime is about 2–4 s per 1920×1080 frame on a 12-thread CPU and peak
  memory about 0.55 GB (tiled inference). Both scale with frame area.
- The 51 historical holdout photographs were inspected while v2 was
  developed, and two selection fixes were diagnosed on some of them. They
  are not an independent test set; new captures are needed for that.
