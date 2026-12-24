# Centre-independent ring extraction (experimental-v2.0.0)

`EXPERIMENTAL_AI` is an explicit, optional analysis mode. `MOCK` stays the
default and `EXPERIMENTAL` still runs the unchanged experimental-v1.5.0
pipeline. Every result is `MANUAL_REVIEW` with `CLINICAL_OUTPUT_BLOCKED`;
the mode produces uncalibrated image-space ring geometry only — no
keratometry, corneal power, topography, screening result or diagnosis.

## Why a new extraction path

A visual review of all 169 real photographs (see the evaluation report)
found that most v1.x failures came from the *single-centre polar model*, not
from invisible rings: eccentric and off-axis reflections, irregular or
distorted patterns, partial eyelid occlusion and centres placed on lashes all
break a method that samples rays from one centre. v2 therefore extracts ridge
segments directly in image coordinates and links them without a centre,
circle or ellipse.

## Pipeline

```mermaid
flowchart LR
    A[Original image, native resolution] --> B{Ridge evidence}
    B -->|ai| C[Compact U-Net: centreline + pattern-region probability, flip TTA uncertainty]
    B -->|classical| D[Multiscale Hessian ridge measure on local-contrast-normalised grey]
    C --> E[Non-maximum suppression across the ridge normal + parabolic subpixel offset + hysteresis]
    D --> E
    E --> F[Zhang-Suen thinning, junction split by crossing number, kink split]
    F --> G[Chain filters: two-sided contrast; AI pattern-region membership]
    G --> H[Neighbour graph by normal-direction ray probing -> local ring period]
    H --> I[Pattern selection: parallel group scored by bending length, nesting, spacing regularity]
    I --> J[Curvature-aware mutual-best endpoint linking; ambiguity and crossing rejection]
    J --> K[Ordering about a post-hoc pattern core; local spacing per ring]
```

* **Ridge evidence.** The AI detector is `CompactRingUNet`
  (`ring_extraction/network.py`): depthwise-separable convolutions, channels
  16/32/48/64, three poolings and a dilated bottleneck, 29,042 parameters,
  ~126 KB as ONNX. Inference uses OpenCV's DNN module, so the runtime needs no
  PyTorch; PyTorch is only in the optional `train` extra. The input is the
  full image at native resolution (padded to a multiple of 8, then cropped
  back), so thin rings are never downsampled away. The network runs in
  512 px tiles with a 64 px overlap, which bounds memory and gives output
  identical to whole-frame inference. A horizontally flipped
  pass is averaged in; `uncertainty = max(2·|p − p_flip|, binary entropy)`.
  The classical detector has no learned parameters.
* **Subpixel centrelines.** Non-maximum suppression along the ridge normal,
  a parabolic offset (clipped to ±0.5 px) and hysteresis thresholds give
  subpixel points; thinning and junction splitting give ordered chains.
* **Chain filters.** A Placido reflection is a bright line darker on *both*
  sides; chains where fewer than half of the points satisfy this
  (iris border, eyelid margin, sclera edges) are rejected. In AI mode, chains
  outside the predicted pattern region are rejected too. Rejected chains are
  kept and drawn as rejected, not silently dropped.
* **Pattern selection.** Chains that are mutually parallel at a ring-like
  distance form groups. A group's score is its *bending length* (each chain's
  length weighted by its net tangent turn, saturating at 60°: hairs and lashes
  are short and nearly straight or wiggly), times mean probability, times the
  fraction of length whose arcs bend around a shared region relative to their
  own radii (nesting), times the squared regularity of neighbour spacing. No
  ring count, radius, circularity or position is assumed.
* **Linking.** End points are joined only when a curvature-aware arc
  extrapolation predicts the other end within 3.5 local periods, with lateral
  error below 35% of the period and turn below 50°, and when the pairing is
  mutually best by a margin of 25%. Links that would cross another ridge or
  another link are rejected, and ambiguous ends are reported.
* **What is reported.** Each ring track keeps its *observed segments* (the
  measured subpixel points) separately from *inferred links* (straight gap
  bridges, never treated as measurements). Missing parts stay missing.
  Ambiguous ends, rejected links and rejected fragments are counted.
  Tracks are ordered by mean distance from a post-hoc pattern core (weighted
  median of circle-fit centres), which is used for ordering and display only:
  **physical Placido ring identity is not established**
  (`ring_identity_established: false`).

## Result contract

`AnalysisResult.image_space_rings` (null in other modes) contains the status,
algorithm version, detector, model SHA-256, the pattern core, the typical
ring period, and per ring: `observed_segments` (image-pixel `[x, y]` lists),
`inferred_links`, visible and inferred length, angular coverage about the
core, median local spacing to the next outer ring, mean ridge probability and
mean uncertainty. Stages: `CENTRE_DETECTION`, `POLAR_SAMPLING` and
`FEATURE_EXTRACTION` are `NOT_RUN`; `SEGMENTATION` and `RING_TRACKING` report
`PASSED` or `FAILED`. With `include_overlays`, display-only PNGs
`ring_tracks_overlay` and `ring_probability_map` are returned inline and not
retained.

A missing or mismatched model is a controlled failure: `SEGMENTATION`
`FAILED` with `SEGMENTATION_MODEL_UNAVAILABLE` and a message naming the
training script or the classical detector. Set `ring_extraction.model_sha256`
to refuse any other weights.

## Configuration

```yaml
ring_extraction:
  configuration_version: "experimental-v2.0.0"
  detector: ai            # or classical
  model_path: models/ring_segmentation/ring_unet_v2.onnx   # relative to project root
  model_sha256: null      # optional pin
  ridge_low_threshold: 0.35
  ridge_high_threshold: 0.55
  min_chain_pattern_probability: 0.5
  flip_test_time_augmentation: true
```

None of these values is a validated capture or clinical threshold.

## Synthetic data generator

`ring_extraction/synthetic.py` renders procedural scenes at 4× supersampling
with exact ground truth: visible centreline points per ring, ring instance
ids, centreline heatmap and mask, instance map, pattern mask, occlusion mask,
all parameters and the seed. Ring geometry is defined in a canonical polar
frame with strictly positive spacing (rings never cross), then warped by
orientation-preserving maps: elliptical, decentred, perspective, local bumps,
sector-irregular spacing and a *swirl* family that appears only in the test
split. Scenes vary ring count, period, width, brightness, eye size and
position, and add iris and pupil texture, eyelids, lashes, glare, background
lights, circular distractors, illumination gradients, defocus and motion blur,
noise, gamma and JPEG compression. About 15% of scenes have no ring pattern.
Seeds are disjoint by split (train from 0, validation from 10,000,000, test
from 20,000,000). These distortions are engineering simulations; they are not
models of any disease.

## Annotation tool

`python -m corneal_screening.annotation --images DIR --manifest CSV
--annotations OUT [--suggestions DIR] [--subset CSV]` starts a loopback-only
editor (zoom and pan, display-only brightness and contrast, centre marking,
ring centrelines and boundaries as editable polylines, occluded and uncertain
regions, undo/redo, save and resume, review status, revision history and mask
export at original resolution). Images are addressed by pseudonymous id;
file names never reach the browser. Model suggestions are drawn dashed and
must be accepted, edited or deleted individually; the server refuses to mark
a record `verified` while any unreviewed suggestion remains or without a
named annotator. `scripts/select_annotation_subset.py` picks a diverse
development-only subset (near-duplicate groups and a per-session cap, with
blurred, low-contrast, unlocalised, fragmented, easy and intermediate
categories) and can write unverified suggestions from a v2 run.

## Reproducing the experiments

All private outputs go to the Git-ignored `artifacts/v2-ai-evaluation/`.
Training uses a separate environment (`pip install -e '.[train]'`).

```bash
V=artifacts/v2-ai-evaluation
R=artifacts/real-eye-evaluation
# synthetic training data (2,400 train / 300 validation scenes)
python scripts/train_ring_segmentation.py generate $V/datasets/synthetic_v1 --train 2400 --validation 300
# training (CPU) and ONNX export with model card
python scripts/train_ring_segmentation.py train $V/datasets/synthetic_v1 $V/training/run_v1 --epochs 12 --workers 3 --threads 7
python scripts/train_ring_segmentation.py export $V/training/run_v1/best.pt models/ring_segmentation/ring_unet_v2.onnx
# synthetic test-split comparison of v1.3/v1.4/v1.5 and v2
python scripts/evaluate_v2.py synthetic $V/synthetic_eval --count 300 \
  --model models/ring_segmentation/ring_unet_v2.onnx \
  --frozen v1.3.0=$R/frozen_baseline/experimental_v1_3_0.py:$R/frozen_baseline/application_v1_3_0.yaml \
  --frozen v1.4.0=$R/frozen_improved/experimental_v1_4_0.py:$R/frozen_improved/application_v1_4_0.yaml \
  --frozen v1.5.0=$V/baseline_v1_5_0/frozen/experimental_v1_5_0.py:$V/baseline_v1_5_0/frozen/application_v1_5_0.yaml
# real photographs (proxy metrics, review images, track JSON)
python scripts/evaluate_v2.py real $R/originals $V/real_v2_ai --manifest $R/audit/pseudonym_map.csv --model models/ring_segmentation/ring_unet_v2.onnx --shuffle-seed 7
python scripts/evaluate_v2.py real $R/originals $V/real_v2_classical --manifest $R/audit/pseudonym_map.csv --shuffle-seed 7
python scripts/evaluate_v2.py v1-extras $V/baseline_v1_5_0/reproduced $R/originals --manifest $R/audit/pseudonym_map.csv --output $V/v1_image_space/v1.5.0.csv
# gallery
python scripts/build_v2_gallery.py $V/gallery --v2 $V/real_v2_ai --v2-alt $V/real_v2_classical \
  --v15 $V/baseline_v1_5_0/reproduced --v15-extras $V/v1_image_space/v1.5.0.csv --audit $R/audit \
  --visual-review $V/investigation/visual_review_v1_5.csv
# runtime on a seeded sample of 30 photographs, one process at a time
python scripts/evaluate_v2.py benchmark $R/originals $V/runtime_benchmark.json --count 30 \
  --model models/ring_segmentation/ring_unet_v2.onnx \
  --frozen v1.5.0=$V/baseline_v1_5_0/frozen/experimental_v1_5_0.py:$V/baseline_v1_5_0/frozen/application_v1_5_0.yaml
# proxy table by split
python scripts/evaluate_v2.py compare $V/real_comparison.json --split $R/audit/split.csv \
  --run v1.5.0=$V/baseline_v1_5_0/reproduced/metrics.csv:$V/v1_image_space/v1.5.0.csv \
  --run v2-ai=$V/real_v2_ai/metrics.csv --run v2-classical=$V/real_v2_classical/metrics.csv
```

## Measured results (December 2026)

Hardware: 12 CPU threads, no GPU, 5.8 GB RAM. Every number below was
measured; none is a clinical accuracy figure.

### Training

12 epochs on 2,400 synthetic training scenes (about 5–7 minutes per epoch on
CPU). Best validation epoch 9: centreline F1 0.920 at 2 px tolerance
(precision 0.976, recall 0.870) on 300 synthetic validation scenes. The
exported ONNX model matches the PyTorch checkpoint to 7.6e-6 in logits.

### Synthetic test split (ground truth)

300 scenes from seeds never used in training or validation (264 with a ring
pattern, 36 negatives; 142 contain the *swirl* deformation, which never
appears in training). Centreline matching tolerance 1.5 px. v1.x tracks are
converted from polar samples to image coordinates.

| Extractor | F1 | Precision | Recall | Dice | Mean / P95 error px | Ring recovery | ID switches / scene | False-positive tracks / scene | Negatives with tracks |
|---|---|---|---|---|---|---|---|---|---|
| v1.3.0 | 0.559 | 0.961 | 0.468 | 0.504 | 0.341 / 0.744 | 0.387 | 5.15 | 0.00 | 3 / 36 |
| v1.4.0 | 0.541 | 0.977 | 0.474 | 0.494 | 0.260 / 0.583 | 0.532 | 0.26 | 0.00 | 0 / 36 |
| v1.5.0 | 0.542 | 0.978 | 0.475 | 0.496 | 0.253 / 0.569 | 0.536 | 0.20 | 0.00 | 0 / 36 |
| v2.0 classical | 0.837 | 0.932 | 0.784 | 0.756 | 0.318 / 0.729 | 0.776 | 0.51 | 0.68 | 20 / 36 |
| **v2.0 AI** | **0.888** | 0.975 | **0.837** | **0.814** | **0.246** / 0.575 | **0.820** | 0.41 | 0.33 | 2 / 36 |

On the held-out swirl family v2.0 AI scores F1 0.880 (v1.5.0: 0.515); on
off-axis scenes 0.876 (0.460). The gain is mostly recall: v1.x loses rings
it cannot follow from one centre. v2 makes about twice as many identity
switches and produces some false-positive tracks that v1.x does not. The
synthetic generator shares its rendering model with the training data, so
these numbers show the method works on the simulation, not on real eyes.

### Real photographs (169, no ground truth: proxies only)

| Proxy | v1.5.0 | v2.0 classical | v2.0 AI |
|---|---|---|---|
| Photographs with ring tracks | 104 | 161 | 159 |
| Ring tracks | 910 | 2,677 | 2,384 |
| Visible traced length (px) | 301,008 | 459,661 | 420,552 |
| Median per-track angular coverage | 0.85 | 0.35 | 0.36 |
| Tracks ≥ 80% coverage | 592 | 357 | 338 |
| Median on-ridge fraction | 0.994 | 0.957 | 0.969 |
| Median track roughness (px) | 0.129 | 0.108 | 0.133 |
| Image-space crossings | 0 | 0 | 0 |
| Median runtime, sequential (s) | 0.65 | 1.88 | 2.42 |
| Peak resident memory (MiB) | 96 | 299 | 547 |

The polar switch and order proxies are designed for single-centre tracks and
are not comparable for v2's partial arcs; they are in the private report.
The 51 historical holdout photographs behave like the 118 development
photographs (v2.0 AI finds tracks on all 51; v1.5.0 on 39).

A visual review of the 55 photographs where v1.5.0 returns no track but v2.0
AI does found ring arcs on 50, clear false positives on 2 (eyebrow and lash
hair) and 3 uncertain, defocused cases. On the 104 photographs both versions
track, v2.0 AI traces a median 1.08× the length of v1.5.0; on 23 it traces
less than 0.9×, mostly sharp regular patterns where v1.5.0 recovers more
complete closed rings.

### Verdict

v2.0 is not a replacement for v1.5.0. It extracts real ring evidence from
off-axis, decentred, distorted and partly occluded captures where v1.5.0
returns nothing, and on synthetic ground truth it recovers far more of the
visible rings at the same localisation error. But its tracks are fragmented
arcs without established ring identity, it is 3–4 times slower and heavier,
it still selects hair in some frames, and no real-image accuracy can be
claimed until verified annotations exist. Both remain experimental; v1.5.0
stays the `EXPERIMENTAL` mode and v2.0 is the optional `EXPERIMENTAL_AI` mode.

## v2.1 hybrid extraction (experimental-v2.1.0, superseded by v2.1.1 below)

`EXPERIMENTAL_HYBRID` is a third optional mode with the same output contract
and the same clinical blocks as `EXPERIMENTAL_AI`. It keeps the v2.0 network
and pattern selection and replaces the centre-free end linking, which leaves
most rings as short arcs on photographs:

1. **Region search.** Frames larger than 1024 px are searched at reduced
   size; full-resolution inference runs on the region bounding every
   pattern-like component with at least 2% of the strongest component's ridge
   mass. Which component is the ring pattern is decided at full resolution.
2. **v2.0 base** on that region: ridge probability, pattern channel, chains,
   pattern core and ring period.
3. **Evidence.** Ridge probability on the selected pattern's chains and on
   every thin ridge inside the pattern-channel region connected to them, plus
   (optional) intensity maxima of the photograph that the network confirms.
4. **Ordered association** on 360 rays about the pattern core: order-preserving
   matching ray to ray, fragment merging checked against neighbouring rings,
   cuts at radial steps and at drift relative to both neighbours.
5. **Reporting.** Tracks with at least 20 observed rays and a mean ridge
   probability of at least 0.75; weaker tracks are returned as rejected chains.
   Unobserved arcs stay missing; bridged gaps are marked inferred.

Implementation: `ring_extraction/hybrid.py`, `ring_extraction/polar_association.py`;
evaluation: `scripts/evaluate_v2_1.py`; tests: `tests/unit/test_v2_1_hybrid.py`.

### Reproducing

```bash
V=artifacts/v2-ai-evaluation
R=artifacts/real-eye-evaluation
O=artifacts/v2.1-hybrid-evaluation
M=models/ring_segmentation/ring_unet_v2.onnx
F=v1.5.0=$V/baseline_v1_5_0/frozen/experimental_v1_5_0.py:$V/baseline_v1_5_0/frozen/application_v1_5_0.yaml
# development: validation seeds only
python scripts/evaluate_v2_1.py synthetic $O/synthetic_validation --split validation --start 2000 --count 150 --model $M
# final synthetic benchmark (test seeds), simple and harder rendering
python scripts/evaluate_v2_1.py synthetic $O/synthetic_test_r1 --split test --count 300 --realism 1 --model $M --frozen $F
python scripts/evaluate_v2_1.py synthetic $O/synthetic_test_r2 --split test --count 300 --realism 2 --model $M --frozen $F
# real photographs and proxy comparison
python scripts/evaluate_v2_1.py real $R/originals $O/real_v2_1_run2 --manifest $R/audit/pseudonym_map.csv --model $M --shuffle-seed 7
python scripts/evaluate_v2_1.py compare $O/real_comparison_run2.json --split $R/audit/split.csv \
  --review $V/investigation/visual_review_v1_5.csv \
  --run v1.5.0=$V/baseline_v1_5_0/reproduced/metrics.csv:$V/v1_image_space/v1.5.0.csv \
  --run v2.0=$V/real_v2_ai/metrics.csv --run v2.1=$O/real_v2_1_run2/v2.1/metrics.csv \
  --per-image $O/real_per_image_run2.csv
```

### Measured results (23 December 2026)

**Synthetic test split, ground truth** (300 scenes, 264 with a pattern, 36
without; tolerance 1.5 px). *Ring recovery* is the share of visible rings
matched by a track; *completeness* is the share of each visible ring's length
that its track covers. Realism 2 adds blur, glare, lashes and distractors
that the shipped model was not trained on.

| Rendering | Extractor | F1 | Precision | Recall | Ring recovery | Completeness | ID switches / scene | False tracks / scene | Negatives with tracks |
|---|---|---|---|---|---|---|---|---|---|
| 1 | v1.5.0 | 0.542 | 0.978 | 0.475 | 0.536 | 0.497 | 0.20 | 0.00 | 0 / 36 |
| 1 | v2.0 AI | 0.888 | 0.975 | 0.837 | 0.820 | 0.785 | 0.41 | 0.33 | 2 / 36 |
| 1 | v2.1, chains-only evidence | 0.937 | 0.979 | 0.914 | 0.882 | 0.836 | 0.22 | 0.27 | 2 / 36 |
| 1 | **v2.1** | **0.947** | 0.978 | **0.932** | **0.911** | **0.859** | 0.23 | 0.20 | 2 / 36 |
| 2 | v1.5.0 | 0.486 | 0.955 | 0.427 | 0.488 | 0.450 | 0.17 | 0.02 | 0 / 36 |
| 2 | v2.0 AI | 0.843 | 0.931 | 0.792 | 0.767 | 0.737 | 0.58 | 1.61 | 11 / 36 |
| 2 | v2.1, chains-only evidence | 0.905 | 0.940 | 0.885 | 0.849 | 0.807 | 0.33 | 0.77 | 11 / 36 |
| 2 | **v2.1** | **0.916** | 0.940 | **0.907** | **0.883** | **0.834** | 0.37 | 0.52 | 11 / 36 |

"Chains-only evidence" is v2.1 with evidence restricted to the chains v2.0
kept and without the minimum track probability (the ablation
`v2.1-chains` of the script). On the harder rendering 11 of 36 scenes
without a pattern still give tracks; two models fine-tuned on that rendering
(not shipped) gave tracks on 5 of 74 validation negatives against 18 of 74
for the shipped model, at about 0.01 lower F1.

**Real photographs** (169, no ground truth: proxies only, produced by
`evaluate_v2_1.py compare`).

| Proxy | v1.5.0 | v2.0 AI | v2.1 |
|---|---|---|---|
| Photographs with tracks | 112 | 159 | 157 |
| Tracks | 910 | 2,384 | 2,387 |
| Tracks with at least 80% angular coverage | 592 | 338 | 766 |
| – development split (118) | 420 | 235 | 515 |
| – historical holdout (51) | 172 | 103 | 251 |
| Median per-track angular coverage | 0.92 | 0.26 | 0.42 |
| Traced visible length (px) | 301,008 | 420,552 | 480,459 |
| Observed segments (fragmentation) | 3,424 | 49,881 | 6,114 |
| Image-space crossings | 0 | 0 | 11 (5 photographs) |
| Median on-ridge fraction | 0.994 | 0.969 | 0.963 |

Per photograph, v2.1 has more tracks at 80% coverage (or equal and 10% more
traced length) than v1.5.0 on 116, similar on 26 and fewer on 27; against
v2.0 AI 134, 18 and 17. The 27 are mostly sharp, regular patterns where
v1.5.0 closes one or two outer rings that v2.1 reports as two arcs.

Angular coverage is not accuracy, and on photographs it stays low: 32% of
v2.1 tracks reach 80% coverage (they hold 60% of the traced angle), and 26%
of tracks are arcs under 20% (6% of the traced angle). Tracks with at least 45% coverage, the
threshold below which v1.5.0 reports nothing, number 1,141 with a mean
coverage of 0.85. A review of the development photographs found that the
arcs end where the photograph itself is inconsistent or unreadable:
block-displaced regions where the ring count differs on the two sides of a
garbled band, wide washed-out bands, defocus, lids and lashes. Joining arcs
across such regions would invent ring identity; two merge relaxations that
did so were measured (3 more complete rings in 660) and not kept.

### Known limits of v2.1

- No real-image accuracy is established; that needs verified annotations
  (`scripts/select_annotation_subset.py` and the annotation tool).
- Tracks within a few pixels of the pattern core can cross (the ray order is
  ill-conditioned there): 11 crossings on 5 photographs.
- 12 photographs give no track: 9 without ridges, 1 without parallel
  ridges and 2 where every track is below the probability minimum (short
  arcs of 7–24% coverage, returned as rejected chains).
- The holdout split was inspected during development (five photographs in
  this round before the split was checked) and is not an untouched test set.
- Runtime was not benchmarked in isolation; the fragment merge, which took
  up to two minutes on fragmented photographs, now takes a few seconds with
  identical output.

## v2.1.1: ring-level consolidation and confirmation (24 December 2026)

`EXPERIMENTAL_HYBRID` now reports `experimental-v2.1.1`. The network, the
evidence and the ray-by-ray association are those of v2.1.0; four things
changed after reviewing every one of the 169 photographs.

1. **Ray length.** Rays ended 1.5 periods beyond the outermost chain v2.0
   kept, so rings in the pattern region that v2.0 dropped (fainter outer
   rings) were never sampled. Rays now reach every ridge that is evidence.
2. **Arcs of one ring are one track**
   (`polar_association.group_ring_fragments`). The association bridges gaps
   of at most 45 rays; a lid, a band of lashes or a washed-out sector wider
   than that left one ring as several tracks, each ordered separately.
   Tracks observed on at least 60% of the rays are anchors; every other
   track is placed between the anchors on the rays it shares with them, and
   angularly disjoint tracks whose places agree within 0.3 period, and that
   run parallel to the anchors, are joined. Wide gaps stay open and nothing
   is observed in them.
3. **Detached short tracks are rejected**
   (`polar_association.isolated_tracks`). A track on less than 45% of the
   rays that lies more than four periods outside the pattern, measured on
   the rays they share, is a lid margin or skin texture. It is returned
   among the rejected chains. Applied only when at least three rings exist.
4. **A ring pattern must be confirmed.** A result with fewer than three
   tracks on at least 45% of the rays (the v1.5.0 reporting floor) keeps its
   arcs for review, but `pattern_found` is False, the contract status is
   `FAILED` with `RING_TRACKING_INSUFFICIENT`, and the review page says the
   pattern is not confirmed. Tracks on brow hair or lashes are short arcs;
   both photographs where v2.1.0 reported such tracks as a tracked pattern
   are now unconfirmed.

Rejected after measurement: accepting tracks below the 0.75 probability
minimum when they sit at a ring position. On the photographs about 30% of
their points are not on a bright line of the image (3.6% for accepted
tracks), so they stay rejected.

### Measured results

Synthetic test split, 300 scenes per rendering, same network output for
both rows (ground truth):

| Realism | Version | F1 | Rings recovered | Ring completeness | Tracks per recovered ring | Identity switches / scene | False tracks / scene | Empty scenes confirmed | Mean position error |
|---|---|---|---|---|---|---|---|---|---|
| 1 | v2.1.0 rules | 0.947 | 0.911 | 0.860 | 1.21 | 0.23 | 0.21 | 2 / 36 | 0.25 px |
| 1 | **v2.1.1** | 0.947 | **0.928** | **0.884** | **1.12** | 0.24 | **0.16** | **0 / 36** | 0.25 px |
| 2 | v2.1.0 rules | 0.917 | 0.884 | 0.835 | 1.28 | 0.37 | 0.55 | 11 / 36 | 0.29 px |
| 2 | **v2.1.1** | 0.918 | **0.902** | **0.855** | **1.20** | 0.40 | **0.46** | **0 / 36** | 0.29 px |

Each grouping decision was also scored against the ground-truth ring of the
joined tracks: 275 correct to 2 wrong on realism 1, 271 to 8 on realism 2.
Identity switches rise slightly for that reason. The confirmation rule
leaves 37 (realism 1) and 42 (realism 2) of 264 positive scenes
unconfirmed: scenes whose pattern is mostly outside the frame or occluded,
where fewer than three rings can be followed for 45% of the circle.

Real photographs (169, no annotation):

| Measure | v2.1.0 | v2.1.1 |
|---|---|---|
| Photographs reported as a tracked pattern | 157 | 128 |
| Arcs returned but pattern not confirmed | 0 | 29 |
| No track | 12 | 12 |
| Tracks | 2,387 | 2,140 |
| Tracks on at least 80% of the circle | 766 | 820 |
| Tracks on 45–80% | 375 | 429 |
| Tracks under 45% | 1,246 | 891 |
| Photographs where a track on 80% was lost | – | 0 |

Against the visual review of v2.1.0 output (`all_samples/review.csv`): all
100 photographs judged good or partial stay confirmed; of the 31 judged
"arcs only", 26 are now unconfirmed; both judged "wrong location" are
unconfirmed; one judged weak (its two long tracks follow a lid edge) is
unconfirmed.

Two annotation-free consistency measures (`evaluate_v2_1.py consistency`):

- **Centring.** Intensity is sampled across each traced point; the offset
  to the photograph's own bright line has median 0.26 px, 95th percentile
  1.0 px, 95% within 1 px; 3.6% of points are not on a bright line. The
  synthetic position error (ground truth) is of the same size.
- **Repeatability.** Each photograph is analysed again after a 4° rotation,
  a gamma of 0.97 and JPEG re-compression at quality 85, and the rings are
  mapped back. The confirmed/unconfirmed outcome is the same on all 169.
  Between the two results (tracks on at least 45% of the circle, both
  directions) the median distance is 0.06 px and 94.6% of points are within
  1 px. 4.7% are more than 4 px away: stretches traced in one result and
  not in the other. The number of tracks on at least 80% of the circle is
  the same on 102 photographs, differs by one on 43 and by more on 24 (820
  in the originals, 796 in the copies). Where a ring is traced its position
  is stable; how far round it is traced is not.

Neither is accuracy against a reference. That still needs verified
annotations or a calibration target of known geometry.

### Reproducing

```bash
python scripts/evaluate_v2_1.py consistency $R/originals $O/consistency_v2_1_1 \
  --manifest $R/audit/pseudonym_map.csv --split $R/audit/split.csv --model $M
```

### Known limits of v2.1.1

- The limits listed for v2.1.0 still apply, except that arc-only results
  are no longer reported as tracked.
- The pattern core can lie off the pattern when a lid edge gives the longest
  arcs; rings are then not star-shaped about it and are traced only in part
  (seen on two photographs, both now unconfirmed).
- Rings crossed by lashes are observed between the lashes only. The v1.5.0
  tracker reports more of the circle there (20 photographs with one to four
  more tracks at 80%); whether its extra points are measurements was not
  established.
- The 45% and three-ring confirmation values are engineering settings taken
  from the v1.5.0 configuration and this photograph set, not validated
  capture criteria.
