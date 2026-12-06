# Annotation validation rules

`src/dataset_qa.py` checks every radiograph and annotation in the Kaggle export (and, with `--yolo`, the
converted YOLO dataset) against the rules below. The rules live in `src/qa_rules.py`; each one is a
small function with a unit test in `tests/test_qa.py`, and a test fails if a rule is missing from this page.

Run it:

```bash
bash reproduce.sh qa                       # downloads/converts the data if needed, then runs the QA
python src/dataset_qa.py --src "data/Teeth Segmentation JSON" --yolo data/teeth_yolo --out results/qa
SMOKE=1 bash reproduce.sh qa               # on fake data with planted defects, no download
```

## Severity

- **error**: the annotation (or image) is invalid; it cannot be used as is. A tooth annotation counts as
  invalid if it has an error itself or its image has an image-level error (unreadable image, wrong
  dimensions, malformed file).
- **warning**: plausible but unusual. Not counted as invalid, but the image is flagged for manual review.

An image is **valid** with no findings, **flagged** with warnings only, **invalid** with at least one error.
Every flagged or invalid image goes to `review.csv` / `review.html` for a manual decision.

## 1. Dataset validation (images and files)

| Rule | Severity | Check |
| --- | --- | --- |
| `IMG_CORRUPT` | error | The image file cannot be decoded by OpenCV (truncated, wrong format, empty). |
| `IMG_MISSING` | error | An annotation JSON exists but there is no image for it (orphan annotation). |
| `ANN_MISSING` | error | An image has no annotation JSON (or, without an `ann/` folder, no machine mask). In the YOLO dataset: no label file. |
| `ANN_EMPTY` | warning | The annotation file exists but contains no tooth objects. |
| `DUP_FILE` | error | Two image files are byte-identical (MD5): a duplicate entry under another name. Reported on every copy after the first. |
| `DUP_SCAN` | warning | Two images are the same radiograph re-exported with different contrast: contrast-equalised image correlation ≥ 0.90 **and** bottom text-strip correlation ≥ 0.80 (same burned-in date/time). Same test as `check_integrity.py`. |
| `DIM_MISMATCH` | error | The image size differs from the `size` stored in its annotation JSON, or from its machine mask. Coordinates cannot be trusted. |
| `DIM_UNUSUAL` | warning | Image area or aspect ratio is far from the dataset's typical value (robust z > 3.5; when every image has the same size, > 25% away). |

## 2. Annotation format

| Rule | Severity | Check |
| --- | --- | --- |
| `ANN_FORMAT` | error | The JSON does not parse, has no `objects` list or no `size {height, width}`, or an object is missing its points/bitmap. |
| `CLASS_UNKNOWN` | error | The class title is not a tooth number 1–32 (universal numbering; `13(polygon)` reads as 13). |
| `GEOM_UNSUPPORTED` | error | Geometry is not `polygon` or `bitmap` (bitmaps are decoded from base64 + zlib PNG and traced). |
| `YOLO_FORMAT` | error | A YOLO label line has a class id outside the names in `data.yaml`, an odd number of coordinates, non-numbers, or coordinates outside 0–1. |

## 3. Annotation quality

| Rule | Severity | Check |
| --- | --- | --- |
| `POLY_TOO_FEW` | error | A polygon has fewer than 3 vertices. |
| `POLY_ZERO_AREA` | error | A polygon encloses no area (collinear points). |
| `POLY_INVALID` | error | The polygon is not valid in shapely terms (self-intersection, bow-tie, ring crossing itself). |
| `POLY_OUTSIDE` | error | A vertex lies more than 1 px outside the image. |
| `POLY_INCOMPLETE` | warning | Outline looks incomplete: fewer than 8 vertices for a whole tooth, or one edge longer than 35% of the perimeter (a missing stretch of boundary closed by a straight chord). Polygons only; traced bitmaps are exempt. |
| `TOOTH_REPEATED` | warning | Two different objects in one image share a tooth number. In this dataset that is mostly **mixed dentition**: in children's scans a primary tooth and the permanent tooth developing under it are both labelled with the permanent tooth's universal number. Not invalid in itself, but the number no longer identifies one tooth, so it is flagged for review. |
| `MASK_DUPLICATE` | error | Two objects are the same mask drawn twice (IoU ≥ 0.90). |
| `MASK_OVERLAP` | warning | Two different teeth overlap by more than 25% of the smaller one. Neighbouring teeth overlap in a panoramic projection (up to ~17% for 90% of overlapping pairs in this dataset), so only larger overlaps are flagged. |
| `SIZE_SMALL` / `SIZE_LARGE` | warning | Tooth area (as a share of the image) is unusual for its tooth type: robust z-score of log-area below −3.5 / above 3.5, computed per type (incisor, canine, premolar, molar, third molar) over the whole dataset. |
| `SHAPE_IRREGULAR` | warning | Solidity (area ÷ convex-hull area) below 0.80 **and** robust z below −3.5 for its tooth type, or one tooth's annotation is split into several separate pieces. (Both conditions: with tight distributions a z-score alone flags solidity 0.95.) |
| `MASK_POLY_DISAGREE` | warning | The export's machine mask and the polygon for the same tooth disagree (IoU < 0.8), measured outside pixels where two polygons overlap (a label map can hold only one class per pixel): one of the two was edited without the other. |
| `TOO_MANY_TEETH` | warning | More than 32 tooth objects in one image: mixed dentition (primary and permanent teeth) or extra annotations. |

## 4. Tooth labelling consistency

Universal numbering on a panoramic radiograph (the patient's right is on the image's left):
the upper jaw runs 1 → 16 from left to right, the lower jaw 17 → 32 from right to left.

| Rule | Severity | Check |
| --- | --- | --- |
| `LABEL_JAW` | warning | An upper tooth (1–16) sits below the opposing lower teeth directly beneath it (the two nearest within 1.5 tooth widths), or a lower tooth above the upper teeth over it. Compared locally because the occlusal plane curves upward towards the back molars in a panoramic image; a single global midline wrongly flags lower third molars. |
| `LABEL_ORDER` | warning | Two consecutive annotated teeth in the same jaw are in the wrong left-right order by more than half a median tooth width: a likely swapped or off-by-one label. Teeth with repeated numbers are left out (already an error). |

## Thresholds

All thresholds are constants at the top of `src/qa_rules.py` (`OUTSIDE_TOL_PX`, `FEW_POINTS`,
`MAX_EDGE_FRAC`, `DUP_MASK_IOU`, `OVERLAP_FRAC`, `ROBUST_Z`, `LOW_SOLIDITY`, `ORDER_TOL`, `NEAR_DUP_IMAGE`,
`NEAR_DUP_STRIP`). Pairwise and shape checks run on masks rasterised with a 512 px long side.

**Calibration on the real dataset.** The first run on the 598 Kaggle images flagged 562 images. Reading the
findings showed four rules firing on normal anatomy rather than annotation problems, so they were
recalibrated (this page describes the current versions): `LABEL_JAW` (a global midline flagged the
upward-curving lower third molars 17/32 in 134 and 118 images), `SHAPE_IRREGULAR` (z-score alone flagged
solidity 0.95), `MASK_OVERLAP` (5% flagged normal neighbour overlap in 453 images) and `MASK_POLY_DISAGREE`
(disagreement was the label map's one-class-per-pixel limit in overlaps). `TOOTH_REPEATED` and
`TOO_MANY_TEETH` became warnings after the overlays showed children's scans with primary and permanent
teeth sharing numbers (e.g. 214.jpg).

## Outputs and manual review

| File | Content |
| --- | --- |
| `qa_report.md`, `qa_summary.json` | Totals, valid/invalid annotations, images flagged, most common findings, distribution by tooth category and number, image sizes |
| `issues.csv` | Every finding: image, tooth, rule, severity, message |
| `images.csv`, `objects.csv` | Status per image; area, solidity and validity per tooth annotation |
| `overlays/` | Annotation overlays on the original radiograph: every flagged image plus 12 valid ones. Problem teeth are outlined in red; findings are listed above the image. |
| `gallery_flagged.jpg`, `gallery_valid.jpg` | Contact sheets of flagged and valid examples |
| `review.csv` | One row per flagged image with empty `reviewer_decision` and `reviewer_notes` columns |
| `review.html` | The same list as a page: overlay, findings and a decision per image (accept as is / fix annotation / exclude image), with an "Export decisions CSV" button |

Verification: `make_fake_kaggle.py ... defects` plants one defect per rule family in known images;
`tests/test_qa.py` checks every one is found and that the clean fake dataset has no errors.
