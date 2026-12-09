# Tooth instance segmentation on panoramic dental X-rays

YOLO11s-seg finds every tooth in a panoramic X-ray, draws its mask and labels it with its
universal tooth number (1–32). This repo covers the baseline, its seed variance, a post-processing
sweep, per-class / per-image / failure analysis, one pre-registered experiment, robustness checks,
a validated `predict.py`, a targeted [model improvement](#model-improvement) with segmentation-quality,
unseen-image and robustness comparisons, and a [dataset QA pipeline](#dataset-qa) for the annotations.

**Data:** [Teeth Segmentation on Dental X-ray Images](https://www.kaggle.com/datasets/humansintheloop/teeth-segmentation-on-dental-x-ray-images)
(Kaggle, CC0): 598 images, split 70/15/15 → 418 train / 89 val / 91 test (seed 42), then 3 test images removed as
re-exports of train/val scans → **418 / 89 / 88** (exact lists in `splits.json`).

## Results

Week 4 baseline: YOLO11s-seg, 640 px, 50 epochs, seeds 0/1/2, **88-image test set** (3 test images
removed because they were re-exports of train/val scans; see Data integrity below). All numbers are
mean ± SD over the 3 seeds. Raw outputs are in [`results/`](results/).

| Setup | Seeds | Mask mAP@50 (mean ± SD) | Mask mAP@50:95 (mean ± SD) |
| --- | --- | --- | --- |
| Baseline | 0, 1, 2 | 0.9503 ± 0.0018 | 0.5942 ± 0.0038 |
| Tuned post-processing | 0, 1, 2 | 0.9503 ± 0.0018 | 0.5942 ± 0.0038 |
| Experiment 1 (`mosaic: 0.0`, pre-registered, signed off) | 0, 1, 2 | 0.9438 ± 0.0037 | 0.5874 ± 0.0068 |

*Tuned post-processing* = the same baseline weights evaluated with the NMS IoU locked on the validation
set (`configs/postprocess.yaml`); mAP is computed over all confidences (0.001), and precision/recall at the
locked confidence are in `results/analysis/per_image_and_pr.md`. All rows: same test split, same seeds,
paired by seed; per-seed deltas, paired t-test, Wilcoxon and Cohen's d_z will be in `results/comparison.md`.

**Experiment 1: rejected** ([`comparison.md`](results/comparison.md), [`failures_exp1/`](results/failures_exp1/failures.md)).
Pre-registered (`experiments/exp1.yaml`, signed off before training): turning mosaic off should cut
neighbour numbering errors by ≥ 20% and raise mask mAP@50 by more than the baseline seed SD (0.0018).

| Pre-registered test | Baseline | Exp 1 | Result |
| --- | --- | --- | --- |
| Neighbour wrong-number teeth (seed 0, 88 test images) | 123 | 123 | 0% change (needed ≥ 20% fewer) |
| Mask mAP@50, per-seed deltas | | −0.0077, −0.0111, −0.0005 | −0.0064 ± 0.0054 (paired t p = 0.18, d_z = −1.19): lower, not higher |
| Mask mAP@50:95 | 0.5942 | 0.5874 | −0.0067 ± 0.0100 (p = 0.37) |
| Missed teeth (seed 0) | 54 | 101 | almost doubled |

Both pre-registered criteria fail, so the hypothesis is rejected. Mosaic was not causing the numbering
errors, and it was helping detection: without it the model misses nearly twice as many teeth. The worst
numbering failures look like a counting problem instead: in 355.jpg (partly toothless jaw) every lower front
tooth is found and well outlined but the whole run is numbered one position off.

**Threshold sweep (val).** 4 confidences × 4 NMS IoUs; locked NMS IoU 0.7 (the default) and confidence 0.5
(val F1 0.887). Tuning changed nothing on test: an honest null result.
[`results/sweep/sweep_val.md`](results/sweep/sweep_val.md), examples in `results/sweep/nms_example_*.jpg`.

**Operating point (conf 0.5, test).** Precision 0.919 ± 0.008, recall 0.903 ± 0.010, F1 0.911 ± 0.004.
Errors are mostly false negatives, and the largest cause is off-by-one tooth numbering.

**By tooth type** ([`ap_by_type.md`](results/analysis/ap_by_type.md)). AP@50 is high for every type
(0.94 to 0.96). Precise outlines are the hard part: AP@85 is 0.090 for incisors vs 0.339 for 1st/2nd
molars. All teeth: AP@75 0.706, AP@85 0.185.

![AP vs IoU threshold by tooth type](results/analysis/ap_vs_iou_by_type.png)

**Per image** ([`per_image_and_pr.md`](results/analysis/per_image_and_pr.md)). Median mean-mask IoU 0.759;
6 of 88 images below 0.5. Hardest: 355, 412, 9, 193, 128.

![Per-image IoU histogram](results/analysis/per_image_iou_hist.png)

**Failure taxonomy** ([`failures.md`](results/failures/failures.md)), seed 0, 20 worst test images:

| Failure type | Teeth (worst 20) | Teeth (all 88) |
| --- | --- | --- |
| Wrong number, neighbour (off by one) | 70 | 123 |
| Missed | 39 | 54 |
| Poor boundary | 9 | 12 |
| Merged neighbours | 6 | 9 |
| False positive (bone / sinus / background) | 3 | 4 |
| Metallic / restoration, edge clipping | 0 | 0 |

Estimated mAP@50:95 impact: removing the images dominated by neighbour numbering errors gives +0.017 ± 0.001;
missed teeth, +0.010 ± 0.001. Visual catalog: `results/failures/gallery_worst20.jpg`, `catalog_*.jpg`,
`worst_*.jpg`.

![Worst 20 test images](results/failures/gallery_worst20.jpg)

**Robustness** ([`robustness.md`](results/robustness/robustness.md)), drop in mAP@50:95 vs clean:
blur σ1.5 4%, blur σ3 20%, contrast 60% 1%, contrast 30% 4%, Gaussian noise σ10 78%, σ25 100%.
Resolution 50% 2%, 25% 13%; clipped right 20% −2%, bottom 15% 0% (outlines clipped to the visible part).
The model tolerates blur, contrast, resolution loss and clipping but fails on noisy images: at noise σ10 it
finds no tooth at all in 50% of images (100% at σ25). Before post-processing 2.5% of predicted-mask pixels
are claimed by two teeth on clean images; `predict.py` gives each to the more confident tooth.

**Data integrity** ([`integrity.md`](results/integrity.md)). No shared file names or byte-identical
images across splits. An all-pairs comparison after contrast equalisation found 3 radiographs exported
twice (same burned-in date/time) with the copies in different splits: train/250 ~ test/249,
train/26 ~ test/25, val/85 ~ test/86 (similarity 0.999 vs a 99.9th percentile of 0.83 across all
pairs). The 3 test copies are excluded (`configs/duplicate_groups.json`); train and val are unchanged,
so the trained models remain valid. Removing them lowered mAP@50 from 0.9524 to 0.9503. Patient-level
grouping across visits is not possible (no patient IDs in the export).

**predict.py demo** ([`demo.md`](results/demo/demo.md)). 10 unseen test images, all processed; masks
at the original resolution; edge cases (blank, colour, RGBA, 16-bit, corrupted, 20 px, missing file)
handled with a warning or a clear error. 33 unit tests pass (`results/pytest.txt`).

![predict.py on 10 unseen test images](results/demo/demo_contact_sheet.jpg)

## Model improvement

Targets the three biggest Week 4 weaknesses (details and evidence: [`experiments/IMPROVEMENT_PLAN.md`](experiments/IMPROVEMENT_PLAN.md)):

| Weakness (Week 4, 88-image test set) | Change in [`experiments/improve.yaml`](experiments/improve.yaml) |
| --- | --- |
| Off-by-one tooth numbering: 123 teeth, the largest failure type (+0.017 mAP@50:95 if fixed) | `fliplr: 0.0`: stop mirroring training images, which keeps the tooth labels and so teaches that a number can sit on either side of the face |
| Missed teeth: 54 teeth; recall 0.903 < precision 0.919 | `imgsz: 1024`: 1.6× more pixels per tooth side |
| Imprecise outlines: AP 0.950 at IoU 0.5 → 0.185 at 0.85; incisors worst (AP@85 0.090) | (same) |

The first plan used `mosaic: 0.0` for numbering; Experiment 1 rejected it (no change in numbering errors,
nearly twice the missed teeth), so it was replaced before the improved model was trained.

The improved model is trained with 3 seeds on the identical split and evaluated with the identical
settings as the baseline. Run `improvement_colab.ipynb` (or `bash reproduce.sh improve quality unseen robust`):

| Stage | What it reports | Output |
| --- | --- | --- |
| improve | Mask mAP@50, mAP@50:95, precision, recall vs baseline, paired by seed (per-seed deltas, paired t, Wilcoxon, Cohen's d_z); AP by tooth type, P/R at the locked confidence and failure taxonomy for the improved model | `results/improvement/comparison.md`, `analysis_improved/`, `failures_improved/` |
| quality | Per tooth: detection rate, crown IoU, root IoU, boundary IoU, merged neighbours, missed / wrong-number / poor-boundary rates, by tooth type; what improved and what remains; 10 ground-truth vs baseline vs improved comparisons | `results/improvement/quality/` |
| unseen | 20 held-out test images chosen *before* any model runs from pixels and ground truth only (crowns/implants, overlapping teeth, low quality), checked against `splits.json`; mAP, P, R, F1, per-image IoU vs the validation split, per tag; optional outside radiographs (`EXTRA_IMAGES`) | `results/improvement/unseen/` |
| robust | Blur, noise, contrast, resolution 50% / 25%, clipped right 20% / bottom 15%; empty-prediction rate and overlapping-mask pixels; baseline vs improved | `results/improvement/robustness/` |

**Results** (88-image test set, mean ± SD over seeds 0, 1, 2; all files in [`results/improvement/`](results/improvement/)):

| Metric | Baseline | Improved (`fliplr: 0.0`, `imgsz: 1024`) | Per-seed deltas | Verdict |
| --- | --- | --- | --- | --- |
| Mask mAP@50 | 0.9503 ± 0.0018 | **0.9549 ± 0.0012** | +0.0034, +0.0048, +0.0056 | real improvement (paired t p = 0.019, d_z = 4.1) |
| Mask mAP@50:95 | 0.5942 ± 0.0038 | **0.6159 ± 0.0180** | +0.0306, +0.0311, +0.0035 | +0.022, larger than seed noise but not significant (p = 0.14): seed 2 gained little |
| Mask precision | 0.909 ± 0.017 | 0.913 ± 0.004 | | within seed noise |
| Mask recall | 0.899 ± 0.008 | 0.910 ± 0.004 | | +0.011, not significant (p = 0.21) |
| AP@75 / AP@85 (all teeth) | 0.706 / 0.185 | 0.759 / 0.214 | | sharper outlines, most for canines and molars |

[`comparison.md`](results/improvement/comparison.md), [`ap_by_type.md`](results/improvement/analysis_improved/ap_by_type.md),
[`per_image_and_pr.md`](results/improvement/analysis_improved/per_image_and_pr.md) (P 0.923, R 0.912, F1 0.917 at the locked confidence).

**Segmentation quality and instance separation** ([`seg_quality.md`](results/improvement/quality/seg_quality.md)):

| Problem (all test teeth, 3 seeds) | Baseline | Improved | Verdict |
| --- | --- | --- | --- |
| Boundary IoU (outline accuracy) | 0.403 | 0.430 | **improved** (every tooth type) |
| Off-by-one numbering | 5.2% of teeth | 4.5% | **improved** (−13%; seed 0: 123 → 103 teeth) |
| Teeth detected | 90.3% | 91.2% | unchanged within seed noise |
| Crown IoU / root IoU | 0.855 / 0.785 | 0.858 / 0.788 | unchanged: roots remain the weaker part (incisor roots 0.75) |
| Merged with a neighbour | 0.5% | 0.5% | unchanged (rare) |
| Missed | 3.6% | 3.3% | unchanged |

Improved: outline accuracy and off-by-one numbering. Still unresolved: numbering in partly toothless jaws
(355.jpg and 412.jpg are still the two hardest images; whole runs of teeth shift by one position), root
outlines, and missed teeth. Ten ground truth | baseline | improved comparisons, the 5 hardest test images and
5 spread over the rest, are in [`quality/comparisons/`](results/improvement/quality/comparisons/):

![Ground truth vs baseline vs improved](results/improvement/quality/comparisons/02_412.jpg)

**Unseen images** ([`unseen.md`](results/improvement/unseen/unseen.md)): 20 held-out test images picked before any
model ran (8 with crowns/implants/fillings, 6 with overlapping teeth, 12 low quality; none in train or val). Improved
vs baseline: mAP@50:95 0.603 vs 0.587, recall 0.892 vs 0.883. Both models score slightly *higher* on these 20 than on
the validation split (+0.013 mAP@50:95), so the tagged "hard" cases are not harder overall than validation. The one tag
that is consistently harder is **overlapping teeth** (F1 0.80–0.83 vs 0.90 overall), and the improved model did not
fix it. Restorations improved most (recall 0.881 → 0.918).

**Robustness vs the baseline** ([`robustness.md`](results/improvement/robustness/robustness.md)): the improved model is
**more robust to noise** (σ10: 0.224 vs 0.132 mAP@50:95; images with no tooth found 15% vs 50%) but **less robust to
blur and low resolution** (blur σ3: −33% vs −20%; 25% resolution: −19% vs −13%). It learned finer detail at 1,024 px and
depends more on it. Contrast and clipping barely affect either model; overlapping mask pixels before post-processing
stay at 2–4% (0 after `predict.py`). Noise σ25 still defeats both.

## Dataset QA

`bash reproduce.sh qa` (or `week7_qa_colab.ipynb`, CPU is enough) checks every radiograph and
annotation in the Kaggle export and the converted YOLO labels, then writes a report, overlays and
review files to `results/qa/`. The 27 rules, their severities and thresholds are documented in
[`docs/ANNOTATION_QA.md`](docs/ANNOTATION_QA.md):

- **Dataset validation:** corrupted images, missing annotations, orphan annotations, duplicate entries
  (byte-identical files and contrast-altered re-exports of the same scan), image size vs annotation/mask size.
- **Format:** JSON structure, class names, geometry types, YOLO label lines (class ids, coordinate count and range).
- **Annotation quality:** invalid (self-intersecting) polygons, vertices outside the image, incomplete
  outlines, repeated tooth numbers, duplicated masks, overlapping teeth, unusually small / large / irregular
  masks per tooth type, machine mask vs polygon disagreement.
- **Labelling consistency:** upper/lower jaw and left-right order of the tooth numbers along each arch.
- **Report** (`qa_report.md`, `qa_summary.json`): images reviewed, valid and invalid annotations, images
  flagged for manual review, most common findings, distribution of annotations by tooth category and number.
- **Visual inspection and manual review:** overlays of every flagged image (problem teeth in red) and a
  sample of valid ones, contact sheets, `review.csv` with decision columns, and `review.html` to record a
  decision per image and export it as CSV.

`tests/test_qa.py` tests each rule and checks that one planted defect per rule family in a fake dataset
(`scripts/make_fake_kaggle.py OUT 40 defects`) is found and that the clean fake dataset has no errors.

**Results** ([`qa_report.md`](results/qa/qa_report.md), all 598 images of the Kaggle export):

| | Count |
| --- | --- |
| Images reviewed | 598 |
| Valid images (no findings) | 314 |
| Flagged for manual review | 284 (46 with errors, 238 warnings only) |
| Tooth annotations | 15,318 |
| Valid / invalid annotations | 15,258 / 60 |

- **Invalid annotations (errors):** 47 self-intersecting polygons in 41 images, 5 zero-area polygons, 1 mask drawn
  twice. No corrupted images, missing annotations, dimension mismatches or out-of-image vertices.
- **Most common warnings:** crude or incomplete outlines (378 teeth with < 8 vertices or one long chord), repeated tooth
  numbers (293 in 64 images), unusually small teeth (208), irregular shapes (94), large overlaps (68).
- **Labelling inconsistency, the main finding:** 64 images reuse tooth numbers and 30 have more than 32 tooth objects.
  The overlays show children's scans with **mixed dentition**: a primary tooth and the permanent tooth developing
  under it are both labelled with the same universal number (e.g. 214.jpg). The numbering scheme has no labels for
  primary teeth, so those images give the model contradictory targets: a likely contributor to its numbering errors
  and to `predict.py`'s "tooth number appears twice" warnings.
- **Duplicates:** 9 radiographs exported twice with different contrast (3 crossed splits and were removed from the
  test set in Week 4).
- **Distribution:** incisors 4,378, canines 2,249, premolars 3,947, 1st/2nd molars 3,451, third molars 1,293
  (fewest: 2.2 per image of 4 possible).
- Flagged images: `results/qa/review.html` (open locally: overlays, findings, a decision per image, CSV export),
  `gallery_flagged.jpg`, `gallery_valid.jpg`.

`MASK_POLY_DISAGREE` (571 findings, almost all in the mixed-dentition images) counted repeated numbers wrongly in
this run: the label map stores one value per number. The rule now compares per tooth number; the next QA run
updates this count.

## Setup

```bash
git clone https://github.com/varshacvenkat-web/tooth-seg-baseline && cd tooth-seg-baseline
pip install -r requirements.txt          # plus a CUDA build of torch for training
export KAGGLE_API_TOKEN=...              # only needed to download the dataset
```

In Colab, open a notebook instead: it does all of this and keeps runs on Google Drive.
`week4_colab.ipynb` (baseline, analysis, Experiment 1), `improvement_colab.ipynb` (model improvement),
`week7_qa_colab.ipynb` (dataset QA).

## Reproduce everything (one command)

```bash
bash reproduce.sh
```

| Stage | Command | What it does | Main outputs |
| --- | --- | --- | --- |
| data | `bash reproduce.sh data` | Download, convert masks to YOLO polygons, split, leakage check | `data/teeth_yolo/`, `results/integrity.md` |
| baseline | `bash reproduce.sh baseline` | Train 3 seeds; test metrics; val threshold sweep; tuned test metrics | `results/baseline_test.md`, `results/sweep/`, `configs/postprocess.yaml` |
| analyze | `bash reproduce.sh analyze` | AP by tooth type and IoU; per-image IoU; precision/recall; 20-worst failure taxonomy and impact; degradation test; config audit | `results/analysis/`, `results/failures/`, `results/robustness/`, `results/integrity.md` |
| demo | `bash reproduce.sh demo` | `predict.py` on 10 unseen images + edge cases | `results/demo/` |
| tests | `bash reproduce.sh tests` | pytest | `results/pytest.txt` |
| exp1 | `bash reproduce.sh exp1` | Pre-registered experiment (needs `experiments/exp1.yaml` signed off), paired comparison | `results/comparison.md` |
| qa | `bash reproduce.sh qa` | Dataset and annotation validation, report, overlays, review files | `results/qa/` |
| improve | `bash reproduce.sh improve` | Train the improved model (3 seeds, `experiments/improve.yaml`); compare with baseline | `results/improvement/` |
| quality / unseen / robust | `bash reproduce.sh quality unseen robust` | Segmentation quality, 20 unseen images vs val, stress test; baseline vs improved | `results/improvement/quality/`, `unseen/`, `robustness/` |

Finished training runs are skipped on rerun. Options: `SEEDS="0 1 2 3 4"`, `RUNS_DIR=/path/to/runs`,
`DEMO_IMAGES=/path/to/new/xrays`, `EXTRA_IMAGES=/path/to/outside/xrays` (unseen stage). `SMOKE=1 bash reproduce.sh` runs the whole pipeline on a small fake
dataset on a CPU in a few minutes, to check the code before spending GPU time.

**Expected runtime** on a Colab T4: ~18 min per baseline seed at 640 px; the sweep, analysis and
degradation stages ~20–30 min together; an `imgsz=1024` model ~45 min per seed; quality + unseen + robust
~45 min for baseline and improved together; dataset QA a few minutes on a CPU.

## Use the model

```bash
python predict.py path/to/xray.jpg --weights weights/best.pt --out predictions/
python predict.py folder/ --weights weights/best.pt --conf-thresh 0.5
python predict.py folder/ --weights weights/best.pt --count-sweep 0.1,0.25,0.5,0.75   # teeth per image vs threshold
```

| Output | Contents |
| --- | --- |
| `<name>.json` | Per tooth: `tooth` (1–32), `confidence`, `box_xyxy`, `polygon` (original pixel coordinates), `area_px`; plus warnings |
| `<name>_labels.png` | Original size; pixel value = tooth number, 0 = background |
| `<name>_masks.npz` | `masks`: N × H × W boolean, one binary mask per tooth, original resolution |
| `<name>_overlay.jpg` | The X-ray with the polygons drawn on (alignment check) |

Defaults for `--conf-thresh` and `--iou` come from `configs/postprocess.yaml` (locked on the
validation set by `src/sweep.py`). Weights are not stored in git: [download link].

**Preprocessing parity.** `predict.py` reads images exactly as Ultralytics does during evaluation
(8-bit, 3-channel BGR), resizes the long side to the training size with bilinear interpolation and pads
with gray 114; masks are cropped out of the padding and resized back to the original resolution.
`tests/test_preprocess.py::test_parity_with_ultralytics_eval_loader` fails if this ever drifts.

**Edge cases handled:** missing, corrupted or too-small files (clear error, other images still run);
colour, RGBA and 16-bit images (converted, with a warning); no teeth found (empty JSON, blank mask);
overlapping masks (each pixel to the more confident tooth); tiny spurious masks (`--min-area-frac`,
default 0.05% of the image); invalid polygons (repaired with shapely or dropped; never < 3 points).

## Repository layout

```
reproduce.sh              one command: data → qa → baseline → analysis → demo → improvement → tests → exp1
predict.py                inference → JSON + label PNG + binary masks + overlay
src/common.py             settings and preprocessing shared by training, evaluation and predict.py
src/convert.py            Kaggle masks → YOLO polygons, split, splits.json
src/train.py              training with the locked settings; --set key=value for one experimental change
src/evaluate.py           per-seed test metrics, mean ± SD
src/sweep.py              confidence × NMS IoU sweep on val; locks configs/postprocess.yaml
src/imgeval.py            per-image, per-tooth matching and failure categories
src/analyze.py            AP by tooth type and IoU threshold, per-image IoU, precision/recall
src/failures.py           20-worst taxonomy, visual catalog, mAP impact estimate
src/compare.py            paired t-test, Wilcoxon, effect size, per-seed deltas
src/degrade.py            blur / noise / contrast / resolution / clipping stress test, empty and overlapping masks
src/segquality.py         crown / root / boundary IoU, merged teeth, GT vs prediction comparisons
src/unseen.py             20 held-out challenging images (chosen without the model) vs validation
src/dataset_qa.py         dataset QA: validation, report, overlays, review.csv / review.html
src/qa_rules.py           the QA rules (one small function each); documented in docs/ANNOTATION_QA.md
src/check_integrity.py    split leakage check and baseline config audit
src/demo.py               predict.py on 10 unseen images + edge cases
experiments/              exp1.yaml (pre-registration), improve.yaml + IMPROVEMENT_PLAN.md (model improvement)
docs/ANNOTATION_QA.md     annotation validation rules and thresholds
tests/                    pytest: preprocessing parity, predict.py edge cases, QA rules, improvement helpers
```

## Known limitations

- No patient IDs in the dataset: splits are checked for duplicate and near-duplicate images, but two
  visits of the same patient could still land in different splits.
- One source only: generalisation to other scanners or clinics is untested.
- 3 seeds give a rough noise estimate; the Wilcoxon test cannot reach p < 0.05 with fewer than 6 seeds.
- Metal and field-of-view failure flags are image heuristics, checked by eye in the gallery.
- The dataset metadata lists a 33rd class, `13(polygon)`, with no instances; it does not affect mAP.
- Crown vs root quality uses a geometric proxy (the occlusal 40% of each true tooth's height), not
  anatomical labels; the cemento-enamel junction is not annotated.
- The 20 "unseen" images are held-out test images from the same dataset; truly external radiographs can
  be added with `EXTRA_IMAGES`, but without labels they get no accuracy numbers.
- Dataset QA thresholds (size/shape robust z, overlap share, order tolerance) flag candidates for review;
  a flag is not proof of an annotation error.
