# Model improvement plan

## The three most significant weaknesses (Week 4 failure analysis, 88-image test set)

| # | Weakness | Evidence (Week 4, `results/`) |
| --- | --- | --- |
| 1 | **Off-by-one tooth numbering**: the tooth is found and outlined, but given its neighbour's number | Largest failure type: 123 of 2,244 test teeth (seed 0), 70 in the 20 worst images, 19 of those 20 images affected. Removing the images it dominates: +0.017 ± 0.001 mAP@50:95, the largest estimated gain (`failures/failures.md`). False positives are mostly the same error (130 per seed, `analysis/per_image_and_pr.md`). |
| 2 | **Missed teeth** | Second failure type: 54 teeth (seed 0), 15 of the 20 worst images; +0.010 ± 0.001 mAP@50:95 if fixed. Recall 0.903 < precision 0.919 at the locked confidence: errors are mostly false negatives. |
| 3 | **Imprecise outlines, worst on thin teeth** | AP falls from 0.950 at IoU 0.5 to 0.706 at 0.75 and 0.185 at 0.85. Incisors drop most (AP@85 0.090 vs 0.339 for 1st/2nd molars; `analysis/ap_by_type.md`). Twelve "poor boundary" teeth and nine merged pairs (seed 0). |

Also noted, not targeted here: sensitivity to image noise (−78% mAP@50:95 at noise σ 10,
`robustness/robustness.md`). Ultralytics has no built-in noise augmentation, so a fix needs a
custom augmentation pipeline: a candidate for the next round.

## The two improvements (`experiments/improve.yaml`)

| Change | Targets | Why it should help |
| --- | --- | --- |
| `fliplr: 0.0` | Weakness 1 | Ultralytics mirrors half the training images left-right but keeps their class labels, and for this task the class *is* the side: after a flip, tooth 8 sits where tooth 9 belongs and is still labelled 8. Horizontal position, the strongest cue for a tooth's number, becomes unreliable in training, leaving counting along the arch, which is exactly what fails (e.g. a whole run of lower teeth numbered one position off in 355.jpg). Without the flip, every training image keeps the true left/right layout. |
| `imgsz: 1024` | Weaknesses 2 and 3 | At 640 px a 2,000+ px-wide panoramic is shrunk ~3.2×, so an incisor is about 20 px wide and its outline a few pixels thick. At 1,024 px each tooth has 1.6× more pixels per side, which should help small, thin teeth (detection) and outline precision (AP@75/85). Costs ~2.5× training time and slower inference. |

The improved model applies both.

### Why not mosaic (Experiment 1)

The first plan targeted numbering with `mosaic: 0.0` (the full arch in every training image). Experiment 1
tested that change alone, pre-registered and signed off, and rejected it: neighbour numbering errors were
unchanged (123 vs 123, seed 0), mask mAP@50 fell by 0.0064 ± 0.0054, and missed teeth almost doubled (54 → 101):
mosaic's extra variety was helping detection. So mosaic stays on, and the numbering fix moved to the flip.

## How it is compared (identical splits and evaluation)

- Same `splits.json` (418 / 89 / 88, duplicates removed), same seeds 0, 1, 2, same 50 epochs and
  optimiser, same locked post-processing (`configs/postprocess.yaml`, chosen on val for the baseline).
- Each model is evaluated at the image size it was trained at.
- Reported: mask mAP@50, mAP@50:95, precision and recall, paired by seed with per-seed deltas,
  paired t-test, Wilcoxon and Cohen's d_z (`results/improvement/comparison.md`).
- Segmentation quality per tooth (crown, root, boundary IoU, merged teeth) with 10 visual
  comparisons (`results/improvement/quality/`), 20 held-out challenging images vs validation
  (`results/improvement/unseen/`), and the stress test for both models
  (`results/improvement/robustness/`).
