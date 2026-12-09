## Robustness on degraded test images (baseline: 3 seeds, improved: 3 seeds)

| Test set | baseline mAP@50:95 | baseline drop vs clean | improved mAP@50:95 | improved drop vs clean |
| --- | --- | --- | --- | --- |
| clean | 0.593 ± 0.003 | — | 0.614 ± 0.015 | — |
| blur sigma 1.5 | 0.569 ± 0.000 | 0.024 (4%) | 0.572 ± 0.014 | 0.042 (7%) |
| blur sigma 3 | 0.477 ± 0.019 | 0.116 (20%) | 0.409 ± 0.007 | 0.205 (33%) |
| noise sigma 10 | 0.132 ± 0.032 | 0.462 (78%) | 0.224 ± 0.080 | 0.390 (64%) |
| noise sigma 25 | 0.000 ± 0.000 | 0.593 (100%) | 0.001 ± 0.001 | 0.613 (100%) |
| contrast 60% | 0.590 ± 0.004 | 0.003 (1%) | 0.608 ± 0.021 | 0.005 (1%) |
| contrast 30% | 0.569 ± 0.008 | 0.024 (4%) | 0.580 ± 0.022 | 0.033 (5%) |
| resolution 50% | 0.582 ± 0.002 | 0.011 (2%) | 0.591 ± 0.014 | 0.022 (4%) |
| resolution 25% | 0.518 ± 0.004 | 0.075 (13%) | 0.495 ± 0.012 | 0.118 (19%) |
| clipped right 20% | 0.605 ± 0.006 | -0.011 (-2%) | 0.608 ± 0.011 | 0.005 (1%) |
| clipped bottom 15% | 0.595 ± 0.004 | -0.001 (-0%) | 0.612 ± 0.016 | 0.001 (0%) |

Mask mAP@50 per variant is in robustness.csv.

### Empty predictions and overlapping masks (first seed of each model, conf 0.5, NMS IoU 0.7)

| Test set | baseline: images with no tooth | baseline: overlapping mask pixels | improved: images with no tooth | improved: overlapping mask pixels |
| --- | --- | --- | --- | --- |
| clean | 1% | 2.5% | 1% | 2.0% |
| blur sigma 1.5 | 1% | 3.0% | 1% | 3.0% |
| blur sigma 3 | 1% | 3.6% | 1% | 1.8% |
| noise sigma 10 | 50% | 0.5% | 15% | 3.7% |
| noise sigma 25 | 100% | 0.0% | 100% | 0.0% |
| contrast 60% | 1% | 2.6% | 1% | 1.8% |
| contrast 30% | 1% | 2.9% | 1% | 2.6% |
| resolution 50% | 1% | 2.3% | 1% | 2.5% |
| resolution 25% | 1% | 2.9% | 1% | 2.3% |
| clipped right 20% | 1% | 2.7% | 1% | 1.6% |
| clipped bottom 15% | 1% | 2.4% | 1% | 2.0% |

Overlapping pixels = share of predicted-mask pixels claimed by two or more teeth before post-processing; predict.py then gives each pixel to the more confident tooth (tests/test_predict.py), so its outputs never overlap. Empty inputs (no teeth) return an empty list and an all-zero mask (tests and results/demo edge cases).

Degradations applied after resizing to the 640 px model input; 'clean' = same resize, no degradation. Clipped variants: true outlines clipped to the visible part.
