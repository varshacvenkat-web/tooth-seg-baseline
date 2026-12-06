## Robustness on degraded test images (baseline: 3 seeds)

| Test set | baseline mAP@50:95 | baseline drop vs clean |
| --- | --- | --- |
| clean | 0.593 ± 0.003 | — |
| blur sigma 1.5 | 0.569 ± 0.000 | 0.024 (4%) |
| blur sigma 3 | 0.477 ± 0.019 | 0.116 (20%) |
| noise sigma 10 | 0.132 ± 0.032 | 0.462 (78%) |
| noise sigma 25 | 0.000 ± 0.000 | 0.593 (100%) |
| contrast 60% | 0.590 ± 0.004 | 0.003 (1%) |
| contrast 30% | 0.569 ± 0.008 | 0.024 (4%) |
| resolution 50% | 0.582 ± 0.002 | 0.011 (2%) |
| resolution 25% | 0.518 ± 0.004 | 0.075 (13%) |
| clipped right 20% | 0.605 ± 0.006 | -0.011 (-2%) |
| clipped bottom 15% | 0.595 ± 0.004 | -0.001 (-0%) |

Mask mAP@50 per variant is in robustness.csv.

### Empty predictions and overlapping masks (first seed of each model, conf 0.5, NMS IoU 0.7)

| Test set | baseline: images with no tooth | baseline: overlapping mask pixels |
| --- | --- | --- |
| clean | 1% | 2.5% |
| blur sigma 1.5 | 1% | 3.0% |
| blur sigma 3 | 1% | 3.6% |
| noise sigma 10 | 50% | 0.5% |
| noise sigma 25 | 100% | 0.0% |
| contrast 60% | 1% | 2.6% |
| contrast 30% | 1% | 2.9% |
| resolution 50% | 1% | 2.3% |
| resolution 25% | 1% | 2.9% |
| clipped right 20% | 1% | 2.7% |
| clipped bottom 15% | 1% | 2.4% |

Overlapping pixels = share of predicted-mask pixels claimed by two or more teeth before post-processing; predict.py then gives each pixel to the more confident tooth (tests/test_predict.py), so its outputs never overlap. Empty inputs (no teeth) return an empty list and an all-zero mask (tests and results/demo edge cases).

Degradations applied after resizing to the 640 px model input; 'clean' = same resize, no degradation. Clipped variants: true outlines clipped to the visible part.
