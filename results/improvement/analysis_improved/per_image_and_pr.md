## Per-image mean mask IoU (test, 88 images, mean over seeds)

10th / 25th / 50th / 75th / 90th percentile: 0.585 / 0.705 / 0.772 / 0.820 / 0.842
Min 0.073, max 1.000, 3 images below 0.5.

Hardest: 355.jpg (0.07), 412.jpg (0.34), 9.jpg (0.40), 128.jpg (0.52), 68.jpg (0.55)
Easiest: 78.jpg (0.86), 313.jpg (0.86), 301.jpg (0.86), 227.jpg (0.87), 300.jpg (1.00)

## Precision vs recall at the locked operating point (conf 0.5, NMS IoU 0.7; match = same tooth number and IoU >= 0.5)

| Seed | TP | FP | FN | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 2043 | 175 | 201 | 0.921 | 0.910 | 0.916 |
| 1 | 2059 | 165 | 185 | 0.926 | 0.918 | 0.922 |
| 2 | 2035 | 175 | 209 | 0.921 | 0.907 | 0.914 |
| mean ± SD | | 171.667 ± 5.774 | 198.333 ± 12.220 | 0.923 ± 0.003 | 0.912 ± 0.005 | 0.917 ± 0.004 |

Errors are dominated by **false negatives (missed or mis-segmented teeth)**.

False negatives per seed, by cause: wrong number (neighbour) 100.7, missed 74.3, poor boundary 13.7, merged neighbours 9.0, wrong number (other) 0.7
False positives per seed, by kind: wrong_number 111.3, duplicate 29.7, poor_boundary 27.3, phantom 3.3
