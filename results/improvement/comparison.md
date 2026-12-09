## Metric comparison (test split, paired by seed)

| Setup | Seeds | Mask mAP@50 (mean ± SD) | Mask mAP@50:95 (mean ± SD) | Mask precision (mean ± SD) | Mask recall (mean ± SD) |
| --- | --- | --- | --- | --- | --- |
| Baseline | 0, 1, 2 | 0.9503 ± 0.0018 | 0.5942 ± 0.0038 | 0.9089 ± 0.0165 | 0.8985 ± 0.0083 |
| Improved (fliplr=0.0 imgsz=1024) | 0, 1, 2 | 0.9549 ± 0.0012 | 0.6159 ± 0.0180 | 0.9127 ± 0.0042 | 0.9097 ± 0.0035 |

### Improved (fliplr=0.0 imgsz=1024) vs baseline (seeds 0, 1, 2)

| Metric | Per-seed delta (s0, s1, s2) | Mean delta ± SD | Paired t (p) | Wilcoxon W (p) | Cohen's d_z | Baseline seed SD | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mask mAP@50 | +0.0034, +0.0048, +0.0056 | +0.0046 ± 0.0011 | 7.15 (0.019) | 0.0 (0.250) | 4.13 | 0.0018 | real improvement (beyond seed SD, paired t p < 0.05) |
| Mask mAP@50:95 | +0.0306, +0.0311, +0.0035 | +0.0217 ± 0.0158 | 2.38 (0.140) | 0.0 (0.250) | 1.38 | 0.0038 | larger than the baseline SD but not significant (paired t p >= 0.05): treat as inconclusive |
| Mask precision | -0.0098, +0.0017, +0.0194 | +0.0038 ± 0.0147 | 0.44 (0.701) | 2.0 (0.750) | 0.26 | 0.0165 | within seed noise (|mean delta| <= baseline SD) |
| Mask recall | +0.0218, +0.0114, +0.0004 | +0.0112 ± 0.0107 | 1.81 (0.212) | 0.0 (0.250) | 1.05 | 0.0083 | larger than the baseline SD but not significant (paired t p >= 0.05): treat as inconclusive |

With 3 seeds the smallest possible Wilcoxon p is 0.250, so it cannot show significance on its own; read it together with the paired t-test and effect size.
