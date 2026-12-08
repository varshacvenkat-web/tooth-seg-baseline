## Metric comparison (test split, paired by seed)

| Setup | Seeds | Mask mAP@50 (mean ± SD) | Mask mAP@50:95 (mean ± SD) | Mask precision (mean ± SD) | Mask recall (mean ± SD) |
| --- | --- | --- | --- | --- | --- |
| Baseline | 0, 1, 2 | 0.9503 ± 0.0018 | 0.5942 ± 0.0038 | 0.9089 ± 0.0165 | 0.8985 ± 0.0083 |
| Tuned post-processing | 0, 1, 2 | 0.9503 ± 0.0018 | 0.5942 ± 0.0038 | 0.9089 ± 0.0165 | 0.8985 ± 0.0083 |
| Exp 1 (mosaic=0.0) | 0, 1, 2 | 0.9438 ± 0.0037 | 0.5874 ± 0.0068 | 0.9007 ± 0.0194 | 0.8969 ± 0.0101 |

### Tuned post-processing vs baseline (seeds 0, 1, 2)

| Metric | Per-seed delta (s0, s1, s2) | Mean delta ± SD | Paired t (p) | Wilcoxon W (p) | Cohen's d_z | Baseline seed SD | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mask mAP@50 | +0.0000, +0.0000, +0.0000 | +0.0000 ± 0.0000 | nan (nan) | nan (1.000) | 0.00 | 0.0018 | within seed noise (|mean delta| <= baseline SD) |
| Mask mAP@50:95 | +0.0000, +0.0000, +0.0000 | +0.0000 ± 0.0000 | nan (nan) | nan (1.000) | 0.00 | 0.0038 | within seed noise (|mean delta| <= baseline SD) |
| Mask precision | +0.0000, +0.0000, +0.0000 | +0.0000 ± 0.0000 | nan (nan) | nan (1.000) | 0.00 | 0.0165 | within seed noise (|mean delta| <= baseline SD) |
| Mask recall | +0.0000, +0.0000, +0.0000 | +0.0000 ± 0.0000 | nan (nan) | nan (1.000) | 0.00 | 0.0083 | within seed noise (|mean delta| <= baseline SD) |

With 3 seeds the smallest possible Wilcoxon p is 0.250, so it cannot show significance on its own; read it together with the paired t-test and effect size.

### Exp 1 (mosaic=0.0) vs baseline (seeds 0, 1, 2)

| Metric | Per-seed delta (s0, s1, s2) | Mean delta ± SD | Paired t (p) | Wilcoxon W (p) | Cohen's d_z | Baseline seed SD | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mask mAP@50 | -0.0077, -0.0111, -0.0005 | -0.0064 ± 0.0054 | -2.06 (0.176) | 0.0 (0.250) | -1.19 | 0.0018 | larger than the baseline SD but not significant (paired t p >= 0.05): treat as inconclusive |
| Mask mAP@50:95 | +0.0028, -0.0172, -0.0058 | -0.0067 ± 0.0100 | -1.16 (0.365) | 1.0 (0.500) | -0.67 | 0.0038 | larger than the baseline SD but not significant (paired t p >= 0.05): treat as inconclusive |
| Mask precision | -0.0425, -0.0056, +0.0235 | -0.0082 ± 0.0331 | -0.43 (0.709) | 2.0 (0.750) | -0.25 | 0.0165 | within seed noise (|mean delta| <= baseline SD) |
| Mask recall | +0.0192, -0.0087, -0.0153 | -0.0016 ± 0.0183 | -0.15 (0.894) | 3.0 (1.000) | -0.09 | 0.0083 | within seed noise (|mean delta| <= baseline SD) |

With 3 seeds the smallest possible Wilcoxon p is 0.250, so it cannot show significance on its own; read it together with the paired t-test and effect size.
