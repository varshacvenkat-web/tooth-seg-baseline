## Segmentation quality and instance separation (test split, conf 0.5, NMS IoU 0.7)

Mean ± SD over seeds. Crown = occlusal 40% of each true tooth's height, root = the rest (proxy without anatomical labels).

### All teeth

| Problem | baseline | improved | Change | Verdict |
| --- | --- | --- | --- | --- |
| Teeth detected (recall at the locked confidence) | 0.903 ± 0.010 | 0.912 ± 0.005 | +0.008 | unchanged (within seed noise) |
| Crown IoU (detected teeth) | 0.855 ± 0.002 | 0.858 ± 0.002 | +0.003 | unchanged (within seed noise) |
| Root IoU (detected teeth) | 0.785 ± 0.003 | 0.788 ± 0.003 | +0.003 | unchanged (within seed noise) |
| Boundary IoU (detected teeth) | 0.403 ± 0.006 | 0.430 ± 0.021 | +0.027 | improved |
| Merged with a neighbour | 0.005 ± 0.001 | 0.005 ± 0.001 | +0.000 | unchanged (within seed noise) |
| Missed | 0.036 ± 0.013 | 0.033 ± 0.003 | -0.003 | unchanged (within seed noise) |
| Wrong number (neighbour) | 0.052 ± 0.003 | 0.045 ± 0.003 | -0.007 | improved |
| Poor boundary (overlaps, IoU < 0.5) | 0.004 ± 0.001 | 0.006 ± 0.002 | +0.002 | unchanged (within seed noise) |

### By tooth type (crown IoU / root IoU / boundary IoU / merged rate)

| Tooth type | baseline | improved |
| --- | --- | --- |
| incisor | 0.855 / 0.748 / 0.410 / 0.005 | 0.856 / 0.752 / 0.435 / 0.001 |
| canine | 0.843 / 0.802 / 0.409 / 0.003 | 0.847 / 0.806 / 0.440 / 0.003 |
| premolar | 0.836 / 0.784 / 0.397 / 0.011 | 0.842 / 0.788 / 0.425 / 0.015 |
| molar (1st/2nd) | 0.886 / 0.817 / 0.406 / 0.002 | 0.887 / 0.816 / 0.432 / 0.003 |
| third molar | 0.856 / 0.805 / 0.374 / 0.000 | 0.861 / 0.806 / 0.398 / 0.000 |

### What improved and what remains

- Improved: Boundary IoU (detected teeth); Wrong number (neighbour)
- Unchanged (still unresolved): Teeth detected (recall at the locked confidence); Crown IoU (detected teeth); Root IoU (detected teeth); Merged with a neighbour; Missed; Poor boundary (overlaps, IoU < 0.5)
- Worse: none

### Visual comparisons (10 test images)

`comparisons/`: ground truth | baseline | improved (first seed of each), masks coloured by tooth number (same colour = same number), predictions that are not a correct tooth outlined in red. Images: the 5 hardest for the baseline model, then 5 spread over the rest: 355.jpg, 412.jpg, 9.jpg, 56.jpg, 128.jpg, 121.jpg, 63.jpg, 486.jpg, 416.jpg, 300.jpg.
