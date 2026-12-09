## Unseen-image validation (20 test images vs the validation split)

Selection frozen before any model ran (sha256 05451b50b21e); none of the 20 images is in train (418) or val (89) in data/teeth_yolo/splits.json. Locked conf 0.5, NMS IoU 0.7; mAP at conf 0.001. P / R / F1 at the locked confidence; IoU = mean per-image mask IoU. Mean ± SD over seeds.

| Model | Images | mAP50 | mAP50-95 | P | R | F1 | IoU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | unseen 20 | 0.940 ± 0.003 | 0.587 ± 0.004 | 0.917 ± 0.004 | 0.883 ± 0.012 | 0.900 ± 0.005 | 0.725 ± 0.010 |
| baseline | validation | 0.931 ± 0.002 | 0.574 ± 0.003 | 0.898 ± 0.008 | 0.877 ± 0.012 | 0.887 ± 0.002 | 0.697 ± 0.008 |
| baseline |   tag: restorations (8) | — | — | 0.918 ± 0.008 | 0.881 ± 0.021 | 0.899 ± 0.014 | 0.726 ± 0.015 |
| baseline |   tag: overlap (6) | — | — | 0.870 ± 0.015 | 0.797 ± 0.007 | 0.832 ± 0.010 | 0.649 ± 0.002 |
| baseline |   tag: low quality (12) | — | — | 0.890 ± 0.012 | 0.841 ± 0.012 | 0.865 ± 0.002 | 0.694 ± 0.011 |
| baseline |   tag: typical (2) | — | — | 0.962 ± 0.013 | 0.948 ± 0.034 | 0.955 ± 0.023 | 0.742 ± 0.029 |
| improved | unseen 20 | 0.945 ± 0.001 | 0.603 ± 0.020 | 0.911 ± 0.007 | 0.892 ± 0.008 | 0.901 ± 0.007 | 0.736 ± 0.006 |
| improved | validation | 0.934 ± 0.004 | 0.589 ± 0.014 | 0.894 ± 0.006 | 0.876 ± 0.003 | 0.885 ± 0.003 | 0.702 ± 0.006 |
| improved |   tag: restorations (8) | — | — | 0.922 ± 0.007 | 0.918 ± 0.013 | 0.920 ± 0.006 | 0.756 ± 0.007 |
| improved |   tag: overlap (6) | — | — | 0.831 ± 0.018 | 0.780 ± 0.009 | 0.804 ± 0.005 | 0.641 ± 0.008 |
| improved |   tag: low quality (12) | — | — | 0.879 ± 0.008 | 0.853 ± 0.008 | 0.866 ± 0.007 | 0.708 ± 0.008 |
| improved |   tag: typical (2) | — | — | 0.955 ± 0.045 | 0.956 ± 0.059 | 0.955 ± 0.052 | 0.744 ± 0.065 |

baseline: mAP@50:95 on the 20 unseen images is +0.013 vs validation (not lower; the selection over-represents hard cases on purpose).

improved: mAP@50:95 on the 20 unseen images is +0.013 vs validation (not lower; the selection over-represents hard cases on purpose).

Selected: 172.jpg (restorations), 292.jpg (overlap), 230.jpg (low quality), 594.jpg (restorations), 448.jpg (overlap), 192.jpg (low quality), 193.jpg (restorations), 9.jpg (overlap), 464.jpg (low quality), 104.jpg (restorations), 121.jpg (overlap), 521.jpg (low quality), 399.jpg (restorations), 93.jpg (overlap), 212.jpg (low quality), 522.jpg (typical), 295.jpg (typical), 90.jpg (typical), 96.jpg (typical), 469.jpg (typical).
Tag counts among the selection (an image can have several): restorations 8, overlap 6, low quality 12.

No outside radiographs were given (--extra); all 20 come from the held-out test split.
