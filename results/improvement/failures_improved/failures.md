## Failure taxonomy: 20 worst test images (seed 0, conf 0.5, NMS IoU 0.7)

| Failure type | Teeth (worst 20) | Images affected (worst 20) | Teeth (all 88 test) |
| --- | --- | --- | --- |
| wrong number (neighbour) | 58 | 18 | 103 |
| missed | 43 | 15 | 70 |
| poor boundary | 14 | 5 | 17 |
| merged neighbours | 6 | 3 | 9 |
| wrong number (other) | 2 | 1 | 2 |
| other: false positive (bone / sinus / background) | 1 | 1 | 4 |
| edge clipping | 0 | 0 | 0 |
| metallic / restoration | 0 | 0 | 0 |
| wrong number (mirror) | 0 | 0 | 0 |

Metal and edge flags are heuristics: confirm in gallery_worst20.jpg and note corrections in failures_worst20.csv (manual_notes).

## Estimated mAP impact of the top two failure types

| Failure type | Images removed | mAP@50:95 all test | mAP@50:95 without them | Gain | Share of total mAP loss |
| --- | --- | --- | --- | --- | --- |
| wrong number (neighbour) | 19 of 88 | 0.616 | 0.634 | +0.018 ± 0.001 | 5% |
| missed | 9 of 88 | 0.616 | 0.625 | +0.009 ± 0.001 | 2% |

Gain = mAP without those images minus mAP on all test images (mean ± SD over seeds); share = gain / (1 - mAP). Rough: removing an image also removes its correctly segmented teeth.
