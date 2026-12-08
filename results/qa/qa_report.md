# Dataset quality report

| | Count |
| --- | --- |
| Images reviewed | 598 |
| Images valid (no findings) | 314 |
| Images flagged for manual review | 284 (46 with errors, 238 with warnings only) |
| Tooth annotations | 15318 |
| Valid annotations | 15258 |
| Invalid annotations (an error on the tooth or its image) | 60 |
| Findings (all rules) | 1715 |

## Most common findings

| Rule | Severity | Findings | Images | Meaning |
| --- | --- | --- | --- | --- |
| `MASK_POLY_DISAGREE` | warning | 571 | 68 | the machine mask and the polygon for this tooth disagree (IoU < 0.8) |
| `POLY_INCOMPLETE` | warning | 378 | 142 | outline looks incomplete (< 8 vertices, or one edge > 35% of the perimeter) |
| `TOOTH_REPEATED` | warning | 293 | 64 | two different teeth share one tooth number (typically a primary tooth and the permanent tooth developing under it, in a child's scan) |
| `SIZE_SMALL` | warning | 208 | 110 | tooth area unusually small for its type (robust z < -3.5) |
| `SHAPE_IRREGULAR` | warning | 94 | 65 | outline unusually irregular: solidity < 0.8 and robust z < -3.5 for its type, or split into several pieces |
| `MASK_OVERLAP` | warning | 68 | 53 | two different teeth overlap by more than 25% of the smaller |
| `POLY_INVALID` | error | 47 | 41 | polygon is self-intersecting or otherwise invalid |
| `TOO_MANY_TEETH` | warning | 30 | 30 | more than 32 tooth objects (typically mixed dentition: primary teeth and their permanent successors) |
| `DUP_SCAN` | warning | 9 | 9 | same radiograph exported twice with different contrast (same burned-in text) |
| `LABEL_ORDER` | warning | 6 | 6 | tooth numbers are out of left-right order along the arch (possible swap) |
| `POLY_ZERO_AREA` | error | 5 | 5 | polygon encloses no area |
| `ANN_EMPTY` | warning | 3 | 3 | annotation file has no tooth objects |
| `DIM_UNUSUAL` | warning | 2 | 1 | image size is unusual for this dataset |
| `MASK_DUPLICATE` | error | 1 | 1 | two objects are the same mask (IoU >= 0.9) |

## Annotations by tooth category

| Tooth type | Teeth in type | Annotations | Per image |
| --- | --- | --- | --- |
| incisor | 8 | 4378 | 7.3 |
| canine | 4 | 2249 | 3.8 |
| premolar | 8 | 3947 | 6.6 |
| molar (1st/2nd) | 8 | 3451 | 5.8 |
| third molar | 4 | 1293 | 2.2 |

Per tooth number: 1: 332, 2: 487, 3: 448, 4: 448, 5: 452, 6: 535, 7: 508, 8: 518, 9: 519, 10: 511, 11: 536, 12: 465, 13: 442, 14: 446, 15: 503, 16: 321, 17: 323, 18: 420, 19: 361, 20: 515, 21: 548, 22: 588, 23: 584, 24: 575, 25: 581, 26: 582, 27: 590, 28: 559, 29: 518, 30: 358, 31: 428, 32: 317

## Image sizes

2041x1024 (510), 2043x1024 (25), 1852x1024 (22), 2038x1024 (20), 1850x1024 (19), 1394x1024 (1), 2045x1024 (1)

## Converted YOLO dataset

595 image/label pairs checked, 3 findings (ANN_EMPTY 3).

## Images flagged first for review

| Image | Status | Errors | Warnings | Rules |
| --- | --- | --- | --- | --- |
| 447.jpg | invalid | 3 | 0 | POLY_INVALID |
| 420.jpg | invalid | 2 | 5 | MASK_POLY_DISAGREE;POLY_INCOMPLETE;POLY_INVALID;SIZE_SMALL;TOOTH_REPEATED |
| 434.jpg | invalid | 2 | 4 | MASK_POLY_DISAGREE;POLY_INCOMPLETE;POLY_INVALID;POLY_ZERO_AREA;SIZE_SMALL;TOOTH_REPEATED |
| 427.jpg | invalid | 2 | 2 | POLY_INCOMPLETE;POLY_INVALID;SHAPE_IRREGULAR |
| 428.jpg | invalid | 2 | 1 | POLY_INVALID;SHAPE_IRREGULAR |
| 42.jpg | invalid | 2 | 0 | POLY_INVALID |
| 285.jpg | invalid | 1 | 39 | DIM_UNUSUAL;MASK_POLY_DISAGREE;POLY_INCOMPLETE;POLY_INVALID;SHAPE_IRREGULAR;SIZE_SMALL;TOOTH_REPEATED;TOO_MANY_TEETH |
| 453.jpg | invalid | 1 | 38 | MASK_POLY_DISAGREE;POLY_INVALID;SHAPE_IRREGULAR;SIZE_SMALL;TOOTH_REPEATED;TOO_MANY_TEETH |
| 368.jpg | invalid | 1 | 32 | LABEL_ORDER;MASK_POLY_DISAGREE;POLY_INCOMPLETE;POLY_INVALID;SHAPE_IRREGULAR;SIZE_SMALL;TOOTH_REPEATED;TOO_MANY_TEETH |
| 17.jpg | invalid | 1 | 24 | MASK_OVERLAP;MASK_POLY_DISAGREE;POLY_INCOMPLETE;POLY_INVALID;SIZE_SMALL;TOOTH_REPEATED;TOO_MANY_TEETH |
| 367.jpg | invalid | 1 | 10 | LABEL_ORDER;MASK_POLY_DISAGREE;POLY_INCOMPLETE;POLY_ZERO_AREA;SIZE_SMALL;TOOTH_REPEATED |
| 162.jpg | invalid | 1 | 7 | MASK_POLY_DISAGREE;POLY_INCOMPLETE;POLY_INVALID;SHAPE_IRREGULAR;SIZE_SMALL |
| 142.jpg | invalid | 1 | 6 | POLY_INCOMPLETE;POLY_INVALID |
| 402.jpg | invalid | 1 | 5 | MASK_OVERLAP;MASK_POLY_DISAGREE;POLY_INCOMPLETE;POLY_INVALID;SIZE_SMALL;TOOTH_REPEATED |
| 23.jpg | invalid | 1 | 4 | MASK_OVERLAP;MASK_POLY_DISAGREE;POLY_INCOMPLETE;POLY_INVALID;SIZE_SMALL |

Review: open `review.html` (overlays, findings, a decision per image, CSV export) or fill in `review.csv`. All findings are in `issues.csv`; the rules and thresholds are in `docs/ANNOTATION_QA.md`.
