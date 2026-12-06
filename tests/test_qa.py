"""Dataset QA rules (src/qa_rules.py) and the end-to-end QA run (src/dataset_qa.py)."""
import base64
import csv
import json
import sys
import zlib
from pathlib import Path

import cv2
import numpy as np
import pytest

from src import qa_rules as R

ROOT = Path(__file__).resolve().parents[1]


def codes(issues):
    return {i["code"] for i in issues}


def poly_obj(pts, label="8", geometry="polygon"):
    return {"title": label, "tooth": int(label) if label.isdigit() else 0, "label": label,
            "polys": [np.asarray(pts, float)], "holes": [], "geometry": geometry}


def ellipse(cx, cy, ax=20, ay=60):
    return cv2.ellipse2Poly((cx, cy), (ax, ay), 0, 0, 360, 10).astype(float)


# ---------------------------------------------------------------- polygons
def test_good_polygon_has_no_issues():
    assert R.polygon_issues(poly_obj(ellipse(100, 100)), 400, 300, "a") == []


def test_self_intersecting_polygon_is_invalid():
    bowtie = [[0, 0], [50, 50], [50, 0], [0, 50], [10, 70], [-0.5, 40], [5, 20], [2, 5], [1, 1]]
    assert "POLY_INVALID" in codes(R.polygon_issues(poly_obj(bowtie), 400, 300, "a"))


def test_vertices_outside_image():
    p = ellipse(100, 100)
    p[0] = [-30, 50]
    assert "POLY_OUTSIDE" in codes(R.polygon_issues(poly_obj(p), 400, 300, "a"))
    p = ellipse(395, 100)   # extends ~15 px past the right edge
    assert "POLY_OUTSIDE" in codes(R.polygon_issues(poly_obj(p), 400, 300, "a"))


def test_too_few_points_and_zero_area():
    assert "POLY_TOO_FEW" in codes(R.polygon_issues(poly_obj([[0, 0], [5, 5]]), 400, 300, "a"))
    assert "POLY_ZERO_AREA" in codes(R.polygon_issues(poly_obj([[0, 0], [5, 5], [10, 10]]), 400, 300, "a"))


def test_crude_outline_is_incomplete():
    square = [[10, 10], [60, 10], [60, 60], [10, 60]]
    assert "POLY_INCOMPLETE" in codes(R.polygon_issues(poly_obj(square), 400, 300, "a"))
    half = ellipse(100, 100, 60, 20)[: 20]   # half an outline closed by a long chord
    assert "POLY_INCOMPLETE" in codes(R.polygon_issues(poly_obj(half), 400, 300, "a"))


# ---------------------------------------------------------------- parsing
def test_parse_supervisely_polygon_and_errors():
    d = {"size": {"height": 300, "width": 400},
         "objects": [{"classTitle": "8", "geometryType": "polygon", "points": {"exterior": ellipse(50, 50).tolist(), "interior": []}},
                     {"classTitle": "tooth?", "geometryType": "polygon", "points": {"exterior": ellipse(150, 50).tolist()}},
                     {"classTitle": "9", "geometryType": "point", "points": {"exterior": [[1, 1]]}}]}
    size, objs, iss = R.parse_supervisely(json.dumps(d), "a")
    assert size == (300, 400) and len(objs) == 2
    assert {"CLASS_UNKNOWN", "GEOM_UNSUPPORTED"} <= codes(iss)
    assert codes(R.parse_supervisely("{not json", "a")[2]) == {"ANN_FORMAT"}
    assert "ANN_FORMAT" in codes(R.parse_supervisely(json.dumps({"objects": []}), "a")[2])   # no size


def test_parse_supervisely_bitmap():
    m = np.zeros((40, 30), np.uint8)
    cv2.circle(m, (15, 20), 10, 255, -1)
    data = base64.b64encode(zlib.compress(cv2.imencode(".png", m)[1].tobytes())).decode()
    d = {"size": {"height": 300, "width": 400},
         "objects": [{"classTitle": "3", "geometryType": "bitmap", "bitmap": {"data": data, "origin": [100, 50]}}]}
    _, objs, iss = R.parse_supervisely(json.dumps(d), "a")
    assert not iss
    p = objs[0]["polys"][0]
    assert p[:, 0].min() >= 100 and p[:, 1].min() >= 50   # origin applied


def test_parse_yolo_format_errors():
    names = {0: "1", 1: "2"}
    text = "0 0.1 0.1 0.2 0.1 0.2 0.2\n5 0.1 0.1 0.2 0.1 0.2 0.2\n1 0.1 0.1 0.2\n1 0.1 0.1 1.5 0.1 0.2 0.2\nx y\n"
    objs, iss = R.parse_yolo(text, 2, names, 100, 100, "a")
    assert len(objs) == 1
    assert [i["code"] for i in iss] == ["YOLO_FORMAT"] * 4


# ---------------------------------------------------------------- pairs and labelling
def masks_for(objs, h=300, w=400):
    return [R.rasterize_obj(o, h, w) for o in objs]


def test_repeated_duplicate_and_overlapping_teeth():
    a = poly_obj(ellipse(100, 100), "8")
    b = poly_obj(ellipse(100, 100), "8")
    assert {"TOOTH_REPEATED", "MASK_DUPLICATE"} <= codes(R.pair_issues([a, b], masks_for([a, b]), "a"))
    c = poly_obj(ellipse(115, 100), "9")     # overlaps 8 by a lot
    assert "MASK_OVERLAP" in codes(R.pair_issues([a, c], masks_for([a, c]), "a"))
    d = poly_obj(ellipse(200, 100), "9")     # touches nothing
    assert R.pair_issues([a, d], masks_for([a, d]), "a") == []


def arch(swap=None, upper_below=None):
    """Teeth laid out like a panoramic image: upper 1->16 left to right, lower 17->32 right to left."""
    stats = []
    for t in range(1, 33):
        x = 30 + (t - 1) * 50 if t <= 16 else 30 + (32 - t) * 50
        y = 100 if t <= 16 else 300
        stats.append({"tooth": t, "cx": float(x), "cy": float(y), "width": 40.0})
    if swap:
        a, b = (next(s for s in stats if s["tooth"] == t) for t in swap)
        a["tooth"], b["tooth"] = b["tooth"], a["tooth"]
    if upper_below:
        next(s for s in stats if s["tooth"] == upper_below)["cy"] = 320.0
    return stats


def test_correct_numbering_has_no_order_issues():
    assert R.order_issues(arch(), "a") == []


def test_swapped_and_wrong_jaw_labels():
    assert "LABEL_ORDER" in codes(R.order_issues(arch(swap=(3, 12)), "a"))
    assert "LABEL_ORDER" in codes(R.order_issues(arch(swap=(20, 27)), "a"))
    assert "LABEL_JAW" in codes(R.order_issues(arch(upper_below=5), "a"))


def test_curved_arch_is_not_a_jaw_error():
    """Back molars curve upward in a panoramic: lower 17/32 can sit above the global midline."""
    stats = arch()
    for s in stats:
        back = min(abs(s["cx"] - 30), abs(s["cx"] - 780))
        s["cy"] -= max(0.0, 150 - back) * 0.9        # both jaws rise towards the ends
    assert R.order_issues(stats, "a") == []


def test_size_outliers_per_tooth_type():
    rng = np.random.default_rng(0)
    rows = [{"image": f"{i}.jpg", "tooth": 8, "label": "8", "area_frac": float(0.01 * rng.uniform(0.9, 1.1)),
             "solidity": float(rng.uniform(0.9, 0.95)), "pieces": 1} for i in range(30)]
    rows.append({"image": "small.jpg", "tooth": 8, "label": "8", "area_frac": 0.0005, "solidity": 0.92, "pieces": 1})
    rows.append({"image": "split.jpg", "tooth": 8, "label": "8", "area_frac": 0.01, "solidity": 0.92, "pieces": 2})
    got = {(i["image"], i["code"]) for i in R.outlier_issues(rows)}
    assert ("small.jpg", "SIZE_SMALL") in got and ("split.jpg", "SHAPE_IRREGULAR") in got
    assert not any(img.endswith(".jpg") and img[0].isdigit() for img, _ in got)


def test_corrupted_image_detected(tmp_path):
    p = tmp_path / "bad.jpg"
    p.write_bytes(b"\xff\xd8 not an image")
    img, _, iss = R.check_image(p, "bad.jpg")
    assert img is None and codes(iss) == {"IMG_CORRUPT"}


def test_near_duplicate_scans_found():
    rng = np.random.default_rng(1)
    base = cv2.GaussianBlur(rng.integers(0, 255, (200, 400)).astype(np.uint8), (0, 0), 3)
    other = cv2.GaussianBlur(rng.integers(0, 255, (200, 400)).astype(np.uint8), (0, 0), 3)
    brighter = np.clip(base.astype(float) * 1.3 + 10, 0, 255).astype(np.uint8)   # re-export, new contrast
    pairs = R.near_duplicate_pairs(["a", "b", "c"], [R.fingerprint(x) for x in (base, other, brighter)])
    assert [(a, b) for a, b, *_ in pairs] == [("a", "c")]


def test_every_rule_is_documented():
    doc = (ROOT / "docs" / "ANNOTATION_QA.md").read_text()
    missing = [c for c in R.RULES if f"`{c}`" not in doc]
    assert not missing, f"rules missing from docs/ANNOTATION_QA.md: {missing}"


# ---------------------------------------------------------------- end to end
@pytest.fixture(scope="module")
def fake(tmp_path_factory):
    sys.path.insert(0, str(ROOT / "scripts"))
    import make_fake_kaggle as mk
    root = tmp_path_factory.mktemp("qa")
    mk.main(root / "clean", 24)
    mk.main(root / "defects", 24, "defects")
    return root, mk.PLANTED


def test_qa_finds_every_planted_defect(fake):
    from src.dataset_qa import run
    root, planted = fake
    out = root / "out_defects"
    s = run(root / "defects", out)
    got = {}
    for r in csv.DictReader((out / "issues.csv").open()):
        got.setdefault(r["image"], set()).add(r["code"])
    missed = {img: code for img, code in planted.items() if code not in got.get(img, set())}
    assert not missed, f"planted defects not detected: {missed}"
    assert s["images_invalid"] >= 7
    for f in ("qa_report.md", "qa_summary.json", "review.csv", "review.html", "gallery_flagged.jpg", "objects.csv"):
        assert (out / f).exists(), f
    review = list(csv.DictReader((out / "review.csv").open()))
    assert {"reviewer_decision", "reviewer_notes"} <= set(review[0])


def test_clean_dataset_has_no_errors(fake):
    from src.dataset_qa import run
    root, _ = fake
    s = run(root / "clean", root / "out_clean")
    assert s["images_invalid"] == 0
    assert s["annotations_invalid"] == 0
    assert s["annotations_total"] > 24 * 20
