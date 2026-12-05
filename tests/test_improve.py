"""Helpers behind the model-improvement analysis: segquality.py, degrade.py, unseen.py."""
import json

import numpy as np
import pytest

from src.degrade import CROPS, VARIANTS, clip_labels, crop_image, rescale
from src.segquality import boundary_iou, crown_root_regions, pick_visuals, region_iou, verdict
from src.unseen import assert_unseen, select, tag_images


def tooth(y0=20, y1=120, x0=40, x1=70, shape=(160, 120)):
    m = np.zeros(shape, bool)
    m[y0:y1, x0:x1] = True
    return m


def test_crown_is_the_occlusal_end():
    g = tooth()
    crown_up, root_up = crown_root_regions(g, upper=True)      # upper tooth: crown at the bottom
    crown_lo, root_lo = crown_root_regions(g, upper=False)     # lower tooth: crown at the top
    assert crown_up[119, 50] and not crown_up[20, 50] and root_up[20, 50]
    assert crown_lo[20, 50] and not crown_lo[119, 50] and root_lo[119, 50]
    assert abs((g & crown_up).sum() / g.sum() - 0.4) < 0.02
    assert not (crown_up & root_up).any()


def test_region_and_boundary_iou():
    g = tooth()
    crown, root = crown_root_regions(g, upper=False)
    assert region_iou(g, g, crown) == 1.0 and boundary_iou(g, g) == 1.0
    short = tooth(y0=20, y1=90)              # prediction misses the root tip only
    assert region_iou(g, short, crown) == 1.0
    assert region_iou(g, short, root) < 0.6
    shifted = np.roll(g, 3, axis=1)          # 3 px off: area IoU still high, outline much lower
    area_iou = (g & shifted).sum() / (g | shifted).sum()
    assert boundary_iou(g, shifted) < area_iou
    assert np.isnan(boundary_iou(np.zeros_like(g), np.zeros_like(g)))


def test_pick_visuals_hardest_then_spread():
    scores = {f"{i}.jpg": i / 100 for i in range(40)}
    picks = pick_visuals(scores, 10)
    assert len(picks) == 10 == len(set(picks))
    assert picks[:5] == ["0.jpg", "1.jpg", "2.jpg", "3.jpg", "4.jpg"]
    assert "39.jpg" in picks and pick_visuals(scores, 10) == picks


def test_verdict_uses_seed_noise():
    base = {0: 0.80, 1: 0.81, 2: 0.79}
    assert verdict(base, {0: 0.805, 1: 0.80, 2: 0.81}, True).startswith("unchanged")
    assert verdict(base, {0: 0.86, 1: 0.87, 2: 0.85}, True) == "improved"
    assert verdict(base, {0: 0.86, 1: 0.87, 2: 0.85}, False) == "worse"


def test_clip_labels_to_crop():
    # tooth straddling the right crop edge (x 0.7-0.9), and one entirely in the cut-off part
    text = "3 0.7 0.2 0.9 0.2 0.9 0.6 0.7 0.6\n5 0.85 0.7 0.95 0.7 0.95 0.9 0.85 0.9"
    out = clip_labels(text, CROPS["clipped right 20%"]).splitlines()
    assert len(out) == 1 and out[0].startswith("3 ")
    xy = np.array(out[0].split()[1:], float).reshape(-1, 2)
    assert xy[:, 0].max() == pytest.approx(1.0) and xy[:, 0].min() == pytest.approx(0.7 / 0.8)
    assert xy[:, 1].min() == pytest.approx(0.2)


def test_resolution_and_crop_variants_keep_shapes():
    im = np.random.default_rng(0).integers(0, 255, (320, 640, 3)).astype(np.uint8)
    assert rescale(im, 0.25).shape == im.shape
    assert crop_image(im, CROPS["clipped bottom 15%"]).shape == (272, 640, 3)
    assert {"resolution 50%", "clipped right 20%", "noise sigma 10"} <= set(VARIANTS)


def feats(n=40):
    rng = np.random.default_rng(0)
    return [{"image": f"{i}.jpg", "bright": float(rng.uniform(0, 0.01)), "contact": float(rng.uniform(0, 0.3)),
             "sharpness": float(rng.uniform(50, 500)), "contrast": float(rng.uniform(20, 60)), "n_teeth": 28}
            for i in range(n)]


def test_selection_covers_each_tag_and_is_deterministic():
    f = tag_images(feats())
    chosen = select(f, 20)
    assert len(chosen) == 20 == len({c["image"] for c in chosen})
    reasons = [c["reason"] for c in chosen]
    for t in ("restorations", "overlap", "low quality"):
        assert 1 <= reasons.count(t) <= 5
    assert [c["image"] for c in select(tag_images(feats()), 20)] == [c["image"] for c in chosen]


def test_unseen_check_refuses_train_or_val_images(tmp_path):
    s = tmp_path / "splits.json"
    s.write_text(json.dumps({"train": ["1.jpg"], "val": ["2.jpg"], "test": ["3.jpg"]}))
    assert "none of the 1 images" in assert_unseen(["3.jpg"], s)
    with pytest.raises(SystemExit):
        assert_unseen(["3.jpg", "2.jpg"], s)
