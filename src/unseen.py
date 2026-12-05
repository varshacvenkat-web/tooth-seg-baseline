"""Unseen-image validation: 20 held-out radiographs with challenging cases, vs the validation set.

1. Selection, frozen BEFORE any model runs (selection.json): images come from the test split,
   which was never used for training, checkpoint selection or threshold tuning (the sweep and
   all locked settings use val only). The script refuses any image listed in train or val.
   Each test image is tagged from its pixels and ground truth only (no model):
     restorations  crowns, implants, fillings: share of bright metal pixels (>= 240 grey,
                   burned-in text strip excluded) in the top quarter of the test split
     overlap       crowded / overlapping teeth: contact length between neighbouring true teeth
                   relative to their outlines, top quarter
     low quality   blur (variance of the Laplacian) or low contrast (grey-level SD), bottom quarter
   Up to 5 images per tag (strongest first), then random typical images up to 20 (seed 0).
2. Each model (all seeds) is scored on the 20 images and on the full validation split, with
   the same locked settings: mask mAP@50 and @50:95 (Ultralytics, conf 0.001), precision,
   recall and F1 at the locked confidence, mean per-image mask IoU; also per tag.
3. --extra DIR: radiographs from outside the dataset (no labels). Predicted with the first seed
   of each model: teeth found and warnings only (no accuracy without ground truth).

Example:
    python src/unseen.py --data data/teeth_yolo/data.yaml --data-root data/teeth_yolo --out results/improvement/unseen \
        --runs baseline=runs/baseline_s0/weights/best.pt improved=runs/improved_s0/weights/best.pt
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analyze import locked  # noqa: E402
from src.common import VAL_CONF, letterbox, load_image, read_names, seed_of, subset_yaml, train_imgsz  # noqa: E402
from src.evaluate import evaluate  # noqa: E402
from src.imgeval import counts, gt_in_frame, label_for, run_image, split_images  # noqa: E402

TAGS = ("restorations", "overlap", "low quality")


def image_features(img_path, names):
    """Model-free difficulty features from the image and its ground truth (640 frame)."""
    lb, meta = letterbox(load_image(img_path))
    (h, w), (top, left) = meta["resized_hw"], meta["pad_tl"]
    gray = cv2.cvtColor(lb, cv2.COLOR_BGR2GRAY)[top:top + h, left:left + w]
    body = gray[: int(0.93 * h)]                              # without the burned-in text strip
    bright = float((body >= 240).mean())
    sharp = float(cv2.Laplacian(body, cv2.CV_64F).var())
    contrast = float(body.std())
    gm, _ = gt_in_frame(label_for(img_path), names, meta)
    contact, perim = 0, 0
    if len(gm):
        k = np.ones((5, 5), np.uint8)
        dil = np.stack([cv2.dilate(m.astype(np.uint8), k) for m in gm]).astype(bool)
        for i in range(len(gm)):
            cs, _ = cv2.findContours(gm[i].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            perim += sum(len(c) for c in cs)
            others = np.delete(gm, i, axis=0).any(0) if len(gm) > 1 else np.zeros_like(gm[i])
            contact += int((dil[i] & others & ~gm[i]).sum())
    return {"image": Path(img_path).name, "bright": bright, "sharpness": sharp, "contrast": contrast,
            "contact": contact / perim if perim else 0.0, "n_teeth": int(len(gm))}


def tag_images(feats):
    """Quartile tags over the whole test split."""
    def q(key, p):
        return float(np.percentile([f[key] for f in feats], p))
    b75, c75, s25, k25 = q("bright", 75), q("contact", 75), q("sharpness", 25), q("contrast", 25)
    for f in feats:
        f["tags"] = [t for t, hit in (("restorations", f["bright"] >= b75 and f["bright"] > 0.0005),
                                      ("overlap", f["contact"] >= c75),
                                      ("low quality", f["sharpness"] <= s25 or f["contrast"] <= k25)) if hit]
    return feats


def select(feats, n=20, per_tag=5, seed=0):
    """Round-robin over tags (strongest first), then random typical images."""
    strength = {"restorations": lambda f: -f["bright"], "overlap": lambda f: -f["contact"],
                "low quality": lambda f: min(f["sharpness"] / max(np.median([g["sharpness"] for g in feats]), 1e-9),
                                             f["contrast"] / max(np.median([g["contrast"] for g in feats]), 1e-9))}
    queues = {t: sorted([f for f in feats if t in f["tags"]], key=lambda f: (strength[t](f), f["image"])) for t in TAGS}
    chosen, used = [], set()
    taken = defaultdict(int)
    while len(chosen) < n and any(taken[t] < per_tag and queues[t] for t in TAGS):
        for t in TAGS:
            while queues[t] and queues[t][0]["image"] in used:
                queues[t].pop(0)
            if taken[t] < per_tag and queues[t] and len(chosen) < n:
                f = queues[t].pop(0)
                chosen.append(dict(f, reason=t))
                used.add(f["image"])
                taken[t] += 1
    rest = sorted(f["image"] for f in feats if f["image"] not in used)
    random.Random(seed).shuffle(rest)
    by = {f["image"]: f for f in feats}
    for name in rest[: max(n - len(chosen), 0)]:
        chosen.append(dict(by[name], reason="typical"))
    return chosen


def assert_unseen(names, splits_json):
    if not splits_json or not Path(splits_json).exists():
        return "splits.json not found: the check used the test folder only"
    s = json.loads(Path(splits_json).read_text())
    seen = set(s.get("train", [])) | set(s.get("val", []))
    leak = sorted(set(names) & seen)
    if leak:
        sys.exit(f"Refusing: {leak} are in train/val (splits.json)")
    return f"none of the {len(names)} images is in train ({len(s.get('train', []))}) or val ({len(s.get('val', []))}) in {splits_json}"


def score(model, imgs, names, conf, iou, imgsz):
    res = [run_image(model, p, label_for(p), names, conf, iou, imgsz) for p in imgs]
    c, _, _ = counts(res)
    return res, {"P": c["precision"], "R": c["recall"], "F1": c["f1"], "IoU": float(np.mean([r["score"] for r in res]))}


def ms(v):
    v = [x for x in v if x == x]
    return "—" if not v else f"{st.mean(v):.3f} ± {st.stdev(v):.3f}" if len(v) > 1 else f"{v[0]:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="GROUP=best.pt, one per seed")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--splits", default="splits.json")
    ap.add_argument("--extra", help="Folder of radiographs from outside the dataset (no labels)")
    ap.add_argument("--out", default="results/improvement/unseen")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = read_names(args.data)
    conf, iou = locked()
    test = split_images(args.data_root, "test")

    # ---- 1. selection, frozen before any model is loaded
    feats = tag_images([image_features(p, names) for p in test])
    chosen = select(feats, args.n)
    sel_names = [c["image"] for c in chosen]
    check = assert_unseen(sel_names, args.splits)
    digest = hashlib.sha256("\n".join(sel_names).encode()).hexdigest()[:12]
    (out / "selection.json").write_text(json.dumps(
        {"rule": "test split only; tags from pixels and ground truth only, chosen before any model ran",
         "unseen_check": check, "sha256_12": digest, "images": chosen}, indent=1))
    print(f"selected {len(chosen)} images ({digest}): {check}")
    by_name = {p.name: p for p in test}
    imgs = [by_name[n] for n in sel_names]

    # ---- 2. score every run on the 20 and on val
    from ultralytics import YOLO
    runs = [s.split("=", 1) if "=" in s else ("baseline", s) for s in args.runs]
    groups = list(dict.fromkeys(g for g, _ in runs))
    val_imgs = split_images(args.data_root, "val")
    sub_yaml = subset_yaml(args.data, imgs, out / "_subset" / "unseen20.yaml")
    table = defaultdict(lambda: defaultdict(list))    # (group, set) -> metric -> per-seed values
    per_image = []
    for g, w in runs:
        model, imgsz, seed = YOLO(w), train_imgsz(w), seed_of(w)
        m_sub = evaluate(w, sub_yaml, "test", VAL_CONF, iou)
        m_val = evaluate(w, args.data, "val", VAL_CONF, iou)
        res, s_sub = score(model, imgs, names, conf, iou, imgsz)
        _, s_val = score(model, val_imgs, names, conf, iou, imgsz)
        for key, m, s in ((f"unseen {len(imgs)}", m_sub, s_sub), ("validation", m_val, s_val)):
            table[(g, key)]["mAP50"].append(float(m.seg.map50))
            table[(g, key)]["mAP50-95"].append(float(m.seg.map))
            for k, v in s.items():
                table[(g, key)][k].append(v)
        for t in TAGS + ("typical",):
            sub = [r for r, c in zip(res, chosen) if (t in c["tags"]) or (t == "typical" and not c["tags"])]
            if sub:
                c_, _, _ = counts(sub)
                table[(g, f"  tag: {t} ({len(sub)})")]["P"].append(c_["precision"])
                table[(g, f"  tag: {t} ({len(sub)})")]["R"].append(c_["recall"])
                table[(g, f"  tag: {t} ({len(sub)})")]["F1"].append(c_["f1"])
                table[(g, f"  tag: {t} ({len(sub)})")]["IoU"].append(float(np.mean([r["score"] for r in sub])))
        for r, c in zip(res, chosen):
            cc, _, _ = counts([r])
            per_image.append({"group": g, "seed": seed, "image": r["image"], "reason": c["reason"],
                              "tags": "+".join(c["tags"]), "mean_iou": round(r["score"], 4),
                              "precision": round(cc["precision"], 4), "recall": round(cc["recall"], 4)})
        print(g, seed, "unseen", s_sub, "val", s_val)
    with (out / "per_image.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(per_image[0]))
        wr.writeheader()
        wr.writerows(per_image)

    keys = ["mAP50", "mAP50-95", "P", "R", "F1", "IoU"]
    L = [f"## Unseen-image validation ({len(imgs)} test images vs the validation split)", "",
         f"Selection frozen before any model ran (sha256 {digest}); {check}. Locked conf {conf}, NMS IoU {iou}; "
         "mAP at conf 0.001. P / R / F1 at the locked confidence; IoU = mean per-image mask IoU. Mean ± SD over seeds.", "",
         "| Model | Images | " + " | ".join(keys) + " |", "| --- | --- | " + " | ".join("---" for _ in keys) + " |"]
    for g in groups:
        for (gg, key), d in table.items():
            if gg == g:
                L.append(f"| {g} | {key} | " + " | ".join(ms(d.get(k, [])) for k in keys) + " |")
    for g in groups:
        u, v = table[(g, f"unseen {len(imgs)}")], table[(g, "validation")]
        gap = st.mean(u["mAP50-95"]) - st.mean(v["mAP50-95"])
        L.append(f"\n{g}: mAP@50:95 on the {len(imgs)} unseen images is {gap:+.3f} vs validation "
                 f"({'lower' if gap < 0 else 'not lower'}; the selection over-represents hard cases on purpose).")
    tag_counts = {t: sum(t in c["tags"] for c in chosen) for t in TAGS}
    L += ["", "Selected: " + ", ".join(f"{c['image']} ({c['reason']})" for c in chosen) + ".",
          "Tag counts among the selection (an image can have several): " + ", ".join(f"{t} {n}" for t, n in tag_counts.items()) + "."]

    # ---- 3. optional outside radiographs
    if args.extra and Path(args.extra).exists():
        from predict import list_images, overlay, predict_file
        ext = list_images(Path(args.extra))
        L += ["", f"### Outside radiographs ({len(ext)} in {args.extra}, no labels)", "",
              "| Model | Image | Teeth found | Warnings |", "| --- | --- | --- | --- |"]
        (out / "extra").mkdir(exist_ok=True)
        for g in groups:
            w = next(w for gg, w in runs if gg == g)
            model = YOLO(w)
            for p in ext:
                try:
                    r, img, _, _ = predict_file(model, p, imgsz=train_imgsz(w), conf_thresh=conf, iou=iou)
                    cv2.imwrite(str(out / "extra" / f"{g}_{p.stem}.jpg"), overlay(img, r["teeth"]))
                    L.append(f"| {g} | {p.name} | {r['num_teeth']} | {'; '.join(r['warnings']) or '—'} |")
                except (FileNotFoundError, ValueError) as e:
                    L.append(f"| {g} | {p.name} | error | {e} |")
    else:
        L += ["", f"No outside radiographs were given (--extra); all {len(imgs)} come from the held-out test split."]
    (out / "unseen.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
