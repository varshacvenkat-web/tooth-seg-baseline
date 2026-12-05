"""Segmentation quality and instance separation: baseline vs improved model, tooth by tooth.

For every true tooth on the test split (each run at the locked confidence / NMS IoU):
  detected        a prediction with the same number and mask IoU >= 0.5 (true positive)
  crown IoU       mask IoU inside the crown region of the tooth
  root IoU        mask IoU inside the root region
  boundary IoU    IoU of the two outlines' inner bands (Cheng et al., 2021), band width 3 px at 640
  merged          one prediction covers >= 30% of this tooth and >= 30% of a neighbour
  missed, wrong number, poor boundary: the failure categories of src/imgeval.py
Crown / root, as a proxy without anatomical labels: the occlusal 40% of the true tooth's height
(the bottom of an upper tooth, the top of a lower tooth) is the crown, the rest the root.
Crown, root and boundary IoU are measured on detected teeth only, so they describe outline
quality separately from detection (missed and wrongly numbered teeth have their own rows).

Problems count as improved / worse when the mean change over seeds exceeds twice the baseline's
seed-to-seed SD (and 0.005); otherwise unchanged.

Writes to --out: seg_quality.md, seg_quality_by_tooth.csv, comparisons/NN_<image>.jpg (ground
truth | baseline | improved for --n-visuals test images: the 5 hardest for the baseline and 5
spread over the rest), comparisons_sheet.jpg.

Example:
    python src/segquality.py --data data/teeth_yolo/data.yaml --data-root data/teeth_yolo --out results/improvement/quality \
        --runs baseline=runs/baseline_s0/weights/best.pt improved=runs/improved_s0/weights/best.pt
"""
from __future__ import annotations

import argparse
import csv
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analyze import locked  # noqa: E402
from src.common import IMGSZ, TOOTH_TYPES, read_names, seed_of, tooth_type, train_imgsz  # noqa: E402
from src.imgeval import iou_matrix, label_for, run_image, split_images  # noqa: E402

CROWN_FRAC = 0.4
BAND_PX = 3            # boundary band width at a 640 px frame (scaled with the frame)


def crown_root_regions(gt_mask: np.ndarray, upper: bool, frac: float = CROWN_FRAC):
    """Split the frame into crown and root half-planes for one tooth (rows only)."""
    ys = np.nonzero(gt_mask.any(1))[0]
    rows = np.arange(gt_mask.shape[0])[:, None]
    if not len(ys):
        z = np.zeros_like(gt_mask, bool)
        return z, z
    y0, y1 = ys.min(), ys.max()
    L = y1 - y0 + 1
    if upper:   # upper jaw: crown points down
        crown = np.broadcast_to(rows >= y1 + 1 - frac * L, gt_mask.shape)
    else:       # lower jaw: crown points up
        crown = np.broadcast_to(rows < y0 + frac * L, gt_mask.shape)
    return crown, ~crown


def region_iou(g: np.ndarray, p: np.ndarray, region: np.ndarray) -> float:
    gi, pi = g & region, p & region
    u = (gi | pi).sum()
    return float((gi & pi).sum() / u) if u else float("nan")


def band(mask: np.ndarray, d: int) -> np.ndarray:
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1, 2 * d + 1))
    m = mask.astype(np.uint8)
    return (m - cv2.erode(m, k, borderType=cv2.BORDER_CONSTANT, borderValue=0)).astype(bool)


def boundary_iou(g: np.ndarray, p: np.ndarray, d: int = BAND_PX) -> float:
    bg, bp = band(g, d), band(p, d)
    u = (bg | bp).sum()
    return float((bg & bp).sum() / u) if u else float("nan")


def tooth_rows(r, group, seed, imgsz):
    """Per-true-tooth quality records for one image result from run_image."""
    gm, gn, pm, pn = r["gm"], r["gn"], r["pm"], r["pn"]
    G = iou_matrix(gm, pm)
    d = max(1, round(BAND_PX * imgsz / IMGSZ))
    out = []
    for i, n in enumerate(gn):
        rec = r["gt"][i]
        same = [j for j in range(len(pn)) if pn[j] == n]
        j = max(same, key=lambda j: G[i, j]) if same else None
        row = {"group": group, "seed": seed, "image": r["image"], "tooth": n, "type": tooth_type(n),
               "detected": rec["ok"], "category": rec["category"], "merged": rec["merged"],
               "iou": float(G[i, j]) if j is not None else 0.0,
               "crown_iou": float("nan"), "root_iou": float("nan"), "boundary_iou": float("nan")}
        if rec["ok"] and j is not None:
            crown, root = crown_root_regions(gm[i], upper=n <= 16)
            row["crown_iou"] = region_iou(gm[i], pm[j], crown)
            row["root_iou"] = region_iou(gm[i], pm[j], root)
            row["boundary_iou"] = boundary_iou(gm[i], pm[j], d)
        out.append(row)
    return out


PROBLEMS = [  # (label, column, aggregation, higher is better)
    ("Teeth detected (recall at the locked confidence)", "detected", "rate", True),
    ("Crown IoU (detected teeth)", "crown_iou", "mean", True),
    ("Root IoU (detected teeth)", "root_iou", "mean", True),
    ("Boundary IoU (detected teeth)", "boundary_iou", "mean", True),
    ("Merged with a neighbour", "merged", "rate", False),
    ("Missed", "category=missed", "rate", False),
    ("Wrong number (neighbour)", "category=wrong number (neighbour)", "rate", False),
    ("Poor boundary (overlaps, IoU < 0.5)", "category=poor boundary", "rate", False),
]


def value(rows, col, how):
    if col.startswith("category="):
        c = col.split("=", 1)[1]
        v = [r["category"] == c for r in rows]
    else:
        v = [r[col] for r in rows]
    v = [float(x) for x in v if not (isinstance(x, float) and np.isnan(x))]
    return float(np.mean(v)) if v else float("nan")


def per_seed(rows, col, how, types=None):
    by = defaultdict(list)
    for r in rows:
        if types is None or r["type"] in types:
            by[r["seed"]].append(r)
    return {s: value(rs, col, how) for s, rs in sorted(by.items())}


def ms(v):
    v = [x for x in v if not np.isnan(x)]
    if not v:
        return "—"
    return f"{st.mean(v):.3f} ± {st.stdev(v):.3f}" if len(v) > 1 else f"{v[0]:.3f}"


def verdict(base, new, higher_better):
    b, n = [x for x in base.values() if not np.isnan(x)], [x for x in new.values() if not np.isnan(x)]
    if not b or not n:
        return "—"
    delta = st.mean(n) - st.mean(b)
    thr = max(2 * (st.stdev(b) if len(b) > 1 else 0.0), 0.005)
    if abs(delta) <= thr:
        return "unchanged (within seed noise)"
    return "improved" if (delta > 0) == higher_better else "worse"


# ---------------------------------------------------------------- drawing
def color_for(n):
    hue = int((n * 37) % 180)
    c = cv2.cvtColor(np.uint8([[[hue, 200, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(x) for x in c)


def draw_teeth(lb, meta, masks, nums, title, width=640, bad=None):
    """Masks over the letterboxed X-ray, cropped to the image content and scaled to `width`."""
    img = lb.copy()
    fill = img.copy()
    for m, n in zip(masks, nums):
        fill[m] = color_for(n)
    img = cv2.addWeighted(fill, 0.45, img, 0.55, 0)
    for k, (m, n) in enumerate(zip(masks, nums)):
        cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        red = bad is not None and bad[k]
        cv2.drawContours(img, cs, -1, (0, 0, 255) if red else (255, 255, 255), 2 if red else 1)
        ys, xs = np.nonzero(m)
        if len(xs):
            cv2.putText(img, str(n), (int(xs.mean()) - 7, int(ys.mean()) + 4), cv2.FONT_HERSHEY_SIMPLEX,
                        0.38 * meta["imgsz"] / IMGSZ, (255, 255, 255), 1)
    (h, w), (top, left) = meta["resized_hw"], meta["pad_tl"]
    img = img[top:top + h, left:left + w]
    img = cv2.resize(img, (width, int(h * width / w)), interpolation=cv2.INTER_AREA)
    bar = np.full((26, width, 3), 30, np.uint8)
    cv2.putText(bar, title[:80], (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return np.vstack([bar, img])


def pick_visuals(scores: dict, n: int):
    """The hardest n//2 images, then the rest spread evenly over the score range (deterministic)."""
    order = sorted(scores, key=lambda k: (scores[k], k))
    hard = order[: n // 2]
    rest = order[n // 2:]
    k = n - len(hard)
    spread = [rest[round(i * (len(rest) - 1) / max(k - 1, 1))] for i in range(k)] if rest and k > 0 else []
    return list(dict.fromkeys(hard + spread))[:n]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="GROUP=best.pt, one per seed; groups: baseline, improved")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="results/improvement/quality")
    ap.add_argument("--n-visuals", type=int, default=10)
    args = ap.parse_args()

    from ultralytics import YOLO
    out = Path(args.out)
    (out / "comparisons").mkdir(parents=True, exist_ok=True)
    conf, iou = locked()
    names = read_names(args.data)
    images = split_images(args.data_root, args.split)
    runs = [s.split("=", 1) if "=" in s else ("baseline", s) for s in args.runs]
    groups = list(dict.fromkeys(g for g, _ in runs))
    rows, first_scores = [], {}
    first_run = {g: next(w for gg, w in runs if gg == g) for g in groups}
    for g, w in runs:
        model, seed, imgsz = YOLO(w), seed_of(w), train_imgsz(w)
        for p in images:
            r = run_image(model, p, label_for(p), names, conf, iou, imgsz)
            rows += tooth_rows(r, g, seed, imgsz)
            if g == groups[0] and w == first_run[g]:
                first_scores[r["image"]] = r["score"]
        print(f"{g} seed {seed}: {len(images)} images scored")

    with (out / "seg_quality_by_tooth.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    base_g = groups[0]
    L = [f"## Segmentation quality and instance separation ({args.split} split, conf {conf}, NMS IoU {iou})", "",
         "Mean ± SD over seeds. Crown = occlusal 40% of each true tooth's height, root = the rest "
         "(proxy without anatomical labels).", ""]
    hdr = "| Problem | " + " | ".join(groups) + (" | Change | Verdict |" if len(groups) > 1 else " |")
    sep = "| --- | " + " | ".join("---" for _ in groups) + (" | --- | --- |" if len(groups) > 1 else " |")
    L += ["### All teeth", "", hdr, sep]
    verdicts = {}
    for label, col, how, hb in PROBLEMS:
        vals = {g: per_seed([r for r in rows if r["group"] == g], col, how) for g in groups}
        cells = [ms(list(vals[g].values())) for g in groups]
        line = f"| {label} | " + " | ".join(cells)
        if len(groups) > 1:
            g2 = groups[-1]
            b = [x for x in vals[base_g].values() if not np.isnan(x)]
            n = [x for x in vals[g2].values() if not np.isnan(x)]
            delta = st.mean(n) - st.mean(b) if b and n else float("nan")
            verdicts[label] = verdict(vals[base_g], vals[g2], hb)
            line += f" | {'—' if np.isnan(delta) else f'{delta:+.3f}'} | {verdicts[label]} |"
        else:
            line += " |"
        L.append(line)
    L += ["", "### By tooth type (crown IoU / root IoU / boundary IoU / merged rate)", "",
          "| Tooth type | " + " | ".join(groups) + " |", "| --- | " + " | ".join("---" for _ in groups) + " |"]
    for t, members in TOOTH_TYPES.items():
        cells = []
        for g in groups:
            rs = [r for r in rows if r["group"] == g]
            parts = [per_seed(rs, c, "mean", {t}) for c in ("crown_iou", "root_iou", "boundary_iou", "merged")]
            vals = [[x for x in p.values() if not np.isnan(x)] for p in parts]
            cells.append(" / ".join(f"{st.mean(v):.3f}" if v else "—" for v in vals))
        L.append(f"| {t} | " + " | ".join(cells) + " |")
    if len(groups) > 1:
        better = [k for k, v in verdicts.items() if v == "improved"]
        worse = [k for k, v in verdicts.items() if v == "worse"]
        same = [k for k, v in verdicts.items() if v.startswith("unchanged")]
        L += ["", "### What improved and what remains", "",
              "- Improved: " + ("; ".join(better) if better else "none beyond seed noise"),
              "- Unchanged (still unresolved): " + ("; ".join(same) if same else "none"),
              "- Worse: " + ("; ".join(worse) if worse else "none")]

    # ---- visual comparisons
    picks = pick_visuals(first_scores, args.n_visuals)
    tiles = []
    models = {g: (YOLO(first_run[g]), train_imgsz(first_run[g]), seed_of(first_run[g])) for g in groups}
    by_name = {p.name: p for p in images}
    for k, name in enumerate(picks, 1):
        p = by_name[name]
        panels = []
        for gi, g in enumerate(groups):
            model, imgsz, seed = models[g]
            r = run_image(model, p, label_for(p), names, conf, iou, imgsz)
            if gi == 0:
                panels.append(draw_teeth(r["lb"], r["meta"], r["gm"], r["gn"], f"{name}: ground truth ({len(r['gn'])} teeth)"))
            bad = [rec["kind"] != "tp" for rec in r["pred"]]
            panels.append(draw_teeth(r["lb"], r["meta"], r["pm"], r["pn"],
                                     f"{g} (seed {seed}): mean IoU {r['score']:.2f}, red = not a correct tooth", bad=bad))
        hmax = max(x.shape[0] for x in panels)
        panels = [np.vstack([x, np.full((hmax - x.shape[0], x.shape[1], 3), 255, np.uint8)]) for x in panels]
        row = np.hstack(panels)
        cv2.imwrite(str(out / "comparisons" / f"{k:02d}_{Path(name).stem}.jpg"), row, [cv2.IMWRITE_JPEG_QUALITY, 88])
        tiles.append(row)
    if tiles:
        wmax = max(t.shape[1] for t in tiles)
        sheet = np.vstack([np.hstack([t, np.full((t.shape[0], wmax - t.shape[1], 3), 255, np.uint8)]) for t in tiles])
        sheet = cv2.resize(sheet, (wmax // 2, sheet.shape[0] // 2), interpolation=cv2.INTER_AREA)
        cv2.imwrite(str(out / "comparisons_sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    L += ["", f"### Visual comparisons ({len(picks)} test images)", "",
          f"`comparisons/`: ground truth | {' | '.join(groups)} (first seed of each), masks coloured by tooth "
          "number (same colour = same number), predictions that are not a correct tooth outlined in red. "
          f"Images: the {args.n_visuals // 2} hardest for the {base_g} model, then {args.n_visuals - args.n_visuals // 2} "
          "spread over the rest: " + ", ".join(picks) + "."]
    (out / "seg_quality.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
