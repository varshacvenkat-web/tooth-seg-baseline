"""Stress test (no retraining): evaluate the baseline on degraded copies of the TEST images.

Degradations are applied at the model's input scale (long side 640), so their strength is the
same for every X-ray whatever its original size. A "clean" copy goes through the same resize
and PNG save without any degradation, so every drop is measured against it.
  blur      Gaussian blur, sigma 1.5 and 3 px
  noise     additive Gaussian noise, sigma 10 and 25 grey levels (fixed random seed)
  contrast  contrast scaled to 60% and 30% around each image's mean
  resolution  downsampled to 50% / 25% and back up (detail lost, size unchanged)
  clipped   20% cut off the right side / 15% off the bottom; true outlines are clipped to what
            remains (shapely), teeth cut off entirely are dropped
Also, per variant, with the first seed of each model at the locked confidence:
  images with empty predictions (no tooth found), and the share of predicted-mask pixels claimed
  by two or more teeth before post-processing (predict.py gives each pixel to one tooth after).

Runs are GROUP=best.pt (e.g. baseline=..., improved=...); a bare path counts as baseline.

Example:
    python src/degrade.py --data data/teeth_yolo/data.yaml --data-root data/teeth_yolo \
        --runs baseline=runs/baseline_s0/weights/best.pt improved=runs/improved_s0/weights/best.pt --out results/robustness
"""
import argparse
import statistics as st
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.analyze import locked  # noqa: E402
from src.common import IMGSZ, VAL_CONF, letterbox, load_image  # noqa: E402
from src.evaluate import evaluate  # noqa: E402
from src.common import seed_of, train_imgsz  # noqa: E402
from src.imgeval import predict_frame, split_images  # noqa: E402

VARIANTS = {
    "clean": lambda im, rng: im,
    "blur sigma 1.5": lambda im, rng: cv2.GaussianBlur(im, (0, 0), 1.5),
    "blur sigma 3": lambda im, rng: cv2.GaussianBlur(im, (0, 0), 3),
    "noise sigma 10": lambda im, rng: np.clip(im + rng.normal(0, 10, im.shape[:2])[..., None], 0, 255).astype(np.uint8),
    "noise sigma 25": lambda im, rng: np.clip(im + rng.normal(0, 25, im.shape[:2])[..., None], 0, 255).astype(np.uint8),
    "contrast 60%": lambda im, rng: np.clip(im.mean() + 0.6 * (im.astype(np.float32) - im.mean()), 0, 255).astype(np.uint8),
    "contrast 30%": lambda im, rng: np.clip(im.mean() + 0.3 * (im.astype(np.float32) - im.mean()), 0, 255).astype(np.uint8),
    "resolution 50%": lambda im, rng: rescale(im, 0.5),
    "resolution 25%": lambda im, rng: rescale(im, 0.25),
    "clipped right 20%": lambda im, rng: im,
    "clipped bottom 15%": lambda im, rng: im,
}
# variants that crop the image: (x0, y0, x1, y1) as fractions of width / height
CROPS = {"clipped right 20%": (0.0, 0.0, 0.8, 1.0), "clipped bottom 15%": (0.0, 0.0, 1.0, 0.85)}


def rescale(im, f):
    h, w = im.shape[:2]
    small = cv2.resize(im, (max(int(w * f), 1), max(int(h * f), 1)), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def crop_image(im, box):
    h, w = im.shape[:2]
    x0, y0, x1, y1 = box
    return im[int(round(y0 * h)):int(round(y1 * h)), int(round(x0 * w)):int(round(x1 * w))]


def clip_labels(text, box, min_area=1e-6):
    """YOLO polygon lines (normalised to the full image) -> lines normalised to the crop `box`.
    Outlines are clipped to the crop; teeth entirely outside it are dropped."""
    from shapely.geometry import Polygon, box as sbox
    from shapely.validation import make_valid
    x0, y0, x1, y1 = box
    frame = sbox(0, 0, 1, 1)
    out = []
    for line in text.splitlines():
        v = line.split()
        if len(v) < 7:
            continue
        pts = np.array(v[1:], float).reshape(-1, 2)
        pts = (pts - [x0, y0]) / [x1 - x0, y1 - y0]
        g = make_valid(Polygon(pts)).intersection(frame)
        parts = [g] if g.geom_type == "Polygon" else [x for x in getattr(g, "geoms", []) if x.geom_type == "Polygon"]
        for part in parts:
            if part.area > min_area:
                xy = np.asarray(part.exterior.coords)[:-1]
                out.append(v[0] + " " + " ".join(f"{a:.6f}" for a in xy.ravel()))
    return "\n".join(out)


def slug(name):
    return name.replace(" ", "_").replace("%", "pct").replace(".", "p")


def build(data_yaml, data_root, work):
    d = yaml.safe_load(Path(data_yaml).read_text())
    root = Path(d.get("path", data_root)).resolve()
    imgs = split_images(data_root, "test")
    yamls = {}
    for name, fn in VARIANTS.items():
        vdir = Path(work) / slug(name)
        (vdir / "images" / "test").mkdir(parents=True, exist_ok=True)
        (vdir / "labels" / "test").mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(0)
        for p in imgs:
            im = load_image(p)
            h, w = im.shape[:2]
            r = IMGSZ / max(h, w)
            if r != 1:
                im = cv2.resize(im, (round(w * r), round(h * r)), interpolation=cv2.INTER_LINEAR)
            im = fn(im, rng)
            lab = (Path(data_root) / "labels" / "test" / f"{p.stem}.txt").read_text()
            if name in CROPS:
                im, lab = crop_image(im, CROPS[name]), clip_labels(lab, CROPS[name])
            cv2.imwrite(str(vdir / "images" / "test" / f"{p.stem}.png"), im)
            (vdir / "labels" / "test" / f"{p.stem}.txt").write_text(lab)
        y = dict(d, path=str(vdir.resolve()), train=str(root / d["train"]), val=str(root / d["val"]), test="images/test")
        yamls[name] = vdir / "data.yaml"
        yamls[name].write_text(yaml.safe_dump(y, sort_keys=False))
    return yamls, imgs[0].stem


def mask_stats(model, img_dir, conf, iou, imgsz):
    """Images with no prediction, and the share of predicted pixels claimed by >= 2 teeth."""
    empty, multi, anyp = 0, 0, 0
    imgs = sorted(Path(img_dir).glob("*.png"))
    for p in imgs:
        lb, _ = letterbox(load_image(p), imgsz)
        pm, _, _ = predict_frame(model, lb, conf, iou, imgsz)
        if not len(pm):
            empty += 1
            continue
        c = pm.sum(0)
        multi += int((c >= 2).sum())
        anyp += int((c >= 1).sum())
    return empty / max(len(imgs), 1), multi / anyp if anyp else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--runs", nargs="+", required=True, help="GROUP=best.pt (or a bare path = baseline), one per seed")
    ap.add_argument("--work", default="data/degraded")
    ap.add_argument("--out", default="results/robustness")
    args = ap.parse_args()

    from ultralytics import YOLO
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    conf, iou = locked()
    yamls, example = build(args.data, args.data_root, args.work)
    runs = [s.split("=", 1) if "=" in s else ("baseline", s) for s in args.runs]
    groups = list(dict.fromkeys(g for g, _ in runs))

    res = {g: {name: [] for name in VARIANTS} for g in groups}
    extra = {g: {} for g in groups}
    for g, w in runs:
        first = w == next(ww for gg, ww in runs if gg == g)
        model = YOLO(w) if first else None
        for name, y in yamls.items():
            m = evaluate(w, str(y), "test", VAL_CONF, iou)
            res[g][name].append((float(m.seg.map50), float(m.seg.map)))
            if first:
                extra[g][name] = mask_stats(model, Path(y).parent / "images" / "test", conf, iou, train_imgsz(w))
            print(g, seed_of(w), name, res[g][name][-1], extra[g].get(name, ""))
    sd = lambda v: st.stdev(v) if len(v) > 1 else 0.0  # noqa: E731
    n_seeds = {g: sum(gg == g for gg, _ in runs) for g in groups}
    L = [f"## Robustness on degraded test images ({', '.join(f'{g}: {n} seeds' for g, n in n_seeds.items())})", "",
         "| Test set | " + " | ".join(f"{g} mAP@50:95 | {g} drop vs clean" for g in groups) + " |",
         "| --- | " + " | ".join("--- | ---" for _ in groups) + " |"]
    for name in VARIANTS:
        cells = []
        for g in groups:
            b = [x[1] for x in res[g][name]]
            clean = [x[1] for x in res[g]["clean"]]
            drop = [c - x for c, x in zip(clean, b)]
            cells.append(f"{st.mean(b):.3f} ± {sd(b):.3f}")
            cells.append("—" if name == "clean" else f"{st.mean(drop):.3f} ({100 * st.mean(drop) / max(st.mean(clean), 1e-9):.0f}%)")
        L.append(f"| {name} | " + " | ".join(cells) + " |")
    L += ["", "Mask mAP@50 per variant is in robustness.csv.", "",
          f"### Empty predictions and overlapping masks (first seed of each model, conf {conf}, NMS IoU {iou})", "",
          "| Test set | " + " | ".join(f"{g}: images with no tooth | {g}: overlapping mask pixels" for g in groups) + " |",
          "| --- | " + " | ".join("--- | ---" for _ in groups) + " |"]
    for name in VARIANTS:
        L.append(f"| {name} | " + " | ".join(f"{extra[g][name][0]:.0%} | {extra[g][name][1]:.1%}" for g in groups) + " |")
    L += ["", "Overlapping pixels = share of predicted-mask pixels claimed by two or more teeth before post-processing; "
          "predict.py then gives each pixel to the more confident tooth (tests/test_predict.py), so its outputs never overlap. "
          "Empty inputs (no teeth) return an empty list and an all-zero mask (tests and results/demo edge cases).", "",
          "Degradations applied after resizing to the 640 px model input; 'clean' = same resize, no degradation. "
          "Clipped variants: true outlines clipped to the visible part."]
    (out / "robustness.md").write_text("\n".join(L) + "\n")
    import csv
    with (out / "robustness.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["group", "variant", "seed_index", "mask_mAP50", "mask_mAP50_95"])
        for g in groups:
            for name, v in res[g].items():
                for k, (a, b) in enumerate(v):
                    wr.writerow([g, name, k, round(a, 4), round(b, 4)])
    tiles = []
    for name, y in yamls.items():
        im = cv2.imread(str(Path(y).parent / "images" / "test" / f"{example}.png"))
        im = cv2.resize(im, (480, int(im.shape[0] * 480 / im.shape[1])))
        cv2.rectangle(im, (0, 0), (im.shape[1], 20), (0, 0, 0), -1)
        cv2.putText(im, name, (5, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(im)
    th = max(t.shape[0] for t in tiles)
    tiles = [np.vstack([t, np.full((th - t.shape[0], 480, 3), 255, np.uint8)]) for t in tiles]
    while len(tiles) % 4:
        tiles.append(np.full_like(tiles[0], 255))
    cv2.imwrite(str(out / "degradation_examples.jpg"),
                np.vstack([np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles), 4)]))
    print("\n".join(L))


if __name__ == "__main__":
    main()
