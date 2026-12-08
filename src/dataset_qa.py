"""Dataset QA: validate every image and annotation, flag problems, and write a report.

Reads the raw Kaggle export (Supervisely layout) and, optionally, the converted YOLO dataset:
    <src>/d2/img/*.jpg                 radiographs
    <src>/d2/ann/<image>.json          polygon / bitmap annotations (Supervisely JSON)
    <src>/d2/masks_machine/<stem>.png  label maps (pixel value = class)
    <src>/obj_class_to_machine_color.json, <src>/meta.json
If there is no ann/ folder, the objects are taken from the machine masks instead.
The rules, severities and thresholds are in src/qa_rules.py and docs/ANNOTATION_QA.md.

Writes to --out:
    qa_report.md        summary: totals, valid/invalid counts, flagged images, top errors, tooth distribution
    qa_summary.json     the same numbers, machine-readable
    issues.csv          every finding (image, tooth, rule, severity, message)
    images.csv          one row per image: status valid / flagged / invalid
    objects.csv         one row per tooth annotation: area, solidity, valid
    review.csv          flagged images with empty reviewer_decision / reviewer_notes columns
    review.html         the same as a page: overlays, findings, decisions, "export CSV" button
    overlays/           annotation overlays for every flagged image and a sample of valid ones
    gallery_flagged.jpg, gallery_valid.jpg

Example:
    python src/dataset_qa.py --src "data/Teeth Segmentation JSON" --yolo data/teeth_yolo --out results/qa
"""
from __future__ import annotations

import argparse
import csv
import html
import json
import math
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import qa_rules as R  # noqa: E402
from src.common import TOOTH_TYPES, read_names, tooth_type  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
WORK_SIDE = 512   # pairwise and shape checks run on masks with this long side


def class_maps(src: Path):
    """(class titles, machine-mask value -> title) from the export's json files."""
    titles, v2t = [], {}
    cmap = src / "obj_class_to_machine_color.json"
    if cmap.exists():
        d = json.loads(cmap.read_text())
        titles = list(d)
        v2t = {int(v[0] if isinstance(v, list) else v): t for t, v in d.items()}
    meta = src / "meta.json"
    if meta.exists() and not titles:
        titles = [c.get("title", "") for c in json.loads(meta.read_text()).get("classes", [])]
    return titles, v2t


def find_ann(ann_dir: Path, img: Path):
    for c in (ann_dir / f"{img.name}.json", ann_dir / f"{img.stem}.json"):
        if c.exists():
            return c
    return None


def check_one(img_path, ann_dir, mask_dir, v2t):
    """All per-image checks. Returns (record, objects with stats, issues, gray image)."""
    name = img_path.name
    gray, md5, issues = R.check_image(img_path, name)
    rec = {"image": name, "md5": md5, "img_h": None, "img_w": None, "ann_source": None, "n_objects": 0}
    if gray is not None:
        rec["img_h"], rec["img_w"] = gray.shape
    size, objects = None, []
    mask = None
    mp = mask_dir / f"{img_path.stem}.png" if mask_dir else None
    if mp is not None and mp.exists():
        mask = cv2.imread(str(mp), cv2.IMREAD_GRAYSCALE)
    if ann_dir is not None and ann_dir.exists():
        ap = find_ann(ann_dir, img_path)
        if ap is None:
            issues.append(R.issue(name, "ANN_MISSING", "no JSON in ann/"))
        else:
            size, objects, iss = R.parse_supervisely(ap.read_text(errors="replace"), name)
            issues += iss
            rec["ann_source"] = "json"
    elif mask is not None:
        objects = R.objects_from_label_map(mask, v2t)
        size = mask.shape[:2]
        rec["ann_source"] = "mask"
    else:
        issues.append(R.issue(name, "ANN_MISSING", "no annotation JSON or machine mask"))

    h, w = (rec["img_h"], rec["img_w"]) if gray is not None else (size or (0, 0))
    if gray is not None and size is not None and tuple(size) != (h, w):
        issues.append(R.issue(name, "DIM_MISMATCH", f"image {w}x{h}, annotation says {size[1]}x{size[0]}"))
    if gray is not None and mask is not None and mask.shape[:2] != (h, w):
        issues.append(R.issue(name, "DIM_MISMATCH", f"image {w}x{h}, machine mask {mask.shape[1]}x{mask.shape[0]}"))
    if rec["ann_source"] and not objects:
        issues.append(R.issue(name, "ANN_EMPTY"))
    rec["n_objects"] = len(objects)

    s = WORK_SIDE / max(h, w) if h and w else 1.0
    masks, stats = [], []
    mask_s = cv2.resize(mask, (max(int(w * s), 1), max(int(h * s), 1)), interpolation=cv2.INTER_NEAREST) \
        if mask is not None and h and w else None
    t2v = {t: v for v, t in v2t.items()}
    for o in objects:
        issues += R.polygon_issues(o, w, h, name)
        m = R.rasterize_obj(o, h, w, s) if h and w else np.zeros((1, 1), bool)
        st = R.shape_stats(o, m)
        st.update(tooth=o["tooth"], label=o["label"], image=name,
                  area_frac=st["area"] / max(m.size, 1), type=tooth_type(o["tooth"]))
        masks.append(m)
        stats.append(st)
    if rec["ann_source"] == "json" and mask_s is not None and masks and mask_s.shape == masks[0].shape:
        # a label map holds one class per pixel, so where two polygons overlap the mask can only agree
        # with one of them: compare outside the overlaps only
        # objects sharing a class (repeated tooth numbers) share one value in the label map: compare per class
        by_title = {}
        for o, m in zip(objects, masks):
            if o["title"] in t2v:
                lab, u_ = by_title.get(o["title"], (o["label"], None))
                by_title[o["title"]] = (lab, m if u_ is None else (u_ | m))
        single = np.sum([u_ for _, u_ in by_title.values()], axis=0) <= 1 if by_title else None
        for title, (lab, m) in by_title.items():
            mm = (mask_s == t2v[title]) & single
            mp_ = m & single
            u = (mm | mp_).sum()
            if u and (mm & mp_).sum() / u < 0.8:
                issues.append(R.issue(name, "MASK_POLY_DISAGREE", f"IoU {(mm & mp_).sum() / u:.2f} outside overlaps", lab))
    issues += R.pair_issues(objects, masks, name)
    single = Counter(o["tooth"] for o in objects)
    issues += R.order_issues([st for st in stats if single[st["tooth"]] == 1], name)
    return rec, objects, stats, issues, gray


def size_issues(records):
    """Unusual image sizes: area or aspect ratio far from the rest of the dataset."""
    rs = [r for r in records if r["img_w"]]
    out = []
    if len(rs) < 8:
        return out
    area = np.log([r["img_w"] * r["img_h"] for r in rs])
    aspect = np.log([r["img_w"] / r["img_h"] for r in rs])
    for vals, what in ((area, "size"), (aspect, "aspect ratio")):
        med = np.median(vals)
        z = R.robust_z(vals)
        for r, v, zz in zip(rs, vals, z):
            far = abs(zz) > R.ROBUST_Z if np.any(z) else abs(v - med) > math.log(1.25)
            if far:
                out.append(R.issue(r["image"], "DIM_UNUSUAL", f"{r['img_w']}x{r['img_h']} ({what} far from the "
                                   "dataset's typical value)"))
    return out


def yolo_checks(yolo: Path):
    """Format checks on the converted YOLO dataset. Image names are prefixed yolo:<split>/."""
    issues, n_files = [], 0
    if not (yolo / "data.yaml").exists():
        return [R.issue(f"yolo:{yolo.name}", "ANN_FORMAT", "data.yaml not found")], 0
    names = read_names(yolo / "data.yaml")
    for split in ("train", "val", "test"):
        idir = yolo / "images" / split
        if not idir.exists():
            continue
        for p in sorted(x for x in idir.iterdir() if x.suffix.lower() in IMG_EXTS):
            n_files += 1
            tag = f"yolo:{split}/{p.name}"
            lab = yolo / "labels" / split / f"{p.stem}.txt"
            if not lab.exists():
                issues.append(R.issue(tag, "ANN_MISSING", "no YOLO label file"))
                continue
            text = lab.read_text()
            if not text.strip():
                issues.append(R.issue(tag, "ANN_EMPTY", "empty YOLO label file"))
                continue
            _, iss = R.parse_yolo(text, len(names), names, 1, 1, tag)
            issues += iss
    return issues, n_files


# ---------------------------------------------------------------- drawing
def color_for(n):
    hue = int((n * 37) % 180)
    c = cv2.cvtColor(np.uint8([[[hue, 200, 255]]]), cv2.COLOR_HSV2BGR)[0, 0]
    return tuple(int(x) for x in c)


def draw_overlay(gray, objects, issues, width=1100):
    img = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    k = width / w
    img = cv2.resize(img, (width, int(h * k)), interpolation=cv2.INTER_AREA)
    bad = {i["object"] for i in issues if i["object"] != "-"}
    fill = img.copy()
    for o in objects:
        col = color_for(o["tooth"])
        for p in o["polys"]:
            if len(p) >= 3:
                cv2.fillPoly(fill, [np.round(np.asarray(p) * k).astype(np.int32)], col)
    img = cv2.addWeighted(fill, 0.25, img, 0.75, 0)
    for o in objects:
        flagged = o["label"] in bad
        for p in o["polys"]:
            if len(p) < 2:
                continue
            q = np.round(np.asarray(p) * k).astype(np.int32)
            cv2.polylines(img, [q], True, (0, 0, 255) if flagged else color_for(o["tooth"]), 3 if flagged else 1)
        allp = np.vstack([np.asarray(p) for p in o["polys"] if len(p)]) * k if any(len(p) for p in o["polys"]) else None
        if allp is not None:
            cx, cy = allp.mean(0).astype(int)
            cv2.putText(img, o["label"], (int(cx) - 8, int(cy) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 0, 255) if flagged else (255, 255, 255), 2 if flagged else 1)
    lines = sorted({f"{i['severity'].upper()} {i['code']}" + (f" (tooth {i['object']})" if i["object"] != "-" else "")
                    for i in issues})[:8]
    bar = np.zeros((22 * (len(lines) + 1) + 6, img.shape[1], 3), np.uint8)
    for r, t in enumerate(lines or ["no findings"]):
        cv2.putText(bar, t, (8, 20 + 22 * r), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (80, 80, 255) if t.startswith("ERROR") else (90, 200, 255) if t.startswith("WARN") else (150, 230, 150), 1)
    return np.vstack([bar, img])


def contact_sheet(paths_titles, cols=3, tile_w=480):
    tiles = []
    for p, title in paths_titles:
        im = cv2.imread(str(p))
        if im is None:
            continue
        im = cv2.resize(im, (tile_w, int(im.shape[0] * tile_w / im.shape[1])))
        cap = np.full((24, tile_w, 3), 30, np.uint8)
        cv2.putText(cap, title[:60], (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        tiles.append(np.vstack([cap, im]))
    if not tiles:
        return None
    th = max(t.shape[0] for t in tiles)
    tiles = [np.vstack([t, np.full((th - t.shape[0], tile_w, 3), 255, np.uint8)]) for t in tiles]
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


def review_html(rows, out):
    cards = []
    for r in rows:
        items = "".join(f"<li class='{html.escape(i['severity'])}'><b>{html.escape(i['code'])}</b>"
                        f"{' tooth ' + html.escape(str(i['object'])) if i['object'] != '-' else ''}: "
                        f"{html.escape(i['message'])}</li>" for i in r["issues"])
        img = f"<img loading='lazy' src='{html.escape(r['overlay'])}' alt='overlay of {html.escape(r['image'])}'>" \
            if r["overlay"] else "<p>(image could not be drawn)</p>"
        cards.append(f"""<section class="card" data-image="{html.escape(r['image'])}">
<h2>{html.escape(r['image'])} <span class="st {r['status']}">{r['status']}</span></h2>{img}<ul>{items}</ul>
<label>Decision <select><option value=""></option><option>accept as is</option><option>fix annotation</option>
<option>exclude image</option></select></label> <label>Notes <input type="text" size="50"></label></section>""")
    page = f"""<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Annotation review</title><style>
body{{font-family:system-ui,sans-serif;margin:16px;background:#fafafa;color:#222}}
.card{{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px;margin:12px 0}}
img{{max-width:100%;height:auto}} .error{{color:#b00020}} .warning{{color:#8a5a00}}
.st{{font-size:13px;padding:2px 8px;border-radius:10px;background:#eee}} .st.invalid{{background:#fde2e2}}
.st.flagged{{background:#fff1d6}} button{{font-size:15px;padding:6px 14px}}
</style></head><body><h1>Annotation review: {len(rows)} flagged images</h1>
<p>Pick a decision for each image, then export. The CSV has the same columns as review.csv.</p>
<button onclick="exportCsv()">Export decisions CSV</button>
{''.join(cards)}
<script>
function q(s){{return '"'+String(s).replace(/"/g,'""')+'"'}}
function exportCsv(){{
  const rows=[["image","reviewer_decision","reviewer_notes"]];
  document.querySelectorAll('.card').forEach(c=>rows.push([c.dataset.image,c.querySelector('select').value,c.querySelector('input').value]));
  const blob=new Blob([rows.map(r=>r.map(q).join(',')).join('\\n')],{{type:'text/csv'}});
  const a=document.createElement('a');a.href=URL.createObjectURL(blob);a.download='review_decisions.csv';a.click();
}}
</script></body></html>"""
    out.write_text(page)


# ---------------------------------------------------------------- main
def run(src, out, yolo=None, n_valid_sample=12, max_flagged_overlays=200, seed=0):
    src, out = Path(src), Path(out)
    (out / "overlays").mkdir(parents=True, exist_ok=True)
    img_dir = src / "d2" / "img"
    ann_dir = src / "d2" / "ann"
    mask_dir = src / "d2" / "masks_machine"
    titles, v2t = class_maps(src)
    imgs = sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMG_EXTS) if img_dir.exists() else []
    if not imgs:
        sys.exit(f"No images in {img_dir}")

    records, issues, obj_rows, cache = [], [], [], {}
    fps, fp_names = [], []
    for p in imgs:
        rec, objects, stats, iss, gray = check_one(p, ann_dir if ann_dir.exists() else None,
                                                   mask_dir if mask_dir.exists() else None, v2t)
        records.append(rec)
        issues += iss
        obj_rows += stats
        cache[p.name] = (p, objects)
        if gray is not None and gray.shape[0] >= 64:
            fps.append(R.fingerprint(gray))
            fp_names.append(p.name)
    if ann_dir.exists():   # annotations whose image is missing
        have = {p.name for p in imgs} | {p.stem for p in imgs}
        for a in sorted(ann_dir.glob("*.json")):
            base = a.name[:-5]
            if base not in have and Path(base).stem not in have:
                issues.append(R.issue(base, "IMG_MISSING", f"{a.name} has no image"))

    by_md5 = defaultdict(list)
    for r in records:
        if r["md5"]:
            by_md5[r["md5"]].append(r["image"])
    for names in by_md5.values():
        for other in names[1:]:
            issues.append(R.issue(other, "DUP_FILE", f"identical to {names[0]}"))
    dup_pairs = R.near_duplicate_pairs(fp_names, fps)
    exact = {frozenset(v) for v in by_md5.values() if len(v) > 1}
    for a, b, c, s in dup_pairs:
        if not any({a, b} <= e for e in exact):
            issues.append(R.issue(b, "DUP_SCAN", f"re-export of {a} (image {c:.3f}, text strip {s:.3f})"))
    issues += size_issues(records)
    issues += R.outlier_issues(obj_rows)
    n_yolo = 0
    if yolo:
        yi, n_yolo = yolo_checks(Path(yolo))
        issues += yi

    # ---- status per image and per object
    per_img = defaultdict(list)
    for i in issues:
        per_img[i["image"]].append(i)
    obj_err = {(i["image"], i["object"]) for i in issues if i["severity"] == "error" and i["object"] != "-"}
    img_err = {i["image"] for i in issues if i["severity"] == "error" and i["object"] == "-"
               and i["code"] not in ("DUP_FILE",)}
    for o in obj_rows:
        o["valid"] = (o["image"], o["label"]) not in obj_err and o["image"] not in img_err
    for r in records:
        iss = per_img.get(r["image"], [])
        r["n_errors"] = sum(i["severity"] == "error" for i in iss)
        r["n_warnings"] = sum(i["severity"] == "warning" for i in iss)
        r["status"] = "invalid" if r["n_errors"] else "flagged" if r["n_warnings"] else "valid"
        r["codes"] = ";".join(sorted({i["code"] for i in iss}))

    # ---- overlays, galleries, review files
    rng = random.Random(seed)
    flagged = sorted([r for r in records if r["status"] != "valid"], key=lambda r: (-r["n_errors"], -r["n_warnings"], r["image"]))
    valid = [r for r in records if r["status"] == "valid"]
    sample_valid = rng.sample(valid, min(n_valid_sample, len(valid)))
    review_rows = []
    for r in flagged[:max_flagged_overlays] + sample_valid:
        p, objects = cache[r["image"]]
        gray, _, _ = R.check_image(p)
        path = ""
        if gray is not None:
            path = f"overlays/{Path(r['image']).stem}_{r['status']}.jpg"
            cv2.imwrite(str(out / path), draw_overlay(gray, objects, per_img.get(r["image"], [])),
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
        r["overlay"] = path
        if r["status"] != "valid":
            review_rows.append({"image": r["image"], "status": r["status"], "overlay": path,
                                "issues": per_img.get(r["image"], []), "codes": r["codes"],
                                "n_errors": r["n_errors"], "n_warnings": r["n_warnings"]})
    for r in flagged[max_flagged_overlays:]:   # beyond the overlay cap: still listed for review
        review_rows.append({"image": r["image"], "status": r["status"], "overlay": "", "codes": r["codes"],
                            "issues": per_img.get(r["image"], []), "n_errors": r["n_errors"], "n_warnings": r["n_warnings"]})
    for fname, rows in (("gallery_flagged.jpg", [x for x in flagged if x.get("overlay")][:24]),
                        ("gallery_valid.jpg", [x for x in sample_valid if x.get("overlay")])):
        sheet = contact_sheet([(out / x["overlay"], f"{x['image']}  {x['status']}  {x['codes']}") for x in rows])
        if sheet is not None:
            cv2.imwrite(str(out / fname), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    with (out / "review.csv").open("w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["image", "status", "rules", "n_errors", "n_warnings", "overlay", "reviewer_decision", "reviewer_notes"])
        for r in review_rows:
            wr.writerow([r["image"], r["status"], r["codes"], r["n_errors"], r["n_warnings"], r["overlay"], "", ""])
    review_html(review_rows, out / "review.html")

    # ---- tables
    with (out / "issues.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["image", "object", "code", "severity", "message"])
        wr.writeheader()
        wr.writerows(sorted(issues, key=lambda i: (i["image"], i["code"])))
    with (out / "images.csv").open("w", newline="") as f:
        keys = ["image", "status", "n_objects", "n_errors", "n_warnings", "codes", "img_w", "img_h", "ann_source", "md5"]
        wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(records)
    with (out / "objects.csv").open("w", newline="") as f:
        keys = ["image", "label", "tooth", "type", "valid", "area_frac", "solidity", "pieces", "cx", "cy"]
        wr = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(obj_rows)

    summary = report(records, obj_rows, issues, out, titles, n_yolo, len(dup_pairs))
    print((out / "qa_report.md").read_text())
    return summary


def report(records, obj_rows, issues, out, titles, n_yolo, n_dup_pairs):
    status = Counter(r["status"] for r in records)
    n_obj = len(obj_rows)
    n_valid_obj = sum(o["valid"] for o in obj_rows)
    raw = [i for i in issues if not i["image"].startswith("yolo:")]
    code_n = Counter(i["code"] for i in raw)
    code_imgs = defaultdict(set)
    for i in raw:
        code_imgs[i["code"]].add(i["image"])
    by_type = Counter(o["type"] for o in obj_rows)
    by_tooth = Counter(o["tooth"] for o in obj_rows)
    sizes = Counter(f"{r['img_w']}x{r['img_h']}" for r in records if r["img_w"])
    yolo_issues = [i for i in issues if i["image"].startswith("yolo:")]
    summary = {
        "images_reviewed": len(records), "images_valid": status["valid"], "images_flagged_warning_only": status["flagged"],
        "images_invalid": status["invalid"], "images_for_manual_review": status["flagged"] + status["invalid"],
        "annotations_total": n_obj, "annotations_valid": n_valid_obj, "annotations_invalid": n_obj - n_valid_obj,
        "findings": len(raw), "findings_by_rule": dict(code_n.most_common()),
        "images_by_rule": {k: len(v) for k, v in code_imgs.items()},
        "annotations_by_tooth_type": dict(by_type), "annotations_by_tooth_number": {str(k): by_tooth[k] for k in sorted(by_tooth)},
        "image_sizes": dict(sizes.most_common()), "near_duplicate_pairs": n_dup_pairs,
        "yolo_files_checked": n_yolo, "yolo_findings": len(yolo_issues),
        "classes_in_export": titles,
    }
    (out / "qa_summary.json").write_text(json.dumps(summary, indent=1))
    L = ["# Dataset quality report", "",
         "| | Count |", "| --- | --- |",
         f"| Images reviewed | {len(records)} |",
         f"| Images valid (no findings) | {status['valid']} |",
         f"| Images flagged for manual review | {status['flagged'] + status['invalid']} "
         f"({status['invalid']} with errors, {status['flagged']} with warnings only) |",
         f"| Tooth annotations | {n_obj} |",
         f"| Valid annotations | {n_valid_obj} |",
         f"| Invalid annotations (an error on the tooth or its image) | {n_obj - n_valid_obj} |",
         f"| Findings (all rules) | {len(raw)} |", ""]
    L += ["## Most common findings", "", "| Rule | Severity | Findings | Images | Meaning |", "| --- | --- | --- | --- | --- |"]
    for code, n in code_n.most_common():
        sev, desc = R.RULES[code]
        L.append(f"| `{code}` | {sev} | {n} | {len(code_imgs[code])} | {desc} |")
    if not code_n:
        L.append("| (none) | | 0 | 0 | |")
    L += ["", "## Annotations by tooth category", "", "| Tooth type | Teeth in type | Annotations | Per image |",
          "| --- | --- | --- | --- |"]
    n_img = max(len(records), 1)
    for t, members in TOOTH_TYPES.items():
        L.append(f"| {t} | {len(members)} | {by_type.get(t, 0)} | {by_type.get(t, 0) / n_img:.1f} |")
    if by_type.get("other"):
        L.append(f"| other / unknown | | {by_type['other']} | |")
    L += ["", "Per tooth number: " + ", ".join(f"{k}: {by_tooth[k]}" for k in sorted(by_tooth)), "",
          "## Image sizes", "", ", ".join(f"{k} ({v})" for k, v in sizes.most_common(8)) +
          (" ..." if len(sizes) > 8 else ""), ""]
    if n_yolo:
        L += ["## Converted YOLO dataset", "", f"{n_yolo} image/label pairs checked, {len(yolo_issues)} findings "
              f"({', '.join(f'{k} {v}' for k, v in Counter(i['code'] for i in yolo_issues).items()) or 'none'}).", ""]
    worst = sorted([r for r in records if r["status"] != "valid"], key=lambda r: (-r["n_errors"], -r["n_warnings"]))[:15]
    if worst:
        L += ["## Images flagged first for review", "", "| Image | Status | Errors | Warnings | Rules |", "| --- | --- | --- | --- | --- |"]
        L += [f"| {r['image']} | {r['status']} | {r['n_errors']} | {r['n_warnings']} | {r['codes']} |" for r in worst]
        L.append("")
    L += ["Review: open `review.html` (overlays, findings, a decision per image, CSV export) or fill in `review.csv`. "
          "All findings are in `issues.csv`; the rules and thresholds are in `docs/ANNOTATION_QA.md`."]
    (out / "qa_report.md").write_text("\n".join(L) + "\n")
    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="Raw Kaggle export folder (with d2/img)")
    ap.add_argument("--yolo", help="Converted YOLO dataset folder (with data.yaml), checked too")
    ap.add_argument("--out", default="results/qa")
    ap.add_argument("--valid-sample", type=int, default=12, help="Valid images to draw for the gallery")
    ap.add_argument("--strict", action="store_true", help="Exit with status 1 if any error is found")
    args = ap.parse_args(argv)
    s = run(args.src, args.out, args.yolo, args.valid_sample)
    if args.strict and s["images_invalid"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
