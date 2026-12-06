"""Annotation QA rules: small, pure functions that each check one thing (tests/test_qa.py).

Every finding is an Issue: image, object (tooth number or "-"), rule code, severity, message.
  error    the annotation is invalid: it cannot be trusted or used as is
  warning  plausible but unusual: flagged for manual review, not counted as invalid
The full list with thresholds is RULES below and docs/ANNOTATION_QA.md.
"""
from __future__ import annotations

import base64
import hashlib
import json
import math
import zlib

import cv2
import numpy as np

from src.common import tooth_number, tooth_type

# ---------------------------------------------------------------- thresholds (documented in the docs)
OUTSIDE_TOL_PX = 1.0          # vertices this far outside the image are an error
MIN_POINTS = 3                # fewer vertices: not a polygon
FEW_POINTS = 8                # fewer vertices than this on a whole tooth: crude or incomplete outline
MAX_EDGE_FRAC = 0.35          # one edge longer than this share of the perimeter: a gap closed by a chord
DUP_MASK_IOU = 0.90           # two objects this similar are the same mask drawn twice
OVERLAP_FRAC = 0.25           # overlap above this share of the smaller tooth (neighbours overlap
                              # up to ~17% in 90% of panoramic pairs, so smaller overlaps are normal)
ROBUST_Z = 3.5                # |robust z| above this (per tooth type) is unusually small/large/irregular
LOW_SOLIDITY = 0.80           # and solidity below this (1st percentile of the real dataset ~0.78)
MAX_TEETH = 32
ORDER_TOL = 0.5               # x-order inversions smaller than half a median tooth width are ignored
NEAR_DUP_IMAGE, NEAR_DUP_STRIP = 0.90, 0.80   # same thresholds as check_integrity.py

RULES = {
    # code: (severity, what it means)
    "IMG_CORRUPT": ("error", "image file cannot be decoded"),
    "IMG_MISSING": ("error", "annotation exists but its image file does not"),
    "ANN_MISSING": ("error", "image has no annotation file"),
    "ANN_EMPTY": ("warning", "annotation file has no tooth objects"),
    "ANN_FORMAT": ("error", "annotation file does not follow the expected format"),
    "DIM_MISMATCH": ("error", "image size differs from the size stored in the annotation or mask"),
    "DIM_UNUSUAL": ("warning", "image size is unusual for this dataset"),
    "DUP_FILE": ("error", "byte-identical image stored under another name (duplicate entry)"),
    "DUP_SCAN": ("warning", "same radiograph exported twice with different contrast (same burned-in text)"),
    "CLASS_UNKNOWN": ("error", "class name is not a tooth number 1-32"),
    "GEOM_UNSUPPORTED": ("error", "geometry type is not a polygon or bitmap"),
    "POLY_TOO_FEW": ("error", f"polygon has fewer than {MIN_POINTS} vertices"),
    "POLY_ZERO_AREA": ("error", "polygon encloses no area"),
    "POLY_INVALID": ("error", "polygon is self-intersecting or otherwise invalid"),
    "POLY_OUTSIDE": ("error", "polygon has vertices outside the image"),
    "POLY_INCOMPLETE": ("warning", f"outline looks incomplete (< {FEW_POINTS} vertices, or one edge "
                                   f"> {MAX_EDGE_FRAC:.0%} of the perimeter)"),
    "TOOTH_REPEATED": ("warning", "two different teeth share one tooth number (typically a primary tooth and the "
                                  "permanent tooth developing under it, in a child's scan)"),
    "MASK_DUPLICATE": ("error", f"two objects are the same mask (IoU >= {DUP_MASK_IOU})"),
    "MASK_OVERLAP": ("warning", f"two different teeth overlap by more than {OVERLAP_FRAC:.0%} of the smaller"),
    "SIZE_SMALL": ("warning", f"tooth area unusually small for its type (robust z < -{ROBUST_Z})"),
    "SIZE_LARGE": ("warning", f"tooth area unusually large for its type (robust z > {ROBUST_Z})"),
    "SHAPE_IRREGULAR": ("warning", f"outline unusually irregular: solidity < {LOW_SOLIDITY} and robust z < -{ROBUST_Z} "
                                   "for its type, or split into several pieces"),
    "TOO_MANY_TEETH": ("warning", f"more than {MAX_TEETH} tooth objects (typically mixed dentition: primary teeth "
                                  "and their permanent successors)"),
    "LABEL_JAW": ("warning", "an upper tooth (1-16) sits below the opposing lower teeth next to it, or vice versa"),
    "LABEL_ORDER": ("warning", "tooth numbers are out of left-right order along the arch (possible swap)"),
    "MASK_POLY_DISAGREE": ("warning", "the machine mask and the polygon for this tooth disagree (IoU < 0.8)"),
    "YOLO_FORMAT": ("error", "YOLO label line malformed (class id, odd coordinate count or values outside 0-1)"),
}


def issue(image, code, message="", obj="-"):
    sev, desc = RULES[code]
    return {"image": image, "object": obj, "code": code, "severity": sev, "message": message or desc}


# ---------------------------------------------------------------- images
def check_image(path, name=None):
    """Decode an image. Returns (gray uint8 image or None, md5 hex or None, issues)."""
    name = name or str(path)
    try:
        data = open(path, "rb").read()
    except OSError as e:
        return None, None, [issue(name, "IMG_CORRUPT", f"cannot read file: {e}")]
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None or img.size == 0:
        return None, hashlib.md5(data).hexdigest(), [issue(name, "IMG_CORRUPT")]
    return img, hashlib.md5(data).hexdigest(), []


def fingerprint(gray):
    """Contrast-equalised image vector and bottom text-strip vector (see check_integrity.py)."""
    h = gray.shape[0]
    body = cv2.resize(cv2.equalizeHist(gray[: int(0.93 * h)]), (256, 128), interpolation=cv2.INTER_AREA)
    strip = cv2.resize(gray[int(0.94 * h):], (512, 16), interpolation=cv2.INTER_AREA)
    out = []
    for arr in (body, strip):
        a = arr.astype(np.float32).ravel()
        out.append((a - a.mean()) / (a.std() + 1e-6) / np.sqrt(a.size))
    return out


# ---------------------------------------------------------------- annotation parsing
def decode_bitmap(bitmap):
    """Supervisely bitmap: base64(zlib(PNG)) + origin [x, y] -> (bool mask, (x, y))."""
    raw = zlib.decompress(base64.b64decode(bitmap["data"]))
    m = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
    if m is None:
        raise ValueError("bitmap PNG cannot be decoded")
    if m.ndim == 3:
        m = m[..., -1] if m.shape[2] == 4 else m[..., 0]
    return m > 0, tuple(int(v) for v in bitmap.get("origin", (0, 0)))


def mask_to_polys(mask, offset=(0, 0)):
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    return [c.reshape(-1, 2).astype(float) + offset for c in cs if len(c) >= 3]


def parse_supervisely(text, image):
    """Supervisely JSON annotation -> (size (h, w) or None, objects, issues).

    object = {"title", "tooth", "polys": [N x 2 pixel arrays], "holes": [...], "geometry"}.
    """
    issues = []
    try:
        d = json.loads(text)
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        return None, [], [issue(image, "ANN_FORMAT", f"not valid JSON: {e}")]
    if not isinstance(d, dict) or "objects" not in d or not isinstance(d["objects"], list):
        return None, [], [issue(image, "ANN_FORMAT", "missing 'objects' list")]
    size = None
    s = d.get("size")
    if isinstance(s, dict) and {"height", "width"} <= set(s):
        size = (int(s["height"]), int(s["width"]))
    else:
        issues.append(issue(image, "ANN_FORMAT", "missing 'size' {height, width}"))
    objects = []
    for k, o in enumerate(d["objects"]):
        title = str(o.get("classTitle", ""))
        n = tooth_number(title)
        label = str(n) if n else f"#{k}"
        if not (1 <= n <= 32):
            issues.append(issue(image, "CLASS_UNKNOWN", f"class '{title}'", label))
        geom = o.get("geometryType", "")
        polys, holes = [], []
        try:
            if geom == "polygon":
                pts = o["points"]
                polys = [np.asarray(pts["exterior"], float).reshape(-1, 2)]
                holes = [np.asarray(h, float).reshape(-1, 2) for h in pts.get("interior", [])]
            elif geom == "bitmap":
                m, origin = decode_bitmap(o["bitmap"])
                polys = mask_to_polys(m, origin)
            else:
                issues.append(issue(image, "GEOM_UNSUPPORTED", f"geometry '{geom}'", label))
                continue
        except (KeyError, TypeError, ValueError, zlib.error) as e:
            issues.append(issue(image, "ANN_FORMAT", f"object {k}: {type(e).__name__}: {e}", label))
            continue
        objects.append({"title": title, "tooth": n, "label": label, "polys": polys, "holes": holes, "geometry": geom})
    return size, objects, issues


def parse_yolo(text, n_classes, names, w, h, image):
    """YOLO segmentation label text -> (objects in pixels, issues)."""
    objects, issues = [], []
    for ln, line in enumerate(text.splitlines(), 1):
        v = line.split()
        if not v:
            continue
        try:
            c = int(v[0])
            xy = np.array(v[1:], float)
        except ValueError:
            issues.append(issue(image, "YOLO_FORMAT", f"line {ln}: not numbers"))
            continue
        bad = []
        if not 0 <= c < n_classes:
            bad.append(f"class id {c} not in 0-{n_classes - 1}")
        if len(xy) % 2:
            bad.append("odd number of coordinates")
        if len(xy) and (xy.min() < 0 or xy.max() > 1):
            bad.append("coordinates outside 0-1")
        if bad:
            issues.append(issue(image, "YOLO_FORMAT", f"line {ln}: " + ", ".join(bad)))
            continue
        n = tooth_number(names[c])
        objects.append({"title": names[c], "tooth": n, "label": str(n), "geometry": "polygon", "holes": [],
                        "polys": [xy.reshape(-1, 2) * [w, h]]})
    return objects, issues


def objects_from_label_map(mask, value_to_title):
    """Machine mask (pixel value = class) -> objects, one per class value present."""
    objects = []
    for v in np.unique(mask):
        if int(v) not in value_to_title:
            continue
        title = value_to_title[int(v)]
        objects.append({"title": title, "tooth": tooth_number(title), "label": str(tooth_number(title)),
                        "geometry": "bitmap", "holes": [], "polys": mask_to_polys(mask == v)})
    return objects


# ---------------------------------------------------------------- per-object checks
def polygon_issues(obj, w, h, image):
    """Format and geometry checks for one object's polygons (pixel coordinates)."""
    from shapely.geometry import Polygon
    from shapely.validation import explain_validity
    out, lab = [], obj["label"]
    if not obj["polys"]:
        return [issue(image, "POLY_TOO_FEW", "no outline", lab)]
    for p in obj["polys"]:
        p = np.asarray(p, float)
        if len(p) < MIN_POINTS:
            out.append(issue(image, "POLY_TOO_FEW", f"{len(p)} vertices", lab))
            continue
        if w and h:
            beyond = np.maximum.reduce([-p[:, 0], -p[:, 1], p[:, 0] - w, p[:, 1] - h])
            if beyond.max() > OUTSIDE_TOL_PX:
                out.append(issue(image, "POLY_OUTSIDE", f"{int((beyond > OUTSIDE_TOL_PX).sum())} vertices up to "
                                 f"{beyond.max():.0f} px outside {w}x{h}", lab))
        poly = Polygon(p)
        if poly.area <= 1e-6:
            out.append(issue(image, "POLY_ZERO_AREA", "", lab))
            continue
        if not poly.is_valid:
            out.append(issue(image, "POLY_INVALID", explain_validity(poly), lab))
        edges = np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1)
        if obj["geometry"] == "polygon" and (len(p) < FEW_POINTS or edges.max() > MAX_EDGE_FRAC * edges.sum()):
            why = f"{len(p)} vertices" if len(p) < FEW_POINTS else f"longest edge {edges.max() / edges.sum():.0%} of perimeter"
            out.append(issue(image, "POLY_INCOMPLETE", why, lab))
    return out


def rasterize_obj(obj, h, w, s=1.0):
    m = np.zeros((max(int(h * s), 1), max(int(w * s), 1)), np.uint8)
    for p in obj["polys"]:
        if len(p) >= 3:
            cv2.fillPoly(m, [np.round(np.asarray(p) * s).astype(np.int32)], 1)
    for p in obj.get("holes", []):
        if len(p) >= 3:
            cv2.fillPoly(m, [np.round(np.asarray(p) * s).astype(np.int32)], 0)
    return m.astype(bool)


def shape_stats(obj, mask):
    """Area (pixels at mask scale), solidity (area / convex hull area), pieces, centroid."""
    area = int(mask.sum())
    if not area:
        return {"area": 0, "solidity": 0.0, "pieces": 0, "cx": math.nan, "cy": math.nan, "width": 0.0}
    n_lab, _ = cv2.connectedComponents(mask.astype(np.uint8))
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull = cv2.convexHull(np.vstack(cs))
    hull_area = max(cv2.contourArea(hull), 1.0)
    ys, xs = np.nonzero(mask)
    return {"area": area, "solidity": float(min(area / hull_area, 1.0)), "pieces": n_lab - 1,
            "cx": float(xs.mean()), "cy": float(ys.mean()), "width": float(xs.max() - xs.min() + 1)}


def pair_issues(objects, masks, image):
    """Repeated tooth numbers, duplicated masks and overlapping teeth within one image."""
    out = []
    seen = {}
    for o in objects:
        if 1 <= o["tooth"] <= 32:
            seen.setdefault(o["tooth"], 0)
            seen[o["tooth"]] += 1
    for n, k in seen.items():
        if k > 1:
            out.append(issue(image, "TOOTH_REPEATED", f"tooth number {n} used for {k} different objects", str(n)))
    if len(objects) > MAX_TEETH:
        out.append(issue(image, "TOO_MANY_TEETH", f"{len(objects)} objects"))
    if len(masks) < 2:
        return out
    flat = np.stack([m.ravel() for m in masks]).astype(np.float32)
    inter = flat @ flat.T
    area = flat.sum(1)
    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            if inter[i, j] == 0 or not area[i] or not area[j]:
                continue
            u = area[i] + area[j] - inter[i, j]
            pair = f"{objects[i]['label']} & {objects[j]['label']}"
            if inter[i, j] / u >= DUP_MASK_IOU:
                out.append(issue(image, "MASK_DUPLICATE", f"{pair}: IoU {inter[i, j] / u:.2f}", objects[i]["label"]))
            elif objects[i]["tooth"] != objects[j]["tooth"] and inter[i, j] / min(area[i], area[j]) > OVERLAP_FRAC:
                out.append(issue(image, "MASK_OVERLAP", f"{pair}: {inter[i, j] / min(area[i], area[j]):.0%} of the "
                                 "smaller tooth", objects[i]["label"]))
    return out


def order_issues(stats, image):
    """Jaw and left-right order consistency of the tooth numbering.

    Universal numbering on a panoramic image (patient's right on the image left):
      upper jaw 1 -> 16 runs left to right; lower jaw 17 -> 32 runs right to left.
    stats: list of {"tooth", "cx", "cy", "width"} for valid single-labelled teeth.
    """
    out = []
    pts = [s for s in stats if 1 <= s["tooth"] <= 32 and not math.isnan(s["cx"])]
    up = [s for s in pts if s["tooth"] <= 16]
    lo = [s for s in pts if s["tooth"] > 16]
    tol = ORDER_TOL * float(np.median([s["width"] for s in pts])) if pts else 0.0
    if up and lo:
        # compare each tooth with the opposing teeth directly above / below it, not with one global line:
        # the occlusal plane curves upward towards the back of the mouth in a panoramic image
        flip = np.median([s["cy"] for s in up]) > np.median([s["cy"] for s in lo])  # image upside down
        reach = 3 * tol / ORDER_TOL if tol else 0.0                               # 1.5 median tooth widths
        for s in pts:
            opp = lo if s["tooth"] <= 16 else up
            near = sorted(opp, key=lambda o: abs(o["cx"] - s["cx"]))[:2]
            near = [o for o in near if abs(o["cx"] - s["cx"]) <= reach]
            if not near:
                continue
            ref = float(np.mean([o["cy"] for o in near]))
            wrong = (s["cy"] > ref) if (s["tooth"] <= 16) != flip else (s["cy"] < ref)
            if wrong:
                side = "below" if s["tooth"] <= 16 else "above"
                out.append(issue(image, "LABEL_JAW", f"tooth {s['tooth']} sits {side} the opposing teeth "
                                 f"{', '.join(str(o['tooth']) for o in near)}", str(s["tooth"])))
    for arch, sign in ((up, 1), (lo, -1)):
        arch = sorted(arch, key=lambda s: s["tooth"])
        for a, b in zip(arch, arch[1:]):
            if sign * (b["cx"] - a["cx"]) < -tol:
                out.append(issue(image, "LABEL_ORDER", f"tooth {a['tooth']} and {b['tooth']} are in the wrong "
                                 "left-right order", str(b["tooth"])))
    return out


def robust_z(values):
    v = np.asarray(values, float)
    med = np.median(v)
    mad = np.median(np.abs(v - med)) * 1.4826
    return (v - med) / mad if mad > 0 else np.zeros_like(v)


def outlier_issues(rows):
    """Dataset-level size/shape outliers, per tooth type. rows: per-object dicts with
    image, tooth, label, area_frac, solidity, pieces."""
    out = []
    by_type = {}
    for r in rows:
        if r["area_frac"] > 0 and 1 <= r["tooth"] <= 32:
            by_type.setdefault(tooth_type(r["tooth"]), []).append(r)
    for rs in by_type.values():
        if len(rs) < 8:
            continue
        za = robust_z([math.log(r["area_frac"]) for r in rs])
        zs = robust_z([r["solidity"] for r in rs])
        for r, a, s in zip(rs, za, zs):
            if a < -ROBUST_Z:
                out.append(issue(r["image"], "SIZE_SMALL", f"{r['area_frac']:.4%} of the image (z {a:.1f})", r["label"]))
            elif a > ROBUST_Z:
                out.append(issue(r["image"], "SIZE_LARGE", f"{r['area_frac']:.4%} of the image (z {a:.1f})", r["label"]))
            if (s < -ROBUST_Z and r["solidity"] < LOW_SOLIDITY) or r["pieces"] > 1:
                why = f"{r['pieces']} separate pieces" if r["pieces"] > 1 else f"solidity {r['solidity']:.2f} (z {s:.1f})"
                out.append(issue(r["image"], "SHAPE_IRREGULAR", why, r["label"]))
    return out


def near_duplicate_pairs(names, fps):
    """All pairs of images that look like re-exports of one scan: [(a, b, image sim, strip sim)]."""
    if len(fps) < 2:
        return []
    F = np.stack([f[0] for f in fps])
    T = np.stack([f[1] for f in fps])
    C, S = F @ F.T, T @ T.T
    iu = np.triu_indices(len(fps), 1)
    keep = (C[iu] >= NEAR_DUP_IMAGE) & (S[iu] >= NEAR_DUP_STRIP)
    return [(names[i], names[j], float(C[i, j]), float(S[i, j])) for i, j in zip(iu[0][keep], iu[1][keep])]
