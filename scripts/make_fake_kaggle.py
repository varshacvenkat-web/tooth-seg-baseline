"""Make a small fake dataset in the Kaggle (Supervisely) layout, for a quick end-to-end smoke test
of reproduce.sh on a CPU (SMOKE=1). The numbers it produces mean nothing.

Writes d2/img (X-ray-like images), d2/masks_machine (label maps), d2/ann (Supervisely JSON
polygons), meta.json and obj_class_to_machine_color.json.

With "defects" as the third argument, known problems are planted for the dataset QA smoke test
(one per rule family; see PLANTED below). Never train on that copy.

    python scripts/make_fake_kaggle.py OUT [N] [defects]
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np

NAMES = ['13', '14', '15', '11', '12', '19', '20', '21', '22', '23', '24', '25', '27', '32', '16', '26', '17',
         '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '18', '28', '29', '30', '31', '13(polygon)']

# image index -> rule the QA must report for it
PLANTED = {"0.jpg": "IMG_CORRUPT", "1.jpg": "ANN_MISSING", "2.jpg": "DIM_MISMATCH", "3.jpg": "POLY_INVALID",
           "4.jpg": "POLY_OUTSIDE", "5.jpg": "TOOTH_REPEATED", "6.jpg": "LABEL_ORDER", "7.jpg": "SIZE_SMALL",
           "8.jpg": "POLY_INCOMPLETE", "9.jpg": "CLASS_UNKNOWN", "10.jpg": "MASK_OVERLAP",
           "12_copy.jpg": "DUP_FILE", "ghost.jpg": "IMG_MISSING"}


def obj(title, pts):
    return {"classTitle": title, "geometryType": "polygon",
            "points": {"exterior": np.asarray(pts).round(1).tolist(), "interior": []}}


def main(out="data/fake_kaggle", n=40, defects=""):
    out, n = Path(out), int(n)
    img_dir, mask_dir, ann_dir = out / "d2" / "img", out / "d2" / "masks_machine", out / "d2" / "ann"
    for d in (img_dir, mask_dir, ann_dir):
        d.mkdir(parents=True, exist_ok=True)
    (out / "obj_class_to_machine_color.json").write_text(json.dumps({n: [i + 1] * 3 for i, n in enumerate(NAMES)}))
    (out / "meta.json").write_text(json.dumps({"classes": [{"title": t, "shape": "polygon"} for t in NAMES]}))
    value = {int(n): NAMES.index(n) + 1 for n in NAMES if n.isdigit()}
    rng = np.random.default_rng(0)
    for k in range(n):
        h, w = 480, 960
        img = cv2.GaussianBlur(rng.integers(30, 80, (h, w)).astype(np.uint8), (0, 0), 2)
        m = np.zeros((h, w), np.uint8)
        objects = []
        for row, teeth in ((0, list(range(1, 17))), (1, list(range(32, 16, -1)))):
            for j, t in enumerate(teeth):
                if rng.random() < 0.1:
                    continue  # missing tooth
                x = 40 + j * 55 + int(rng.integers(-4, 5))
                y = 70 if row == 0 else 250
                axes = (20 + (6 if t in (1, 2, 3, 14, 15, 16, 17, 18, 19, 30, 31, 32) else 0), 75)
                cv2.ellipse(img, (x + 22, y + 80), axes, 0, 0, 360, int(rng.integers(150, 200)), -1)
                cv2.ellipse(m, (x + 22, y + 80), axes, 0, 0, 360, value[t], -1)
                objects.append(obj(str(t), cv2.ellipse2Poly((x + 22, y + 80), axes, 0, 0, 360, 10)))
                if rng.random() < 0.08:  # a bright "filling"
                    cv2.circle(img, (x + 22, y + 60 if row == 0 else y + 100), 12, 250, -1)
        cv2.putText(img, f"0{k % 9 + 1}/07/2018 {k:02d}:12", (20, h - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, 255, 1)
        cv2.imwrite(str(img_dir / f"{k}.jpg"), cv2.cvtColor(img, cv2.COLOR_GRAY2BGR))
        cv2.imwrite(str(mask_dir / f"{k}.png"), cv2.cvtColor(m, cv2.COLOR_GRAY2BGR))
        (ann_dir / f"{k}.jpg.json").write_text(json.dumps({"size": {"height": h, "width": w}, "objects": objects}))
    if defects:
        plant(img_dir, ann_dir)
    print(f"fake dataset: {n} images in {out}" + (f" with {len(PLANTED)} planted defects" if defects else ""))


def plant(img_dir, ann_dir):
    def load(k):
        return json.loads((ann_dir / f"{k}.jpg.json").read_text())

    def save(k, d):
        (ann_dir / f"{k}.jpg.json").write_text(json.dumps(d))

    (img_dir / "0.jpg").write_bytes(b"\xff\xd8\xff\xe0 not really a jpeg")        # IMG_CORRUPT
    (ann_dir / "1.jpg.json").unlink()                                            # ANN_MISSING
    d = load(2); d["size"] = {"height": 500, "width": 960}; save(2, d)           # DIM_MISMATCH
    d = load(3); d["objects"][0]["points"]["exterior"] = [[100, 100], [200, 200], [200, 100], [100, 200],
                                                          [150, 260], [90, 180], [60, 120], [80, 90]]
    save(3, d)                                                                   # POLY_INVALID (bow tie)
    d = load(4); d["objects"][0]["points"]["exterior"][3] = [-40, 20]; save(4, d)  # POLY_OUTSIDE
    d = load(5); o = json.loads(json.dumps(d["objects"][5]))
    o["points"]["exterior"] = [[x + 300, y + 170] for x, y in o["points"]["exterior"]]
    d["objects"].append(o); save(5, d)                                           # TOOTH_REPEATED
    d = load(6); a, b = d["objects"][1], d["objects"][9]
    a["classTitle"], b["classTitle"] = b["classTitle"], a["classTitle"]; save(6, d)  # LABEL_ORDER (swap)
    d = load(7); e = np.array(d["objects"][2]["points"]["exterior"], float)
    c = e.mean(0); d["objects"][2]["points"]["exterior"] = ((e - c) * 0.15 + c).round(1).tolist(); save(7, d)  # SIZE_SMALL
    d = load(8); e = d["objects"][3]["points"]["exterior"]
    d["objects"][3]["points"]["exterior"] = [e[0], e[len(e) // 4], e[len(e) // 2], e[len(e) // 2 + 2]]
    save(8, d)                                                                   # POLY_INCOMPLETE
    d = load(9); d["objects"][0]["classTitle"] = "tooth?"; save(9, d)           # CLASS_UNKNOWN
    d = load(10); e = np.array(d["objects"][4]["points"]["exterior"], float)
    d["objects"][4]["points"]["exterior"] = (e + [40, 0]).round(1).tolist(); save(10, d)  # MASK_OVERLAP
    shutil.copy(img_dir / "12.jpg", img_dir / "12_copy.jpg")                     # DUP_FILE
    shutil.copy(ann_dir / "12.jpg.json", ann_dir / "12_copy.jpg.json")
    (ann_dir / "ghost.jpg.json").write_text(json.dumps({"size": {"height": 480, "width": 960}, "objects": []}))  # IMG_MISSING


if __name__ == "__main__":
    main(*sys.argv[1:])
