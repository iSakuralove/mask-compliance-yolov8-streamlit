import json
import os
import random
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

DATASET_ROOT = Path(r"F:\YOLO\datasets")
KAGGLE_DIR = DATASET_ROOT / "kaggle_face_mask_853"
NAJ_DIR = DATASET_ROOT / "najlatsabita_coco"
OUT_DIR = DATASET_ROOT / "unified_mask_3cls"

CLASS_NAMES = {
    0: "with_mask",
    1: "without_mask",
    2: "mask_weared_incorrect",
}


def parse_kaggle_samples() -> list[dict]:
    samples = []
    ann_dir = KAGGLE_DIR / "annotations"
    img_dir = KAGGLE_DIR / "images"
    for xml_path in sorted(ann_dir.glob("*.xml")):
        root = ET.parse(xml_path).getroot()
        filename = root.findtext("filename")
        src_img = img_dir / filename
        if not src_img.exists():
            continue
        size = root.find("size")
        img_w = float(size.findtext("width"))
        img_h = float(size.findtext("height"))
        if img_w <= 0 or img_h <= 0:
            continue

        lines = []
        cls_set = set()
        counts = {0: 0, 1: 0, 2: 0}
        for obj in root.findall("object"):
            raw = obj.findtext("name").strip()
            if raw == "with_mask":
                cid = 0
            elif raw == "without_mask":
                cid = 1
            elif raw == "mask_weared_incorrect":
                cid = 2
            else:
                continue
            bnd = obj.find("bndbox")
            xmin = max(0.0, float(bnd.findtext("xmin")))
            ymin = max(0.0, float(bnd.findtext("ymin")))
            xmax = min(img_w, float(bnd.findtext("xmax")))
            ymax = min(img_h, float(bnd.findtext("ymax")))
            bw = xmax - xmin
            bh = ymax - ymin
            if bw <= 1 or bh <= 1:
                continue
            xc = (xmin + xmax) / 2.0 / img_w
            yc = (ymin + ymax) / 2.0 / img_h
            lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw / img_w:.6f} {bh / img_h:.6f}")
            cls_set.add(cid)
            counts[cid] += 1

        if lines:
            samples.append(
                {
                    "source": "kaggle_853",
                    "src_img": src_img,
                    "dst_stem": f"kaggle_{src_img.stem}",
                    "lines": lines,
                    "has_incorrect": 2 in cls_set,
                    "has_nomask": 1 in cls_set,
                    "counts": counts,
                }
            )
    return samples


def parse_naj_split(split_name: str) -> list[dict]:
    split_dir = NAJ_DIR / split_name
    ann_file = split_dir / "_annotations.coco.json"
    if not ann_file.exists():
        return []
    coco = json.loads(ann_file.read_text(encoding="utf-8"))
    cat_map = {c["id"]: c["name"].lower() for c in coco.get("categories", [])}
    imgs_by_id = {im["id"]: im for im in coco.get("images", [])}
    anns_by_img: dict[int, list] = {}
    for ann in coco.get("annotations", []):
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    samples = []
    for img_id, im in imgs_by_id.items():
        src_img = split_dir / im["file_name"]
        if not src_img.exists():
            continue
        img_w = float(im["width"])
        img_h = float(im["height"])
        if img_w <= 0 or img_h <= 0:
            continue
        lines = []
        counts = {0: 0, 1: 0, 2: 0}
        for ann in anns_by_img.get(img_id, []):
            raw = cat_map.get(ann["category_id"], "")
            if "no_mask" in raw or "without" in raw:
                cid = 1
            elif raw == "mask" or "with_mask" in raw:
                cid = 0
            else:
                continue
            x, y, bw, bh = ann["bbox"]
            if bw <= 1 or bh <= 1:
                continue
            x1 = max(0.0, x)
            y1 = max(0.0, y)
            x2 = min(img_w, x + bw)
            y2 = min(img_h, y + bh)
            nbw = x2 - x1
            nbh = y2 - y1
            if nbw <= 1 or nbh <= 1:
                continue
            xc = (x1 + x2) / 2.0 / img_w
            yc = (y1 + y2) / 2.0 / img_h
            lines.append(f"{cid} {xc:.6f} {yc:.6f} {nbw / img_w:.6f} {nbh / img_h:.6f}")
            counts[cid] += 1
        if lines:
            samples.append(
                {
                    "source": f"naj_{split_name}",
                    "src_img": src_img,
                    "dst_stem": f"naj_{split_name}_{img_id:05d}",
                    "lines": lines,
                    "counts": counts,
                }
            )
    return samples


def write_split(samples: list[dict], split_name: str) -> dict:
    img_out = OUT_DIR / "images" / split_name
    lbl_out = OUT_DIR / "labels" / split_name
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    totals = {"images": 0, "boxes": {0: 0, 1: 0, 2: 0}, "by_source": {}}
    for s in samples:
        src_img: Path = s["src_img"]
        dst_img = img_out / f"{s['dst_stem']}{src_img.suffix.lower()}"
        dst_lbl = lbl_out / f"{s['dst_stem']}.txt"
        if not dst_img.exists():
            try:
                os.link(src_img, dst_img)
            except OSError:
                shutil.copy2(src_img, dst_img)
        dst_lbl.write_text("\n".join(s["lines"]) + "\n", encoding="utf-8")
        totals["images"] += 1
        totals["by_source"][s["source"]] = totals["by_source"].get(s["source"], 0) + 1
        for cid in (0, 1, 2):
            totals["boxes"][cid] += s["counts"][cid]
    totals["total_boxes"] = sum(totals["boxes"].values())
    return totals


def main():
    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    rng = random.Random(42)
    kaggle_all = parse_kaggle_samples()

    # Stratified 80/20 split of Kaggle 853 so rare class 2 (mask_weared_incorrect) is balanced
    grp_inc = [s for s in kaggle_all if s["has_incorrect"]]
    grp_no = [s for s in kaggle_all if not s["has_incorrect"] and s["has_nomask"]]
    grp_mask = [s for s in kaggle_all if not s["has_incorrect"] and not s["has_nomask"]]

    kaggle_train, kaggle_val = [], []
    for grp in (grp_inc, grp_no, grp_mask):
        rng.shuffle(grp)
        n_val = max(1, int(round(len(grp) * 0.20)))
        kaggle_val.extend(grp[:n_val])
        kaggle_train.extend(grp[n_val:])

    naj_train = parse_naj_split("train")
    naj_test = parse_naj_split("test")

    train_samples = kaggle_train + naj_train
    summary = {
        "classes": CLASS_NAMES,
        "train": write_split(train_samples, "train"),
        "val_kaggle": write_split(kaggle_val, "val_kaggle"),
        "test_naj": write_split(naj_test, "test_naj"),
    }

    (OUT_DIR / "dataset_train.yaml").write_text(
        f"path: {OUT_DIR.as_posix()}\n"
        "train: images/train\n"
        "val: images/val_kaggle\n"
        "names:\n"
        "  0: with_mask\n"
        "  1: without_mask\n"
        "  2: mask_weared_incorrect\n",
        encoding="utf-8",
    )
    (OUT_DIR / "dataset_test_naj.yaml").write_text(
        f"path: {OUT_DIR.as_posix()}\n"
        "train: images/train\n"
        "val: images/test_naj\n"
        "names:\n"
        "  0: with_mask\n"
        "  1: without_mask\n"
        "  2: mask_weared_incorrect\n",
        encoding="utf-8",
    )
    (OUT_DIR / "dataset_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
