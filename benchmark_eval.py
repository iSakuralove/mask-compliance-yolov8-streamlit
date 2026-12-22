import json
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch

CACHE_DIR = Path(r"F:\YOLO\.cache")
os.environ["YOLO_CONFIG_DIR"] = str(CACHE_DIR / "ultralytics")
os.environ["TORCH_HOME"] = str(CACHE_DIR / "torch")
os.environ["TEMP"] = str(CACHE_DIR / "tmp")
os.environ["TMP"] = str(CACHE_DIR / "tmp")

TORCH_LIB_DIR = Path(torch.__file__).resolve().parent / "lib"
if TORCH_LIB_DIR.exists():
    os.environ["PATH"] = str(TORCH_LIB_DIR) + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(TORCH_LIB_DIR))

from ultralytics import YOLO

MODEL_DIR = Path(r"F:\YOLO\Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit\model")
DATASET_DIR = Path(r"F:\YOLO\datasets")
RUNS_DIR = CACHE_DIR / "runs"


def convert_kaggle_voc_to_yolo(
    voc_root: Path,
    yolo_root: Path,
    incorrect_as_nomask: bool = True,
) -> dict:
    ann_dir = voc_root / "annotations"
    img_dir = voc_root / "images"
    out_img_dir = yolo_root / "images"
    out_lbl_dir = yolo_root / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    stats = {
        "images": 0,
        "raw_counts": {"with_mask": 0, "without_mask": 0, "mask_weared_incorrect": 0},
        "yolo_counts": {0: 0, 1: 0},
    }

    for xml_path in sorted(ann_dir.glob("*.xml")):
        tree = ET.parse(xml_path)
        root = tree.getroot()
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
        for obj in root.findall("object"):
            raw_name = obj.findtext("name").strip()
            if raw_name in stats["raw_counts"]:
                stats["raw_counts"][raw_name] += 1
            if raw_name == "with_mask":
                cls_id = 0
            elif raw_name == "without_mask":
                cls_id = 1
            elif raw_name == "mask_weared_incorrect":
                if incorrect_as_nomask:
                    cls_id = 1
                else:
                    continue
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
            lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw / img_w:.6f} {bh / img_h:.6f}")
            stats["yolo_counts"][cls_id] += 1

        if not lines:
            continue

        dst_img = out_img_dir / src_img.name
        if not dst_img.exists():
            os.link(src_img, dst_img)
        dst_lbl = out_lbl_dir / f"{src_img.stem}.txt"
        dst_lbl.write_text("\n".join(lines) + "\n", encoding="utf-8")
        stats["images"] += 1

    yaml_path = yolo_root / "dataset.yaml"
    yaml_path.write_text(
        f"path: {yolo_root.as_posix()}\n"
        "train: images\n"
        "val: images\n"
        "names:\n"
        "  0: Mask\n"
        "  1: No Mask\n",
        encoding="utf-8",
    )
    stats["yaml"] = str(yaml_path)
    return stats


def convert_coco_to_yolo(coco_split_dir: Path, yolo_root: Path) -> dict | None:
    ann_file = coco_split_dir / "_annotations.coco.json"
    if not ann_file.exists():
        return None
    coco = json.loads(ann_file.read_text(encoding="utf-8"))
    cat_map = {c["id"]: c["name"] for c in coco.get("categories", [])}
    print(f"COCO {coco_split_dir.name} categories:", cat_map)

    out_img_dir = yolo_root / "images"
    out_lbl_dir = yolo_root / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_lbl_dir.mkdir(parents=True, exist_ok=True)

    imgs_by_id = {im["id"]: im for im in coco.get("images", [])}
    anns_by_img: dict[int, list] = {}
    for ann in coco.get("annotations", []):
        anns_by_img.setdefault(ann["image_id"], []).append(ann)

    stats = {"images": 0, "raw_counts": {}, "yolo_counts": {0: 0, 1: 0}}
    for img_id, im in imgs_by_id.items():
        src_img = coco_split_dir / im["file_name"]
        if not src_img.exists():
            continue
        img_w = float(im["width"])
        img_h = float(im["height"])
        lines = []
        for ann in anns_by_img.get(img_id, []):
            raw = cat_map.get(ann["category_id"], "").lower()
            stats["raw_counts"][raw] = stats["raw_counts"].get(raw, 0) + 1
            if any(k in raw for k in ["without", "no_mask", "no mask", "nomask", "unmask", "incorrect", "improper"]):
                cls_id = 1
            elif any(k in raw for k in ["with_mask", "with mask", "mask", "masked"]):
                cls_id = 0
            else:
                continue
            x, y, bw, bh = ann["bbox"]
            if bw <= 1 or bh <= 1:
                continue
            xc = (x + bw / 2.0) / img_w
            yc = (y + bh / 2.0) / img_h
            lines.append(f"{cls_id} {xc:.6f} {yc:.6f} {bw / img_w:.6f} {bh / img_h:.6f}")
            stats["yolo_counts"][cls_id] += 1

        if not lines:
            continue
        dst_img = out_img_dir / src_img.name
        if not dst_img.exists():
            os.link(src_img, dst_img)
        (out_lbl_dir / f"{src_img.stem}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        stats["images"] += 1

    yaml_path = yolo_root / "dataset.yaml"
    yaml_path.write_text(
        f"path: {yolo_root.as_posix()}\n"
        "train: images\n"
        "val: images\n"
        "names:\n"
        "  0: Mask\n"
        "  1: No Mask\n",
        encoding="utf-8",
    )
    stats["yaml"] = str(yaml_path)
    return stats


def run_yolo_val(model_path: Path, yaml_path: str, run_name: str, batch: int = 16) -> dict:
    model = YOLO(str(model_path), task="detect")
    t0 = time.perf_counter()
    metrics = model.val(
        data=yaml_path,
        device=0,
        workers=0,
        batch=batch,
        project=str(RUNS_DIR),
        name=run_name,
        exist_ok=True,
        plots=False,
        verbose=False,
    )
    elapsed = time.perf_counter() - t0
    per_class = {}
    for cid in range(len(metrics.box.ap_class_index)):
        idx = int(metrics.box.ap_class_index[cid])
        cname = model.names.get(idx, str(idx))
        p, r, ap50, ap = metrics.box.class_result(cid)
        per_class[cname] = {
            "precision": round(float(p), 4),
            "recall": round(float(r), 4),
            "mAP50": round(float(ap50), 4),
            "mAP50_95": round(float(ap), 4),
        }
    return {
        "model": model_path.name,
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "infer_ms": round(float(metrics.speed.get("inference", 0.0)), 2),
        "elapsed_s": round(elapsed, 2),
        "per_class": per_class,
    }


def eval_face_mask_7class_binary(model_path: Path, img_dir: Path, lbl_dir: Path, conf: float = 0.25) -> dict:
    model = YOLO(str(model_path), task="detect")
    mask_classes = {"cloth", "kn95", "n95", "surgical", "with_mask", "Mask"}
    nomask_classes = {"without_mask", "mask_weared_incorrect", "No Mask"}

    tp = [0, 0]
    fp = [0, 0]
    fn = [0, 0]
    total_gt = [0, 0]
    pred_raw_dist: dict[str, int] = {}

    img_paths = sorted(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")) + list(img_dir.glob("*.jpeg")))
    for img_path in img_paths:
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue
        gts = []
        for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) == 5:
                c = int(parts[0])
                xc, yc, bw, bh = map(float, parts[1:])
                gts.append([c, xc - bw / 2, yc - bh / 2, xc + bw / 2, yc + bh / 2])
                total_gt[c] += 1

        res = model.predict(str(img_path), device=0, conf=conf, verbose=False)[0]
        ih, iw = res.orig_shape
        preds = []
        if res.boxes is not None and len(res.boxes) > 0:
            for box in res.boxes:
                raw_name = str(res.names[int(box.cls[0].item())])
                pred_raw_dist[raw_name] = pred_raw_dist.get(raw_name, 0) + 1
                pc = 0 if raw_name in mask_classes else 1
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                preds.append([pc, x1 / iw, y1 / ih, x2 / iw, y2 / ih, float(box.conf[0].item())])
        preds.sort(key=lambda x: x[5], reverse=True)

        matched_gt = set()
        for p in preds:
            best_iou = 0.0
            best_j = -1
            for j, g in enumerate(gts):
                if j in matched_gt or g[0] != p[0]:
                    continue
                ix1 = max(p[1], g[1])
                iy1 = max(p[2], g[2])
                ix2 = min(p[3], g[3])
                iy2 = min(p[4], g[4])
                inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                area_p = max(0.0, p[3] - p[1]) * max(0.0, p[4] - p[2])
                area_g = max(0.0, g[3] - g[1]) * max(0.0, g[4] - g[2])
                iou = inter / (area_p + area_g - inter + 1e-9)
                if iou > best_iou:
                    best_iou = iou
                    best_j = j
            if best_iou >= 0.5 and best_j >= 0:
                tp[p[0]] += 1
                matched_gt.add(best_j)
            else:
                fp[p[0]] += 1
        for j, g in enumerate(gts):
            if j not in matched_gt:
                fn[g[0]] += 1

    res_dict = {"model": model_path.name, "images": len(img_paths), "pred_raw_dist": pred_raw_dist}
    for cid, cname in [(0, "Mask"), (1, "No Mask")]:
        prec = tp[cid] / (tp[cid] + fp[cid] + 1e-9)
        rec = tp[cid] / (tp[cid] + fn[cid] + 1e-9)
        f1 = 2 * prec * rec / (prec + rec + 1e-9)
        res_dict[cname] = {
            "gt": total_gt[cid],
            "tp": tp[cid],
            "fp": fp[cid],
            "fn": fn[cid],
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
    tot_tp = sum(tp)
    tot_fp = sum(fp)
    tot_fn = sum(fn)
    all_p = tot_tp / (tot_tp + tot_fp + 1e-9)
    all_r = tot_tp / (tot_tp + tot_fn + 1e-9)
    res_dict["overall"] = {
        "precision": round(all_p, 4),
        "recall": round(all_r, 4),
        "f1": round(2 * all_p * all_r / (all_p + all_r + 1e-9), 4),
    }
    return res_dict


def main():
    report = {}
    yolov8s_pt = MODEL_DIR / "yolov8s_mask_best.pt"
    yolov8s_onnx = MODEL_DIR / "yolov8s_mask_best.onnx"
    orig_pt = MODEL_DIR / "face_mask_model.pt"

    # 1. Akshar Webcam Test Set (100 images)
    akshar_yaml = DATASET_DIR / "akshar_eval.yaml"
    akshar_yaml.write_text(
        "path: F:/YOLO/datasets/akshar_webcam_mask/data\n"
        "train: train/images\n"
        "val: test/images\n"
        "names:\n"
        "  0: Mask\n"
        "  1: No Mask\n",
        encoding="utf-8",
    )
    print("\n================ [1] Akshar Webcam Test Set (100 images) ================")
    report["akshar_test_yolov8s_pt"] = run_yolo_val(yolov8s_pt, str(akshar_yaml), "val_akshar_pt")
    print("YOLOv8s PT :", json.dumps(report["akshar_test_yolov8s_pt"], ensure_ascii=False))

    report["akshar_test_yolov8s_onnx"] = run_yolo_val(yolov8s_onnx, str(akshar_yaml), "val_akshar_onnx", batch=1)
    print("YOLOv8s ONNX:", json.dumps(report["akshar_test_yolov8s_onnx"], ensure_ascii=False))

    report["akshar_test_orig_7cls"] = eval_face_mask_7class_binary(
        orig_pt,
        DATASET_DIR / "akshar_webcam_mask" / "data" / "test" / "images",
        DATASET_DIR / "akshar_webcam_mask" / "data" / "test" / "labels",
    )
    print("Orig YOLOv8n:", json.dumps(report["akshar_test_orig_7cls"], ensure_ascii=False))

    # 2. Kaggle Face Mask 853 (Multi-person Crowd / Street, 4000+ faces)
    kaggle_voc = DATASET_DIR / "kaggle_face_mask_853"
    if (kaggle_voc / "images").exists() and len(list((kaggle_voc / "images").glob("*.*"))) >= 800:
        print("\n================ [2] Kaggle Face Mask 853 (Cross-Domain Crowd Benchmark) ================")
        k_yolo = DATASET_DIR / "kaggle_853_yolo_2cls"
        k_stats = convert_kaggle_voc_to_yolo(kaggle_voc, k_yolo, incorrect_as_nomask=True)
        print("Kaggle 853 converted stats:", json.dumps(k_stats, ensure_ascii=False))
        report["kaggle_853_stats"] = k_stats

        report["kaggle_853_yolov8s_pt"] = run_yolo_val(yolov8s_pt, k_stats["yaml"], "val_kaggle853_pt")
        print("YOLOv8s PT :", json.dumps(report["kaggle_853_yolov8s_pt"], ensure_ascii=False))

        report["kaggle_853_orig_7cls"] = eval_face_mask_7class_binary(
            orig_pt, k_yolo / "images", k_yolo / "labels"
        )
        print("Orig YOLOv8n:", json.dumps(report["kaggle_853_orig_7cls"], ensure_ascii=False))

    # 3. Najlatsabita COCO Dataset (Third Independent Benchmark)
    naj_dir = DATASET_DIR / "najlatsabita_coco"
    for split in ["test", "valid"]:
        if (naj_dir / split / "_annotations.coco.json").exists():
            print(f"\n================ [3] Najlatsabita COCO ({split}) ================")
            n_yolo = DATASET_DIR / f"najlatsabita_yolo_{split}"
            n_stats = convert_coco_to_yolo(naj_dir / split, n_yolo)
            if n_stats and n_stats["images"] > 0:
                print(f"Najlatsabita {split} stats:", json.dumps(n_stats, ensure_ascii=False))
                report[f"naj_{split}_stats"] = n_stats
                report[f"naj_{split}_yolov8s_pt"] = run_yolo_val(yolov8s_pt, n_stats["yaml"], f"val_naj_{split}_pt")
                print("YOLOv8s PT :", json.dumps(report[f"naj_{split}_yolov8s_pt"], ensure_ascii=False))
                report[f"naj_{split}_orig_7cls"] = eval_face_mask_7class_binary(
                    orig_pt, n_yolo / "images", n_yolo / "labels"
                )
                print("Orig YOLOv8n:", json.dumps(report[f"naj_{split}_orig_7cls"], ensure_ascii=False))

    out_json = DATASET_DIR / "benchmark_report.json"
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\nSaved full report to:", out_json)


if __name__ == "__main__":
    main()
