import json
import os
import shutil
import time
from pathlib import Path

import torch

CACHE_DIR = Path(r"F:\YOLO\.cache")
os.environ["YOLO_CONFIG_DIR"] = str(CACHE_DIR / "ultralytics")
os.environ["TORCH_HOME"] = str(CACHE_DIR / "torch")
os.environ["MPLCONFIGDIR"] = str(CACHE_DIR / "matplotlib")
os.environ["TEMP"] = str(CACHE_DIR / "tmp")
os.environ["TMP"] = str(CACHE_DIR / "tmp")

TORCH_LIB_DIR = Path(torch.__file__).resolve().parent / "lib"
if TORCH_LIB_DIR.exists():
    os.environ["PATH"] = str(TORCH_LIB_DIR) + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(TORCH_LIB_DIR))

from ultralytics import YOLO

BASE_WEIGHTS = Path(r"F:\YOLO\datasets\akshar_webcam_mask\yolov8s.pt")
DATASET_DIR = Path(r"F:\YOLO\datasets\unified_mask_3cls")
TRAIN_YAML = DATASET_DIR / "dataset_train.yaml"
TEST_NAJ_YAML = DATASET_DIR / "dataset_test_naj.yaml"
RUNS_ROOT = Path(r"F:\YOLO\runs_retrain")
RUN_NAME = "yolov8s_unified_3cls"
APP_DIR = Path(r"F:\YOLO\Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit")
APP_MODEL_DIR = APP_DIR / "model"
APP_METRICS_DIR = APP_DIR / "assets" / "metrics"


def val_model(model_path: Path, yaml_path: Path, eval_name: str, batch: int = 16) -> dict:
    model = YOLO(str(model_path), task="detect")
    t0 = time.perf_counter()
    metrics = model.val(
        data=str(yaml_path),
        device=0,
        workers=0,
        batch=batch,
        project=str(RUNS_ROOT),
        name=eval_name,
        exist_ok=True,
        plots=True,
        verbose=False,
    )
    elapsed = time.perf_counter() - t0
    per_class = {}
    for pos, cls_idx in enumerate(metrics.box.ap_class_index):
        idx = int(cls_idx)
        cname = model.names.get(idx, str(idx))
        p, r, ap50, ap = metrics.box.class_result(pos)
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


def main():
    print(f"GPU: {torch.cuda.get_device_name(0)} | CUDA: {torch.version.cuda}")
    print(f"Base weights: {BASE_WEIGHTS}")
    print(f"Train YAML  : {TRAIN_YAML}")

    t_train_start = time.perf_counter()
    model = YOLO(str(BASE_WEIGHTS))
    model.train(
        data=str(TRAIN_YAML),
        epochs=40,
        patience=12,
        imgsz=640,
        batch=24,
        device=0,
        workers=0,
        cos_lr=True,
        close_mosaic=10,
        amp=True,
        seed=42,
        deterministic=True,
        project=str(RUNS_ROOT),
        name=RUN_NAME,
        exist_ok=True,
        plots=True,
        verbose=True,
    )
    train_elapsed = time.perf_counter() - t_train_start
    print(f"\n=== Training finished in {train_elapsed:.1f}s ({train_elapsed / 60:.2f} min) ===")

    run_dir = RUNS_ROOT / RUN_NAME
    best_pt_src = run_dir / "weights" / "best.pt"
    assert best_pt_src.exists(), f"Missing best.pt at {best_pt_src}"

    APP_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    APP_METRICS_DIR.mkdir(parents=True, exist_ok=True)

    dst_pt = APP_MODEL_DIR / "yolov8s_unified_3cls_best.pt"
    shutil.copy2(best_pt_src, dst_pt)
    print(f"Copied best.pt -> {dst_pt} ({dst_pt.stat().st_size / (1024**2):.2f} MB)")

    # Export to ONNX
    export_model = YOLO(str(dst_pt))
    exported_onnx = Path(
        export_model.export(format="onnx", imgsz=640, opset=17, simplify=False, device=0)
    )
    print(f"Exported ONNX -> {exported_onnx} ({exported_onnx.stat().st_size / (1024**2):.2f} MB)")

    # Copy training plots to Streamlit assets/metrics
    plot_map = {
        "results.png": "unified_results.png",
        "confusion_matrix_normalized.png": "unified_confusion_matrix.png",
        "BoxPR_curve.png": "unified_pr_curve.png",
        "BoxF1_curve.png": "unified_f1_curve.png",
        "PR_curve.png": "unified_pr_curve.png",
        "F1_curve.png": "unified_f1_curve.png",
    }
    for src_name, dst_name in plot_map.items():
        src_p = run_dir / src_name
        if src_p.exists():
            shutil.copy2(src_p, APP_METRICS_DIR / dst_name)

    # Evaluate new PT & ONNX on BOTH unseen splits
    report = {
        "gpu": torch.cuda.get_device_name(0),
        "cuda": torch.version.cuda,
        "train_elapsed_s": round(train_elapsed, 1),
        "pt_size_mb": round(dst_pt.stat().st_size / (1024**2), 2),
        "onnx_size_mb": round(exported_onnx.stat().st_size / (1024**2), 2),
    }

    print("\n=== Eval [1] val_kaggle (170 unseen crowd images, 825 faces, 3 classes) ===")
    report["val_kaggle_pt"] = val_model(dst_pt, TRAIN_YAML, "eval_val_kaggle_pt", batch=16)
    print("PT  :", json.dumps(report["val_kaggle_pt"], ensure_ascii=False))
    report["val_kaggle_onnx"] = val_model(exported_onnx, TRAIN_YAML, "eval_val_kaggle_onnx", batch=1)
    print("ONNX:", json.dumps(report["val_kaggle_onnx"], ensure_ascii=False))

    print("\n=== Eval [2] test_naj (203 unseen indoor portrait images, 204 faces) ===")
    report["test_naj_pt"] = val_model(dst_pt, TEST_NAJ_YAML, "eval_test_naj_pt", batch=16)
    print("PT  :", json.dumps(report["test_naj_pt"], ensure_ascii=False))
    report["test_naj_onnx"] = val_model(exported_onnx, TEST_NAJ_YAML, "eval_test_naj_onnx", batch=1)
    print("ONNX:", json.dumps(report["test_naj_onnx"], ensure_ascii=False))

    report_path = RUNS_ROOT / "retrain_eval_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved retrain evaluation report to: {report_path}")


if __name__ == "__main__":
    main()
