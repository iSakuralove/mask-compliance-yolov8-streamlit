"""Read verified historical snapshots; never run training or evaluation here."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from pathlib import Path

from mask_detection import CLASS_NAMES, LABELS_ZH

from .settings import LEGACY_APP

ASSET_NAMES = (
    "unified_training_curves_cn.png", "before_after_comparison_cn.png",
    "unified_val_batch0_pred.jpg", "unified_confusion_matrix.svg",
    "unified_f1_curve.svg", "unified_pr_curve.svg", "unified_results.svg",
)


class EvaluationRepository:
    def __init__(self, data_dir: Path):
        self.data_dir = data_dir
        self.manifest = json.loads((data_dir / "sources.json").read_text(encoding="utf-8"))
        self.contents: dict[str, bytes] = {}
        for name, source in self.manifest["sources"].items():
            if Path(name).name != name:
                raise ValueError("评估来源清单包含非法文件名。")
            contents = (data_dir / name).read_bytes()
            if hashlib.sha256(contents).hexdigest() != source["sha256"] or len(contents) != source["size_bytes"]:
                raise ValueError(f"历史评估快照指纹不一致：{name}。")
            self.contents[name] = contents
        self.retrain = self._json("retrain_eval_report.json")
        self.benchmark = self._json("benchmark_report.json")
        self.datasets = self._json("dataset_summary.json")
        if self.datasets["classes"] != {str(key): name for key, name in CLASS_NAMES.items()}:
            raise ValueError("历史评估数据的三分类映射与当前契约不一致。")

    def _json(self, name: str) -> dict:
        return json.loads(self.contents[name].decode("utf-8"))

    def training_series(self) -> list[dict]:
        columns = {
            "epoch": "epoch", "time": "elapsed_s",
            "metrics/precision(B)": "precision", "metrics/recall(B)": "recall",
            "metrics/mAP50(B)": "map50", "metrics/mAP50-95(B)": "map50_95",
            "train/box_loss": "train_box_loss", "train/cls_loss": "train_cls_loss",
            "train/dfl_loss": "train_dfl_loss", "val/box_loss": "val_box_loss",
            "val/cls_loss": "val_cls_loss", "val/dfl_loss": "val_dfl_loss",
        }
        rows = csv.DictReader(io.StringIO(self.contents["training_results.csv"].decode("utf-8")))
        series = []
        for row in rows:
            row = {key.strip(): value for key, value in row.items()}
            point = {target: float(row[source]) for source, target in columns.items()}
            if not all(math.isfinite(value) for value in point.values()):
                raise ValueError("训练曲线记录含非有限数值。")
            point["epoch"] = int(point["epoch"])
            series.append(point)
        return series

    def evaluation(self, dataset: str, engine: str) -> dict:
        raw = self.retrain[f"{dataset}_{engine}"]
        split = self.datasets[dataset]
        return {
            "dataset": dataset, "engine": engine, "model": raw["model"],
            "images": split["images"], "boxes": split["total_boxes"],
            "metrics": {key: raw[key] for key in ("precision", "recall", "mAP50", "mAP50_95", "infer_ms")},
            "classes": [
                {
                    "class_id": key, "class_name": name, "label_zh": LABELS_ZH[key],
                    "boxes": split["boxes"][str(key)],
                    "metrics": raw["per_class"].get(name),
                }
                for key, name in CLASS_NAMES.items()
            ],
            "source": "retrain_eval_report.json", "execution_type": "historical_report",
        }

    def comparison(self) -> list[dict]:
        rows = []
        for engine, name, label in (
            ("pt", "自训高精度 YOLOv8s (.pt)", "PyTorch"),
            ("onnx", "自训导出部署 (.onnx)", "ONNX Runtime"),
        ):
            street, portrait = self.retrain[f"val_kaggle_{engine}"], self.retrain[f"test_naj_{engine}"]
            rows.append({
                "id": f"unified_{engine}", "label": name, "engine": label, "class_count": 3,
                "recommended": engine == "pt", "metric_name": "mAP@0.5",
                "street": {"value": street["mAP50"], "dataset": "val_kaggle", "images": 170},
                "portrait": {"value": portrait["mAP50"], "dataset": "test_naj", "images": 203},
                "infer_ms": street["infer_ms"], "source": "retrain_eval_report.json",
            })
        street, portrait = self.benchmark["kaggle_853_yolov8s_pt"], self.benchmark["naj_test_yolov8s_pt"]
        rows.append({
            "id": "baseline_pt", "label": "基线：开源 YOLOv8s (.pt)", "engine": "PyTorch", "class_count": 2,
            "recommended": False, "metric_name": "mAP@0.5",
            "street": {"value": street["mAP50"], "dataset": "kaggle_853", "images": 853},
            "portrait": {"value": portrait["mAP50"], "dataset": "test_naj", "images": 203},
            "infer_ms": street["infer_ms"], "source": "benchmark_report.json",
        })
        street, portrait = self.benchmark["kaggle_853_orig_7cls"], self.benchmark["naj_test_orig_7cls"]
        rows.append({
            "id": "original_7cls", "label": "基线：原仓库 YOLOv8n (.pt)", "engine": "PyTorch", "class_count": 7,
            "recommended": False, "metric_name": "F1",
            "street": {"value": street["overall"]["f1"], "dataset": "kaggle_853", "images": street["images"]},
            "portrait": {"value": portrait["overall"]["f1"], "dataset": "test_naj", "images": portrait["images"]},
            "infer_ms": None, "source": "benchmark_report.json",
        })
        return rows

    def asset_path(self, name: str) -> Path | None:
        if name not in ASSET_NAMES:
            return None
        path = LEGACY_APP / "assets" / "metrics" / name
        return path if path.is_file() else None

    def to_dict(self) -> dict:
        series = self.training_series()
        return {
            "execution_type": "historical_report", "hardware": {
                "gpu": self.retrain["gpu"], "cuda": self.retrain["cuda"],
            },
            "comparison": self.comparison(),
            "evaluations": [self.evaluation(split, engine) for split in ("val_kaggle", "test_naj") for engine in ("pt", "onnx")],
            "training": {"epochs": len(series), "elapsed_s": self.retrain["train_elapsed_s"], "series": series},
            "datasets": self.datasets, "provenance": self.manifest,
            "assets": [
                {"name": name, "url": f"/api/v1/evaluation/assets/{name}", "available": self.asset_path(name) is not None}
                for name in ASSET_NAMES
            ],
            "notes": [
                "本页读取已保存的历史报告，未在打开页面时重新训练或评估。",
                "街拍基线使用 853 张，自训使用 val_kaggle 170 张；F1 与 mAP 口径不同，不能作为同条件增益比较。",
                "test_naj 共 203 张，佩戴不规范标注为 0 框；其 100% mAP 不代表完整三分类验证。",
                "val_kaggle 的佩戴不规范标注仅 26 框；评估结果需结合样本规模理解。",
                "表中耗时为历史报告的街拍单帧推理值，不等于当前完整请求延迟或端到端帧率。",
            ],
        }
