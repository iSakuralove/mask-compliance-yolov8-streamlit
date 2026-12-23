"""可信模型和演示素材白名单；客户端不接收或提交本机文件路径。"""

from __future__ import annotations

MODELS = {
    "unified-pt": {
        "name": "YOLOv8s 自训三分类 · PyTorch",
        "filename": "yolov8s_unified_3cls_best.pt",
        "format": "pt",
        "description": "推荐模型，识别已佩戴、未佩戴和佩戴不规范。",
    },
    "unified-onnx": {
        "name": "YOLOv8s 自训三分类 · ONNX",
        "filename": "yolov8s_unified_3cls_best.onnx",
        "format": "onnx",
        "description": "自训权重的 ONNX 导出，用于部署对比。",
    },
    "baseline-s": {
        "name": "开源 YOLOv8s · 重训前基线",
        "filename": "yolov8s_mask_best.pt",
        "format": "pt",
        "description": "用于对比重训前后的跨场景检测效果。",
    },
    "baseline-n": {
        "name": "原仓库 YOLOv8n · 七分类基线",
        "filename": "face_mask_model.pt",
        "format": "pt",
        "description": "原始七分类模型；未映射类别单列为未知。",
    },
}

EXAMPLES = {
    "crowd": ("多人街拍混合场景", "demo_crowd_mixed.png"),
    "incorrect": ("三分类综合场景", "demo_incorrect_wear.png"),
    "mask-man": ("近景男性正常佩戴", "demo_mask_man.jpg"),
    "mask-woman": ("近景女性正常佩戴", "demo_mask_woman.jpg"),
    "nomask-man": ("近景男性露出口鼻", "demo_nomask_man.jpg"),
    "nomask-woman": ("近景女性未戴口罩", "demo_nomask_woman.jpg"),
}

EVALUATION_ASSETS = {
    "training": ("训练收敛曲线", "unified_training_curves_cn.png"),
    "comparison": ("重训前后对比", "before_after_comparison_cn.png"),
    "predictions": ("街拍验证集预测", "unified_val_batch0_pred.jpg"),
}

# 沿用已知类别；未知标签不再默认视为合规。
LABELS = {
    "Mask": ("已佩戴口罩", "compliant"),
    "with_mask": ("已佩戴口罩", "compliant"),
    "surgical": ("医用外科口罩", "compliant"),
    "kn95": ("KN95 口罩", "compliant"),
    "n95": ("N95 口罩", "compliant"),
    "cloth": ("布口罩", "compliant"),
    "No Mask": ("未佩戴口罩", "non_compliant"),
    "without_mask": ("未佩戴口罩", "non_compliant"),
    "mask_weared_incorrect": ("佩戴不规范", "incorrect"),
}


def classify_label(raw_label: str) -> tuple[str, str]:
    """返回中文标签和统计分组；未见过的类别安全归入 unknown。"""
    return LABELS.get(raw_label, (raw_label, "unknown"))
