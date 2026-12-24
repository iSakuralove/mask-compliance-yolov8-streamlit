import io
import os
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT_DIR = Path(__file__).resolve().parent
WORKSPACE_CACHE = ROOT_DIR.parent / ".cache"
TMP_DIR = WORKSPACE_CACHE / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(WORKSPACE_CACHE / "ultralytics"))
os.environ.setdefault("TORCH_HOME", str(WORKSPACE_CACHE / "torch"))
os.environ.setdefault("TEMP", str(TMP_DIR))
os.environ.setdefault("TMP", str(TMP_DIR))

TORCH_LIB_DIR = Path(torch.__file__).resolve().parent / "lib"
if TORCH_LIB_DIR.exists():
    os.environ["PATH"] = str(TORCH_LIB_DIR) + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory"):
        os.add_dll_directory(str(TORCH_LIB_DIR))

from ultralytics import YOLO

st.set_page_config(
    page_title="基于 YOLOv8 的口罩佩戴检测系统（GPU 加速版）",
    page_icon="😷",
    layout="wide",
    initial_sidebar_state="expanded",
)

MODEL_OPTIONS = {
    "最终融合三分类 ONNX（推荐·单文件生产候选）": {
        "path": ROOT_DIR / "model" / "yolov8s_final_merged_best.onnx",
        "engine": "ONNX Runtime CUDA",
        "desc": "v9 融合多人场景与真实物品遮挡难例后的单文件 ONNX。v4 验证集 mAP@0.5 = 85.01%，200 张难负样本中未佩戴组误报 0/100、非口罩遮挡组误报 12/100。",
    },
    "YOLOv8s 自训三分类 PyTorch GPU（推荐·高精度 .pt）": {
        "path": ROOT_DIR / "model" / "yolov8s_unified_3cls_best.pt",
        "engine": "PyTorch CUDA",
        "desc": "本地 RTX 3060 合并多场景数据集重训 40 轮（21.5 MB），支持三分类（已佩戴/未佩戴/佩戴不规范），街拍验证集 mAP@0.5 = 86.82%，独立人像测试集 mAP@0.5 = 100.0%。",
    },
    "YOLOv8s 自训三分类 ONNX GPU（轻量化部署 .onnx）": {
        "path": ROOT_DIR / "model" / "yolov8s_unified_3cls_best.onnx",
        "engine": "ONNX Runtime CUDA",
        "desc": "由自训最佳权重导出的 ONNX Opset 17 部署模型（42.7 MB），脱离 PyTorch 训练框架直接以 ONNX Runtime GPU 推理，街拍 mAP@0.5 = 86.45%（无损导出）。",
    },
    "基线对比：开源 YOLOv8s 权重（重训前 .pt）": {
        "path": ROOT_DIR / "model" / "yolov8s_mask_best.pt",
        "engine": "PyTorch CUDA",
        "desc": "AksharKher-30 仓库原权重（仅 262 张单人自拍训练），多人街拍跨场景实测 mAP@0.5 仅 6.24%，可用于答辩现场直观对比重训提升。",
    },
    "基线对比：原仓库 YOLOv8n 权重（对比参考 .pt）": {
        "path": ROOT_DIR / "model" / "face_mask_model.pt",
        "engine": "PyTorch CUDA",
        "desc": "mendez-luisjose 原仓库 7 类权重（6.0 MB），存在类别标注偏差，用于反面基线对比。",
    },
}

DEMO_IMAGES = {
    "示例 1：多人街拍混合场景（戴口罩 + 未戴口罩）": ROOT_DIR / "test_images" / "demo_crowd_mixed.png",
    "示例 2：三分类综合场景（含佩戴不规范）": ROOT_DIR / "test_images" / "demo_incorrect_wear.png",
    "示例 3：近景正常佩戴口罩（男性）": ROOT_DIR / "test_images" / "demo_mask_man.jpg",
    "示例 4：近景正常佩戴口罩（女性）": ROOT_DIR / "test_images" / "demo_mask_woman.jpg",
    "示例 5：近景未规范佩戴 / 露出口鼻（男性）": ROOT_DIR / "test_images" / "demo_nomask_man.jpg",
    "示例 6：近景未佩戴口罩（女性）": ROOT_DIR / "test_images" / "demo_nomask_woman.jpg",
}

LABEL_MAP = {
    "Mask": ("已佩戴口罩", (34, 197, 94), "compliant"),
    "with_mask": ("已佩戴口罩", (34, 197, 94), "compliant"),
    "surgical": ("医用外科口罩", (34, 197, 94), "compliant"),
    "kn95": ("KN95 口罩", (34, 197, 94), "compliant"),
    "n95": ("N95 口罩", (34, 197, 94), "compliant"),
    "cloth": ("布口罩", (34, 197, 94), "compliant"),
    "No Mask": ("未佩戴口罩", (239, 68, 68), "non_compliant"),
    "without_mask": ("未佩戴口罩", (239, 68, 68), "non_compliant"),
    "mask_weared_incorrect": ("佩戴不规范", (245, 158, 11), "incorrect"),
}


def get_font(font_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    font_candidates = [
        Path(r"C:\Windows\Fonts\msyhbd.ttc"),
        Path(r"C:\Windows\Fonts\msyh.ttc"),
        Path(r"C:\Windows\Fonts\simhei.ttf"),
    ]
    for font_path in font_candidates:
        if font_path.exists():
            try:
                return ImageFont.truetype(str(font_path), font_size)
            except OSError:
                continue
    return ImageFont.load_default()


@st.cache_resource(show_spinner="正在加载 GPU 模型权重...")
def load_yolo_model(model_path_str: str) -> YOLO:
    loaded = YOLO(model_path_str, task="detect")
    warm_device = 0 if torch.cuda.is_available() else "cpu"
    loaded.predict(np.zeros((640, 640, 3), dtype=np.uint8), device=warm_device, verbose=False)
    return loaded


def get_device_info() -> tuple[int | str, str]:
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        cuda_ver = torch.version.cuda or "CUDA"
        return 0, f"{gpu_name} ({vram_gb:.0f} GB VRAM | CUDA {cuda_ver})"
    return "cpu", "CPU 模式（未检测到可用 CUDA）"


def draw_chinese_detections(
    rgb_image: np.ndarray,
    result,
) -> tuple[np.ndarray, list[dict], dict[str, int]]:
    pil_img = Image.fromarray(rgb_image)
    draw = ImageDraw.Draw(pil_img)
    img_w, img_h = pil_img.size
    scale_base = min(img_w, img_h)
    font_size = max(11, min(26, int(scale_base * 0.032)))
    line_width = max(2, min(4, int(scale_base * 0.005)))
    pad = 3 if scale_base < 450 else 5
    font = get_font(font_size)

    records: list[dict] = []
    summary = {"total": 0, "compliant": 0, "non_compliant": 0, "incorrect": 0}

    boxes = result.boxes
    if boxes is not None and len(boxes) > 0:
        for idx, box in enumerate(boxes, start=1):
            x1, y1, x2, y2 = [int(round(coord)) for coord in box.xyxy[0].tolist()]
            conf = float(box.conf[0].item())
            cls_id = int(box.cls[0].item())
            raw_label = str(result.names.get(cls_id, cls_id))
            cn_label, color, group = LABEL_MAP.get(
                raw_label, (raw_label, (59, 130, 246), "compliant")
            )

            summary["total"] += 1
            if group in summary:
                summary[group] += 1

            caption = f"{cn_label} {conf * 100:.1f}%"
            draw.rectangle([(x1, y1), (x2, y2)], outline=color, width=line_width)

            text_bbox = draw.textbbox((0, 0), caption, font=font)
            text_w = text_bbox[2] - text_bbox[0]
            text_h = text_bbox[3] - text_bbox[1]
            label_top = max(0, y1 - text_h - pad * 2)
            label_right = min(img_w, x1 + text_w + pad * 2)
            draw.rectangle(
                [(x1, label_top), (label_right, label_top + text_h + pad * 2)],
                fill=color,
            )
            draw.text((x1 + pad, label_top + pad - 2), caption, fill=(255, 255, 255), font=font)

            records.append(
                {
                    "序号": idx,
                    "识别结果": cn_label,
                    "原始类别": raw_label,
                    "置信度": f"{conf * 100:.1f}%",
                    "边界框 (x1, y1, x2, y2)": f"({x1}, {y1}, {x2}, {y2})",
                }
            )

    return np.array(pil_img), records, summary


def predict_rgb(
    model: YOLO,
    rgb_image: np.ndarray,
    conf_threshold: float,
    iou_threshold: float,
    device: int | str,
) -> tuple[np.ndarray, list[dict], dict[str, int], float]:
    bgr_image = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
    result = model.predict(
        source=bgr_image,
        conf=conf_threshold,
        iou=iou_threshold,
        device=device,
        verbose=False,
    )[0]
    infer_ms = float(result.speed.get("inference", 0.0))
    annotated_rgb, records, summary = draw_chinese_detections(rgb_image, result)
    return annotated_rgb, records, summary, infer_ms


def render_summary_metrics(summary: dict[str, int], infer_ms: float) -> None:
    fps_est = 1000.0 / infer_ms if infer_ms > 0 else 0.0
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("检测总人数", summary["total"])
    col2.metric("已佩戴口罩", summary["compliant"])
    col3.metric("未佩戴 / 不规范", summary["non_compliant"] + summary["incorrect"])
    col4.metric("GPU 推理耗时", f"{infer_ms:.1f} ms", f"≈ {fps_est:.0f} FPS")


device_id, device_banner = get_device_info()

st.title("😷 基于 YOLOv8 的口罩佩戴实时检测系统")
st.caption(
    f"硬件加速：{device_banner}  |  支持 PyTorch GPU (.pt) 与导出 ONNX GPU (.onnx) 双引擎本地化部署"
)

with st.sidebar:
    st.header("⚙️ 检测控制台")
    if torch.cuda.is_available():
        st.success(f"GPU 已启用：{torch.cuda.get_device_name(0)}")
    else:
        st.warning("当前未检测到 CUDA，已自动回退 CPU")

    selected_model_name = st.selectbox(
        "选择推理模型 / 部署格式",
        options=list(MODEL_OPTIONS.keys()),
        index=0,
    )
    model_meta = MODEL_OPTIONS[selected_model_name]
    st.caption(f"引擎：`{model_meta['engine']}`\n\n{model_meta['desc']}")

    st.divider()
    app_mode = st.radio(
        "选择演示功能",
        options=[
            "🖼️ 图片检测",
            "📷 拍照检测",
            "🎥 视频 / 摄像头实时检测",
            "📊 模型训练与部署评估",
        ],
    )

    st.divider()
    conf_threshold = st.slider("置信度阈值 (Confidence)", 0.10, 0.95, 0.40, 0.05)
    iou_threshold = st.slider("NMS 交并比阈值 (IoU)", 0.10, 0.90, 0.45, 0.05)

model_path = model_meta["path"]
if not model_path.exists():
    st.error(f"未找到模型文件：`{model_path}`")
    st.stop()

model = load_yolo_model(str(model_path))

if app_mode == "🖼️ 图片检测":
    left_ctrl, right_ctrl = st.columns([1.2, 1.8])
    with left_ctrl:
        demo_choice = st.selectbox("内置测试示例图", options=list(DEMO_IMAGES.keys()))
    with right_ctrl:
        uploaded_file = st.file_uploader(
            "或上传本地图片（JPG / PNG / JPEG）",
            type=["jpg", "jpeg", "png"],
        )

    if uploaded_file is not None:
        source_image = np.array(Image.open(uploaded_file).convert("RGB"))
        source_label = f"上传图片：{uploaded_file.name}"
    else:
        demo_path = DEMO_IMAGES[demo_choice]
        source_image = np.array(Image.open(demo_path).convert("RGB"))
        source_label = demo_choice

    annotated_img, records, summary, infer_ms = predict_rgb(
        model, source_image, conf_threshold, iou_threshold, device_id
    )

    render_summary_metrics(summary, infer_ms)
    st.divider()

    img_col1, img_col2 = st.columns(2)
    with img_col1:
        st.subheader("原始图像")
        st.image(source_image, caption=source_label, width="stretch")
    with img_col2:
        st.subheader("YOLOv8 检测结果")
        st.image(annotated_img, caption=f"引擎：{model_meta['engine']}", width="stretch")

    out_buf = io.BytesIO()
    Image.fromarray(annotated_img).save(out_buf, format="PNG")
    st.download_button(
        label="⬇️ 下载检测结果图 (PNG)",
        data=out_buf.getvalue(),
        file_name="mask_detection_result.png",
        mime="image/png",
    )

    st.subheader("检测明细")
    if records:
        st.dataframe(pd.DataFrame(records), width="stretch", hide_index=True)
    else:
        st.info("当前置信度阈值下未检测到人脸/口罩目标，可适当调低左侧置信度阈值。")

elif app_mode == "📷 拍照检测":
    st.info("点击下方按钮调用本机摄像头拍一张照片，系统将立即在 GPU 上完成口罩佩戴检测。")
    photo_file = st.camera_input("使用摄像头拍照")
    if photo_file is not None:
        captured_rgb = np.array(Image.open(photo_file).convert("RGB"))
        annotated_img, records, summary, infer_ms = predict_rgb(
            model, captured_rgb, conf_threshold, iou_threshold, device_id
        )
        render_summary_metrics(summary, infer_ms)
        col_a, col_b = st.columns(2)
        with col_a:
            st.image(captured_rgb, caption="拍摄原图", width="stretch")
        with col_b:
            st.image(annotated_img, caption="GPU 实时检测结果", width="stretch")
        if records:
            st.dataframe(pd.DataFrame(records), width="stretch", hide_index=True)

elif app_mode == "🎥 视频 / 摄像头实时检测":
    source_type = st.radio(
        "输入源选择",
        options=["上传本地视频文件", "调用本机摄像头（实时流）"],
        horizontal=True,
    )

    if source_type == "上传本地视频文件":
        video_file = st.file_uploader(
            "上传测试视频（MP4 / MOV / AVI）",
            type=["mp4", "mov", "avi", "m4v"],
        )
        if video_file is not None:
            tmp_video_path = TMP_DIR / f"uploaded_{int(time.time())}_{video_file.name}"
            tmp_video_path.write_bytes(video_file.read())
            start_video = st.button("▶️ 开始 GPU 逐帧检测", type="primary")
            if start_video:
                cap = cv2.VideoCapture(str(tmp_video_path))
                frame_placeholder = st.empty()
                stats_placeholder = st.empty()
                frame_idx = 0
                try:
                    while cap.isOpened():
                        ret, frame_bgr = cap.read()
                        if not ret:
                            break
                        frame_idx += 1
                        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                        annotated_rgb, _, summary, infer_ms = predict_rgb(
                            model, frame_rgb, conf_threshold, iou_threshold, device_id
                        )
                        frame_placeholder.image(annotated_rgb, width="stretch")
                        fps_now = 1000.0 / infer_ms if infer_ms > 0 else 0.0
                        stats_placeholder.markdown(
                            f"**当前帧**：{frame_idx} ｜ **已戴口罩**：{summary['compliant']} ｜ "
                            f"**未戴/不规范**：{summary['non_compliant'] + summary['incorrect']} ｜ "
                            f"**GPU 推理**：`{infer_ms:.1f} ms`（≈ {fps_now:.0f} FPS）"
                        )
                finally:
                    cap.release()
                    if tmp_video_path.exists():
                        tmp_video_path.unlink(missing_ok=True)
                st.success(f"视频检测完成，共处理 {frame_idx} 帧。")
    else:
        cam_index = st.number_input("摄像头设备编号", min_value=0, max_value=5, value=0, step=1)
        run_cam = st.toggle("🟢 开启摄像头实时检测", value=False)
        frame_placeholder = st.empty()
        stats_placeholder = st.empty()

        if run_cam:
            cap = cv2.VideoCapture(int(cam_index), cv2.CAP_DSHOW)
            if not cap.isOpened():
                cap = cv2.VideoCapture(int(cam_index))
            if not cap.isOpened():
                st.error("未能打开本机摄像头，请检查摄像头连接或权限设置。")
            else:
                try:
                    prev_time = time.time()
                    while run_cam:
                        ret, frame_bgr = cap.read()
                        if not ret:
                            st.warning("无法读取摄像头画面，已停止采集。")
                            break
                        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                        annotated_rgb, _, summary, infer_ms = predict_rgb(
                            model, frame_rgb, conf_threshold, iou_threshold, device_id
                        )
                        now = time.time()
                        real_fps = 1.0 / max(now - prev_time, 1e-6)
                        prev_time = now
                        frame_placeholder.image(annotated_rgb, width="stretch")
                        stats_placeholder.markdown(
                            f"**实时帧率**：`{real_fps:.1f} FPS` ｜ **GPU 推理**：`{infer_ms:.1f} ms` ｜ "
                            f"**已戴口罩**：{summary['compliant']} ｜ "
                            f"**未戴/不规范**：{summary['non_compliant'] + summary['incorrect']}"
                        )
                finally:
                    cap.release()

elif app_mode == "📊 模型训练与部署评估":
    st.subheader("1. 重训前后跨数据集量化评测对比（RTX 3060 GPU 实测）")
    deploy_df = pd.DataFrame(
        [
            {
                "模型版本": "自训高精度 YOLOv8s (.pt)",
                "推理引擎": "PyTorch 2.14.0+cu126",
                "类别数": "3 类（规范/未戴/不规范）",
                "街拍验证集 val_kaggle mAP@0.5": "86.82% (P=84.86% / R=83.46%)",
                "独立人像测试集 test_naj mAP@0.5": "100.0% (P=99.46% / R=100%)",
                "单帧 GPU 耗时": "4.8 ms",
            },
            {
                "模型版本": "自训导出部署 YOLOv8s (.onnx)",
                "推理引擎": "ONNX Runtime GPU 1.26.0",
                "类别数": "3 类（Opset 17 导出）",
                "街拍验证集 val_kaggle mAP@0.5": "86.45% (P=86.37% / R=81.76%)",
                "独立人像测试集 test_naj mAP@0.5": "100.0% (P=99.65% / R=100%)",
                "单帧 GPU 耗时": "7.6 ms",
            },
            {
                "模型版本": "基线：开源 YOLOv8s (.pt)",
                "推理引擎": "PyTorch 2.14.0+cu126",
                "类别数": "2 类（单域过拟合）",
                "街拍验证集 val_kaggle mAP@0.5": "6.24% (P=23.10% / R=8.76%)",
                "独立人像测试集 test_naj mAP@0.5": "0.07% (P=1.40% / R=1.06%)",
                "单帧 GPU 耗时": "4.7 ms",
            },
            {
                "模型版本": "基线：原仓库 YOLOv8n (.pt)",
                "推理引擎": "PyTorch 2.14.0+cu126",
                "类别数": "7 类（标注类别错乱）",
                "街拍验证集 val_kaggle mAP@0.5": "IoU≥0.5 综合 F1 = 3.34%",
                "独立人像测试集 test_naj mAP@0.5": "IoU≥0.5 综合 F1 = 18.09%",
                "单帧 GPU 耗时": "4.2 ms",
            },
        ]
    )
    st.dataframe(deploy_df, width="stretch", hide_index=True)

    st.subheader("2. 自训模型各类别精细指标（val_kaggle 170 张 / 825 个人脸框）")
    per_cls_df = pd.DataFrame(
        [
            {"类别": "已佩戴口罩 (with_mask)", "验证样本框数": 591, "Precision": "91.76%", "Recall": "95.09%", "mAP@0.5": "96.77%", "mAP@0.5:0.95": "68.78%"},
            {"类别": "未佩戴口罩 (without_mask)", "验证样本框数": 208, "Precision": "88.30%", "Recall": "78.37%", "mAP@0.5": "86.33%", "mAP@0.5:0.95": "55.46%"},
            {"类别": "佩戴不规范 (mask_weared_incorrect)", "验证样本框数": 26, "Precision": "74.52%", "Recall": "76.92%", "mAP@0.5": "77.36%", "mAP@0.5:0.95": "52.97%"},
            {"类别": "全类别宏平均 (All)", "验证样本框数": 825, "Precision": "84.86%", "Recall": "83.46%", "mAP@0.5": "86.82%", "mAP@0.5:0.95": "59.07%"},
        ]
    )
    st.dataframe(per_cls_df, width="stretch", hide_index=True)

    st.subheader("3. 训练收敛曲线与重训前后对比图")
    metrics_dir = ROOT_DIR / "assets" / "metrics"
    train_cn = metrics_dir / "unified_training_curves_cn.png"
    compare_cn = metrics_dir / "before_after_comparison_cn.png"
    if train_cn.exists():
        st.image(str(train_cn), caption="YOLOv8s 40 轮训练 Loss 与验证集 mAP 收敛曲线", width="stretch")
    if compare_cn.exists():
        st.image(str(compare_cn), caption="重训前后跨数据集泛化指标对比（开源基线 vs 自训 .pt vs 导出 .onnx）", width="stretch")

    st.subheader("4. 街拍验证集真实批量预测效果")
    val_pred_img = metrics_dir / "unified_val_batch0_pred.jpg"
    if val_pred_img.exists():
        st.image(str(val_pred_img), caption="val_kaggle 未见多人街拍样本批量预测结果", width="stretch")
