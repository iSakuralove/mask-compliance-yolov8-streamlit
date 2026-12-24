# 最终融合三分类模型训练与验证说明

更新时间：2026-12-24

## 目标

本轮工作把三分类模型的多人场景识别能力与 hardcase 模型的遮挡专项能力合并到一个 YOLOv8s 检测模型中。模型输出固定为三类。

| 模型 ID | 含义 |
| ---: | --- |
| `0` | `with_mask`，正常佩戴真实口罩 |
| `1` | `without_mask`，未佩戴口罩，或口鼻被手、手机、衣物、围巾等非口罩物品遮挡 |
| `2` | `mask_weared_incorrect`，存在真实口罩但佩戴不规范 |

最终部署产物是一份固定输入为 `640×640` 的 ONNX 文件。浏览器和 ONNX Runtime 使用这份文件完成推理，生产入口不需要同时运行两个模型。

## 数据处理

### 原有三分类数据

`datasets/merged_mask_final_v3` 作为基础训练列表，包含 39,845 个训练列表项。它由 v4 多场景数据和 unified 三分类数据组成，其中 unified 数据按 4 倍重复，用于维持三分类覆盖和多人场景召回。

### MAFA 物品遮挡数据

本机已有 AnnotationMAFA 的完整图片压缩包和人工标注 CSV。脚本 `scripts/materialize_mafa_overlap_hardcases.py` 选取带有 `overlap with another object` 标记的 2,835 张图片，并按项目类别契约转换标签。

| AnnotationMAFA 原始类别 | 项目类别 |
| ---: | ---: |
| `0`，未佩戴 | `1`，`without_mask` |
| `1`，已佩戴 | `0`，`with_mask` |
| `2`，佩戴不规范 | `2`，`mask_weared_incorrect` |
| `3`，其他物品遮挡 | `1`，`without_mask` |

随后由 `scripts/materialize_overlap_balanced_dataset.py` 生成 `datasets/merged_mask_final_v4`。该数据集保留原有验证和测试清单，并将 2,835 张物品遮挡训练图片重复 2 次。最终训练列表包含 45,515 个列表项。

G 盘 `G:\TIM临时文件\真人照片_未佩戴口罩与非口罩遮挡_200张` 中的 200 张图片用于难负样本回归评测。该目录没有人脸框标签，遮挡组自动人脸检测也没有得到可用框，因此没有直接放入训练集。

### 数据质量核对

在 2026-12-24 对 MAFA 遮挡图片和既有数据的 45,397 个唯一图片文件做了 SHA-256 与感知图像摘要核对。发现 44 张新增图片与既有数据完全重复，其中 2 张对应既有 `val_v4` 图片。这个结果已经记录在交付说明中，最终指标解读会保留该数据重叠事实，不把这部分当作严格独立测试证据。

## 训练配置

训练入口是 `scripts/train_final_merged_v9.py`，它复用 `scripts/train_final_merged.py` 的训练和导出流程。

| 项目 | 实际配置 |
| --- | --- |
| 初始权重 | `runs_retrain/yolov8s_final_merged_v8/weights/best.pt` |
| 训练数据 | `datasets/merged_mask_final_v4/dataset.yaml` |
| 模型 | YOLOv8s detect |
| 输入尺寸 | `640` |
| batch | `8` |
| 最大轮数 | `8` |
| early stopping | `patience=3` |
| 优化器 | `AdamW` |
| 初始学习率 | `0.0001` |
| 最终学习率比例 | `lrf=0.05` |
| weight decay | `0.0005` |
| warmup | `1.0` 轮 |
| 余弦学习率 | 开启 |
| Mosaic、MixUp | 关闭 |
| workers | `0` |
| AMP | 开启 |
| 随机种子 | `42` |
| deterministic | 开启 |
| 训练设备 | CUDA `0` |

固定尺寸 letterbox 处理避免 Windows 训练过程中高分辨率图片触发 OpenCV 内存分配问题。v9 从 v8 的三分类融合权重继续微调，学习率降到 `0.0001`，新增真实物品遮挡样本用于修正 `with_mask` 误报。

## 版本调整记录

### unified 三分类模型

该模型具备完整三分类输出和多人场景基础能力，但在手、手机、衣物或围巾遮挡口鼻时容易把遮挡区域判成已佩戴口罩。

### hardcase v3

该模型针对非口罩遮挡做了专项优化，在 G 盘 200 张难负样本上的遮挡误报下降，但多人混合场景的检出数量和三分类覆盖不足。

### v7 与 v8 融合训练

v7 先把两类能力合并到同一份三分类训练数据中。v8 从 v7 继续训练，增加 unified 数据的权重，恢复多人场景召回，并确认 PT 与 ONNX 的难负样本输出一致。

### v9 物品遮挡微调

v9 在 v8 权重上加入 AnnotationMAFA 的真实物品遮挡框，并将这些样本映射到 `without_mask`。训练完成后以完整离线评测决定最终交付文件。

## 导出方式

训练脚本从 `best.pt` 导出 ONNX，使用以下固定参数。

```python
best_model.export(
    format="onnx",
    imgsz=640,
    opset=17,
    simplify=False,
    device=0,
)
```

导出文件应位于 `runs_retrain/yolov8s_final_merged_v9/weights/best.onnx`。部署副本位于 `Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit/model/yolov8s_final_merged_best.onnx`。两份文件的 SHA-256 必须一致。

## v9 实际结果

v9 在第 4 轮完成后触发 early stopping。最佳轮是第 1 轮，训练日志和导出摘要位于 `runs_retrain/yolov8s_final_merged_v9`。

| 轮次 | Precision | Recall | mAP50 | mAP50-95 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 79.95% | 86.14% | 84.71% | 54.62% |
| 2 | 79.78% | 85.50% | 84.27% | 54.21% |
| 3 | 81.14% | 86.69% | 84.63% | 54.44% |
| 4 | 80.13% | 85.29% | 84.63% | 53.94% |

最佳 PT 权重的 SHA-256 是 `f3682262769f3733896ebcfe7121c6147f8551e6d9b831c32df7debf915434b5`。最终 ONNX 的 SHA-256 是 `9a28fdc8814de0800481e860583472739f8d8d5ee76a2b75d009385f4d2773df`，文件大小为 44,722,570 字节。

| 评测集与引擎 | Precision | Recall | mAP50 | mAP50-95 |
| --- | ---: | ---: | ---: | ---: |
| v4 val，PT | 80.16% | 83.04% | 85.01% | 55.54% |
| unified holdout，PT | 80.53% | 73.90% | 78.44% | 51.65% |
| unified holdout，ONNX | 81.11% | 75.27% | 78.36% | 51.80% |
| Naj test，PT | 99.23% | 99.01% | 99.90% | 79.48% |
| Naj test，ONNX | 98.36% | 99.47% | 99.81% | 79.95% |

在 G 盘 200 张难负样本上，PT 和 ONNX 的结果完全一致。未佩戴组 `with_mask` 误报为 0/100，非口罩遮挡组误报为 12/100。v8 对应的非口罩遮挡误报为 17/100。多人街拍示例在 `conf=0.40` 下检出 9 框，其中 `with_mask` 为 6，`without_mask` 为 3，`mask_weared_incorrect` 为 0。

unified 留出集的 mAP50 从 v8 的 81.18% 变为 v9 的 78.44%。非口罩遮挡误报从 17/100 降到 12/100，v4 验证集 Recall 从 v8 的 80.35% 变为 v9 的 83.04%。最终选择 v9 是基于物品遮挡误报、三分类 v4 验证集和多人示例的综合结果。上述留出集下降和数据重复核对结果都保留在交付记录中。

## 验证命令

训练结束后，将 `scripts/evaluate_final_merged.py` 的 `RUN_DIR` 指向 v9，并运行完整评测。

```powershell
& 'F:\YOLO\.venv\Scripts\python.exe' 'scripts\evaluate_final_merged.py'
```

该脚本实际检查以下内容。

- v4 验证集的三分类 Precision、Recall、mAP50 和 mAP50-95
- unified 留出集的三分类指标
- Naj 独立测试集指标
- G 盘未佩戴组和非口罩遮挡组的 `with_mask` 误报图片数
- PT 与 ONNX 在难负样本上的分类框统计
- 内置多人街拍图在不同置信度阈值下的检出数量
- 导出模型的 SHA-256

前端静态验收使用以下命令。

```powershell
npm --prefix frontend ci
npm --prefix frontend test
npm --prefix frontend run build
python scripts/verify_static_ui.py --base-url http://127.0.0.1:4173/ --smoke-only
```

验收证据保存到 `reports/final_static_smoke/verification.json`。该文件只有在最终 ONNX 替换后重新执行才有效。

## 最终交付检查

- [x] v9 训练结束并生成 `best.pt`、`best.onnx` 和 `final_export_summary.json`
- [x] `evaluate_final_merged.py` 已指向 v9 并完成真实评测
- [x] 部署目录只使用最终融合 ONNX 作为默认生产模型
- [x] `config/model_catalog.json` 登记最终 ONNX 的真实 SHA-256
- [x] PT 与 ONNX 的类别映射均为三分类
- [x] 前端测试、构建和静态 WASM 推理验收通过
- [x] 训练、评测和部署文件的路径与哈希已记录
