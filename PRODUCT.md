# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users
- **首要用户**：项目演示者与评审观众（在 1920×1080 桌面显示器或答辩投影屏前操作与观看），核心任务是快速上传或切换测试照片，直观验证 YOLOv8s 三分类口罩合规检测的准确性、类别区分能力与 GPU 推理性能。
- **次要使用场景**：演示者或测试者在本地通过拍照、上传视频或调用本机摄像头验证连续媒体流检测，并在独立评估视图中核验重训前后的量化评测证据。
- 无需登录、无需多角色权限区分，面向单机/局域网单操作者即开即用。

## Product Purpose
提供一个独立、精致、可纯离线运行的 YOLOv8s 三分类口罩合规视觉检测 Web 控制台，替代原有 Streamlit 原型，清晰呈现「已佩戴口罩 / 未佩戴口罩 / 佩戴不规范」三类检测结果、实时推理状态以及重训前后的模型评测对比。

**成功标准**：
- 首屏进入即可高效完成照片上传或内置样本切换，直观看到原图与标注结果、三分类计数、推理耗时与目标明细。
- 切换 4 套模型权重（自训 `.pt` / 自训 `.onnx` / 开源基线 `.pt` / 原仓库基线 `.pt`）与调节 Confidence / IoU 阈值响应顺畅、状态清晰。
- 拍照、视频逐帧与本机摄像头实时流检测链路稳定，独立评估视图能清晰展示真实量化指标与训练曲线。
- 全程零外网依赖，在无外网环境下样式、图标、字体与全部交互保持完整。

## Positioning
区别于通用二分类口罩 Demo 或云端 SaaS 监控大屏，本系统聚焦「自训三分类（尤其区分露口鼻等佩戴不规范场景）+ PyTorch/ONNX 双引擎本地 GPU 推理 + 开源基线与重训模型同台可验证」的一体化离线检测控制台。

## Operating Context
- **运行环境**：本地 Windows/Linux 主机为主，1920×1080 桌面与投影屏幕为首要画幅，不适配手机端。
- **网络约束**：必须支持纯离线运行（答辩/报告厅断网场景），前端所有 CSS、字体、图标与静态资源必须本地打包，禁止运行时请求外网 CDN。
- **架构边界**：独立建立 `frontend/` 与 `backend/` 目录；前端采用 `React + TypeScript + Tailwind CSS + shadcn/ui + Recharts`，通过 HTTP API / WebSocket 连接 `FastAPI + OpenCV` 后端与 `YOLOv8s` 推理层。不保留原 Streamlit 应用作为兜底方案。

## Capabilities and Constraints
- **保留且仅包含以下 4 项核心能力（不扩展范围外功能）**：
  1. **图片检测（主演示）**：上传本地图片（JPG / PNG / JPEG）或切换内置 6 张测试示例图，展示原图与检测标注结果、三分类统计指标、单帧推理耗时/估算 FPS、检测明细列表及检测结果图 PNG 下载。
  2. **拍照检测（次要）**：调用浏览器摄像头即时拍照并完成三分类检测，输出对比图、统计指标与检测明细。
  3. **视频 / 摄像头实时检测（次要）**：支持上传本地视频（MP4 / MOV / AVI / M4V）逐帧推理播放，以及通过后端 OpenCV 选择摄像头设备号（0–5）开启实时视频流检测，实时显示帧率、推理耗时与各类人数统计。
  4. **模型训练与部署评估（独立辅助视图）**：展示重训前后跨数据集量化评测表、自训模型三分类精细指标、训练收敛曲线与重训对比可视化图表、街拍验证集真实批量预测图。
- **全局推理控制**：支持切换 4 套模型权重并展示对应引擎（PyTorch CUDA / ONNX Runtime CUDA / CPU 回退）与硬件设备信息，支持实时调节 `Confidence`（0.10–0.95，默认 0.40）与 `IoU`（0.10–0.90，默认 0.45）。
- **明确不做**：不做历史检测记录/违规自动抓拍留档、不做合规率时序报告或大模型报告生成、不做同图双模型左右对比、不做登录与角色权限、不做移动端适配。

## Evidence on Hand
- **推理模型权重**（当前位于 `Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit/model/`）：
  - `yolov8s_unified_3cls_best.pt`（21.5 MB，推荐自训三分类 PyTorch，RTX 3060 重训 40 轮，街拍 `val_kaggle` mAP@0.5 = 86.82%，独立人像 `test_naj` mAP@0.5 = 100.0%，单帧 4.8 ms）
  - `yolov8s_unified_3cls_best.onnx`（42.7 MB，Opset 17 导出部署，街拍 mAP@0.5 = 86.45%，`test_naj` = 100.0%，单帧 7.6 ms）
  - `yolov8s_mask_best.pt`（重训前开源基线，街拍 mAP@0.5 = 6.24%，`test_naj` = 0.07%，单帧 4.7 ms）
  - `face_mask_model.pt`（原仓库 YOLOv8n 7 类反面基线，街拍 F1 = 3.34%，`test_naj` F1 = 18.09%，单帧 4.2 ms）
- **三分类精细实测数据**（`val_kaggle` 170 张 / 825 框）：
  - `with_mask`（591 框）：P 91.76% / R 95.09% / mAP@0.5 96.77% / mAP@0.5:0.95 68.78%
  - `without_mask`（208 框）：P 88.30% / R 78.37% / mAP@0.5 86.33% / mAP@0.5:0.95 55.46%
  - `mask_weared_incorrect`（26 框）：P 74.52% / R 76.92% / mAP@0.5 77.36% / mAP@0.5:0.95 52.97%
  - All（825 框）：P 84.86% / R 83.46% / mAP@0.5 86.82% / mAP@0.5:0.95 59.07%
- **内置测试示例图**（6 张，位于 `Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit/test_images/`）：`demo_crowd_mixed.png`、`demo_incorrect_wear.png`、`demo_mask_man.jpg`、`demo_mask_woman.jpg`、`demo_nomask_man.jpg`、`demo_nomask_woman.jpg`。
- **训练与评测图像素材**（位于 `Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit/assets/metrics/`）：`unified_training_curves_cn.png`、`before_after_comparison_cn.png`、`unified_val_batch0_pred.jpg`、`unified_confusion_matrix.svg`、`unified_f1_curve.svg`、`unified_pr_curve.svg`、`unified_results.svg`。
- **禁止编造**：不得虚构摄像头点位、虚构历史告警日志、虚构实时云端节点或未经实测的模型指标。

## Product Principles
1. **照片主舞台优先**：1920 宽屏的核心视觉重心永远服务于当前待检画面与检测框结果，控制项紧凑有序、不抢占画面空间。
2. **三分类语义绝对清晰**：「已佩戴」「未佩戴」「佩戴不规范」在图像标注、KPI 计数与明细表中保持一致且高辨识度的语义编码。
3. **离线确定性**：所有样式、字体、依赖与示例资源均本地化交付，无网络状态下无报错、无白屏、无样式回退。
4. **严格克制不加戏**：忠于确认的 4 项核心能力，不堆砌无关仪表盘装饰或伪造业务数据。
