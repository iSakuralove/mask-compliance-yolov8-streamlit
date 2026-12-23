# Phase 1：模型契约冻结与推理核心抽离

本阶段已完成独立 Python 推理核心及可复现测试。最终完整执行为 **93 项测试通过、0 失败、0 错误、0 跳过**，另有 **25 项静态检查通过**。真实推理使用现有六张示例图片和既有三分类 `.pt` 权重。测试运行器将 OpenCV、PyTorch 的线程数限制为 1；该配置属于测试环境，不代表生产吞吐量验收。

实际依据是原应用源码、现有项目文档，以及 [已有功能审查报告](../.cache/review_detection/功能审查报告.md) 和同目录证据 JSON。该审计目录被 Git 忽略，其他机器可能没有这些历史文件。历史审计结论与本阶段新执行的结果分别标明。

本阶段没有实现 FastAPI、React 或 WebSocket，没有训练、导出或覆盖模型，没有运行数据集删除、重建、训练和全量评估脚本。`PRODUCT.md` 描述的最终前后端目标留待后续阶段。原 `app.py` 保持原样并通过 AppTest 冒烟验证。

## 1. 新增和修改的文件

| 文件 | 用途 |
| --- | --- |
| `config/model_contract.json` | 冻结正式权重路径、SHA-256、版本、输入尺寸、类别和坐标约定 |
| `mask_detection/model_contract.py` | `ModelContract`、不可变类别映射、文件和模型元数据校验 |
| `mask_detection/model_manager.py` | `ModelManager`、实际模型信息、设备选择、加载缓存和预测锁 |
| `mask_detection/inference_service.py` | `InferenceService.predict_image(image_bgr, conf, iou)` |
| `mask_detection/detection_result.py` | `Detection`、`DetectionResult`、`TimingMs` 和 Ultralytics 结果转换 |
| `mask_detection/annotation_renderer.py` | `AnnotationRenderer`、中文字体检查和三类独立颜色绘制 |
| `mask_detection/image_codec.py` | `ImageCodec`、JPG/PNG 解码、EXIF 校正、大小限制和 PNG 编码 |
| `mask_detection/errors.py` | 明确的契约、加载、推理、类别、图片和字体错误 |
| `mask_detection/__init__.py` | 独立核心包的公开接口 |
| `tests/conftest.py` | 六图真实推理、重复执行和逐图证据保存 |
| `tests/test_model_contract.py` | 契约异常、文件缺失、替换权重、模型加载失败测试 |
| `tests/test_detection_result.py` | 类别、置信度、原图坐标和独立统计测试 |
| `tests/test_image_codec.py` | 图片解码、EXIF、限制、BGR 和 PNG 测试 |
| `tests/test_inference_service.py` | 参数及推理失败的控制输入测试 |
| `tests/test_annotation_renderer.py` | 三类中文绘制、颜色、字体和尺寸测试 |
| `tests/test_real_inference.py` | 六图真实推理、模型契约、CPU 和两种并发阈值测试 |
| `tests/test_streamlit_smoke.py` | 未修改的 Streamlit 应用四种模式和摄像头关闭视图冒烟 |
| `pytest.ini` | 独立测试目录和测试标记 |
| `scripts/run_phase1_tests.py` | 统一执行、UTF-8 日志、JUnit、环境及文件保护校验 |
| `docs/phase1.md` | 本交付说明 |
| `reports/phase1/` | 初始保护记录、初步探针、失败轮次及最终完整测试证据 |

修改的原有文件仅为根目录 `README.md`（增加 Phase 1 入口）和 `.gitignore`（忽略 `.pytest_cache/`）。本次没有修改原应用、原工具、依赖文件、模型、示例图片、训练脚本、训练数据和评估素材。工作区原本存在的其他暂存/未跟踪改动未纳入本次实现。

## 2. 模块架构

```mermaid
flowchart LR
    Bytes[JPG / PNG 字节] --> Codec[ImageCodec]
    Codec --> BGR[原始尺寸 BGR 数组]
    BGR --> Service[InferenceService]
    Contract[ModelContract] --> Manager[ModelManager]
    Service --> Manager
    Manager --> YOLO[Ultralytics YOLOv8s .pt]
    YOLO --> Result[DetectionResult]
    Result --> JSON[JSON 结构]
    Result --> Renderer[AnnotationRenderer]
    BGR --> Renderer
    Renderer --> Output[同尺寸 BGR 标注图]
    Output --> PNG[ImageCodec.encode_png]
```

核心包只依赖 Python 标准库、NumPy、OpenCV、Pillow、PyTorch 和 Ultralytics，不导入 Streamlit、FastAPI、Starlette 或 pandas。输入解码、模型推理、结果转换与标注绘制各自独立，应用层可以按需要返回 JSON、原图或标注图。

`ModelManager` 使用实例内的 `RLock` 串行管理共享模型的加载、参数应用、推理和结果读取。模型对象被缓存，图片检测结果不缓存。统一服务对每次调用执行完整权重 SHA-256 校验，避免运行过程中替换同名权重仍被忽略。

## 3. 冻结模型契约

正式文件：`Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit/model/yolov8s_unified_3cls_best.pt`。

```text
SHA-256 = 7dc263b7f60c145660325637b2b20352495694ef0fc8a9d548edd54fa07e7e04
```

| 项目 | 冻结值 / 实际观测 |
| --- | --- |
| 契约 ID | `yolov8s-mask-3cls-pt-640-v1` |
| 文件大小 | 实际为 22,505,770 字节 |
| task | 实际加载为 `detect` |
| 检测头类别数 | 实际为 3 |
| 训练输入尺寸 | 权重 `train_args.imgsz` 实际为 640 |
| 推理输入 | 强制 `imgsz=640, rect=False`，实际预处理张量为 `(1, 3, 640, 640)` |
| 模型格式 | 实际预测 backend 为 `pt` |
| 权重 Ultralytics 版本 | 实际 checkpoint 为 `8.4.253`，契约固定该值 |
| 运行时 Ultralytics | 本次实际为 `8.4.253` |
| 运行时 PyTorch | 本次实际为 `2.14.0+cu126` |
| Python | 本次实际为 `3.12.3` |
| 主测试设备 | 实际为 `cuda:0` / NVIDIA GeForce RTX 3060 |
| CPU 补充测试 | 显式选择 `cpu`，实际结果记录为 `cpu` |

| ID | 英文类别 | 中文标签 | 绘制 RGB 颜色 |
| ---: | --- | --- | --- |
| 0 | `with_mask` | 已佩戴口罩 | `(34, 197, 94)` |
| 1 | `without_mask` | 未佩戴口罩 | `(239, 68, 68)` |
| 2 | `mask_weared_incorrect` | 佩戴不规范 | `(245, 158, 11)` |

加载时先检查本地文件存在及指纹，再由权重本身识别 task，检查 `model.names`、检测头类别数、训练输入尺寸和 checkpoint 版本。初始化执行真实预热，并从 predictor 读取实际设备和格式；自定义检测 predictor 在每次预处理后验证实际张量尺寸。初始化完成后再次检查文件指纹。

缺失、损坏、替换、类别不一致、错误 task、错误尺寸和不可用的显式 CUDA 设备都明确报错。未知类别在结果转换时抛出 `UnknownClassError`，没有“默认已佩戴”分支。核心只接受正式 `.pt` 候选，不寻找其他模型、不在 PT 和 ONNX 间切换。`device="auto"` 仅在可用 CUDA 与 CPU 之间选择设备；显式指定不可用 CUDA 时不回退。

## 4. 核心接口与结果

```python
from pathlib import Path
from mask_detection import (
    AnnotationRenderer, ImageCodec, InferenceService, ModelManager,
)

codec = ImageCodec()
manager = ModelManager(device="auto")
manager.load()  # 可在宿主启动时预加载，随后复用该实例
service = InferenceService(manager)

image_bgr = codec.read(
    "Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit/"
    "test_images/demo_incorrect_wear.png"
)
result = service.predict_image(image_bgr, conf=0.40, iou=0.45)
payload = result.to_dict()
annotated_bgr = AnnotationRenderer().render(image_bgr, result)
Path("mask_result.png").write_bytes(codec.encode_png(annotated_bgr))
```

`predict_image` 的输入是非空 `uint8`、HWC、三通道 BGR 的 NumPy 数组；`conf` 和 `iou` 必须是 `[0, 1]` 内的有限数值，不能为布尔值或字符串。默认参数为 `0.40` 和 `0.45`。返回的是不可变 `DetectionResult`，`to_dict()` 返回普通 JSON 可序列化结构。

| 字段 | 说明 |
| --- | --- |
| `image_width`, `image_height` | 传入 BGR 数组的原始宽高 |
| `detections` | 检测列表，每项含 `class_id`, `class_name`, `label_zh`, `confidence`, `bbox` |
| `bbox_format` | 固定为 `xyxy` |
| `bbox_coordinate_space` | 固定为 `original_image_pixels` |
| `summary` | `total` 和三个英文类别分别计数，零检测时仍保留三个零值 |
| `timing_ms` | `preprocess`, `inference`, `postprocess`, `total`，单位毫秒 |
| `device` | 实际 predictor 设备，例如 `cuda:0` 或 `cpu` |

`bbox = [x1, y1, x2, y2]` 使用原图像素单位的浮点几何边界：原点位于左上角，x 向右、y 向下，满足 `0 <= x1 < x2 <= image_width` 和 `0 <= y1 < y2 <= image_height`。不是归一化坐标，也不是 letterbox 后的 640 坐标。Ultralytics 已恢复到原图尺寸，转换层不会再次缩放；绘制时才将边界取整到可绘制像素。

使用 `ImageCodec` 时，“原图”是 EXIF 方向校正后传给服务的 BGR 数组。PNG/JPEG 解码默认限制为 20 MiB、25,000,000 像素。解码直接使用 Pillow 对应格式插件，绕开已安装 Ultralytics 对 `Image.open` 的 HEIF 自动安装补丁。PNG 编码保持 BGR 颜色和原图尺寸。

三类统计表示**检测框数量**，不表示跟踪后去重的唯一人数。`timing_ms.inference` 只表示模型阶段耗时；`total` 包含本次服务的参数校验、锁等待、权重指纹校验、推理和结果转换，不包括图片解码、绘制、HTTP 或浏览器传输。若首次调用前未 `manager.load()`，`total` 也包含首次加载和预热。不能把单次推理耗时倒数当作端到端 FPS。

中文字体优先复用原应用的 Windows 微软雅黑/黑体，并补充常见 Linux/macOS 字体路径。字体缺失或不包含所需汉字时抛出 `FontError`；可通过 `AnnotationRenderer(font_path=...)` 明确指定字体。本次实际字体为 `C:\Windows\Fonts\msyhbd.ttc`，`Microsoft YaHei / Bold`。

## 5. 实际测试与静态检查

完整证据：[最终测试报告](../reports/phase1/20261222T125502Z_19f764/report.md)、[机器可读报告](../reports/phase1/20261222T125502Z_19f764/report.json)、[JUnit](../reports/phase1/20261222T125502Z_19f764/junit.xml)。执行时间为 2026-12-22 12:55:02 UTC，pytest 实际测试耗时 6.15 秒。

| 类型 | 实际结果 | 证据 / 范围 |
| --- | --- | --- |
| 独立单元测试 | 82 项通过 | 实际执行的契约与控制输入测试，包括临时伪权重的损坏和替换；没有改动正式模型 |
| 真实模型集成测试 | 10 项通过 | 实际 `.pt` 加载、六图链路、三类覆盖、CPU 和两种并发阈值 |
| 原 Streamlit 冒烟 | 1 项通过 | 真实 AppTest；默认图片真实推理，其他页和摄像头关闭视图无异常 |
| 静态代码检查 | 25 项通过 | 17 个 Python 文件的语法编译 + 8 个核心模块的框架导入边界检查，单独记入 `static_checks` |
| 保护文件校验 | 通过 | 修改前、测试前、测试后 32 个应用/权重/样例/素材/脚本的完整 SHA-256 一致 |
| 训练文件保护 | 元数据校验通过 | 16,095 个文件的路径、大小和 `mtime_ns` 一致；不是全量内容哈希复核 |
| 现有依赖 | 版本保持一致 | `environment_before.json` / `environment_after.json`，没有执行安装或升级命令 |

六图统一参数为 `conf=0.40, iou=0.45, imgsz=640, rect=False`，每张均实际执行两次。重复比较允许置信度绝对误差 `1e-5` 和坐标绝对误差 `1e-3`；计数和类别必须一致。

| 图片 | 原图尺寸 | 已佩戴 | 未佩戴 | 不规范 | 模型推理 ms | 服务总耗时 ms | 重复执行 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `demo_crowd_mixed.png` | 400×267 | 7 | 3 | 0 | 6.434 | 32.414 | 通过 |
| `demo_incorrect_wear.png` | 510×287 | 2 | 1 | 2 | 6.897 | 25.184 | 通过 |
| `demo_mask_man.jpg` | 1920×1080 | 1 | 0 | 0 | 6.760 | 24.796 | 通过 |
| `demo_mask_woman.jpg` | 1920×1080 | 1 | 0 | 0 | 6.763 | 26.185 | 通过 |
| `demo_nomask_man.jpg` | 1920×1080 | 0 | 1 | 0 | 6.985 | 28.113 | 通过 |
| `demo_nomask_woman.jpg` | 1920×1080 | 0 | 1 | 0 | 7.224 | 25.949 | 通过 |

这些数字是实际检测输出，不是人工标注真值。该测试验证契约、结果结构和处理链路，不是模型精度评估，也不以文件名推断类别。

| 验收项 | 实际执行结果 | 静态检查的作用 |
| --- | --- | --- |
| 1. 模型加载 | 正式 PT 成功加载；CPU 也成功执行；临时损坏 PT 触发真实加载失败并明确报错 | 不能代替加载 |
| 2. 三分类映射 | 实际 `model.names`、检测头 3 类均符合冻结映射 | 导入边界不证明类别正确 |
| 3. 推理 | 六张均检测到目标，两个真实结果分别保留 | 不能代替推理 |
| 4. 原图坐标 | 六张所有 bbox 在各自原图宽高范围内；非法控制坐标被拒绝 | 不能代替坐标断言 |
| 5. 置信度 | 六张所有置信度在阈值至 1 范围内；非法控制值被拒绝 | 不能代替数值断言 |
| 6. 类别统计 | 六张按 class_id 独立核对三个计数；空结果也保留三个零值 | 不能代替统计核对 |
| 7. 中文绘制 | 六张实际绘制并保存 PNG；字体汉字覆盖检查及三色绘制测试通过 | 不能代替绘制 |
| 8. 输出尺寸 | 六张 PNG 解码后的尺寸与输入一致，像素与编码前完全一致 | 不能代替尺寸断言 |
| 9. 未知类别 | 真实六图没有未知 ID；控制输入 `-1/3/7/非整数/NaN/Inf` 明确报错 | 没有把代码阅读当作实际未知类别测试 |
| 10. 重复推理 | 六张相同参数各运行两次，类别、统计、置信度和框通过比较 | 不能代替重复执行 |

每张图的 JSON 保留两个完整结果、14 项布尔检查、源文件/输出 PNG 的 SHA-256、字体、实际网络尺寸和绘制耗时。中文标注 PNG 保留原尺寸，可在报告中点击查看。

复现命令（在仓库根目录，使用现有环境）：

```powershell
.\.venv\Scripts\python.exe scripts\run_phase1_tests.py --device auto
```

运行器每次创建新的时间戳证据目录，设置测试子进程的线程预算和 UTF-8 输出，不覆盖旧记录。只执行本阶段独立测试；没有调用旧的 `verify_app_ui.py`（该脚本会终止既有 Streamlit 进程）。也可直接运行 `python -m pytest tests`，但统一运行器会额外保存环境、源码指纹和文件保护记录。

第一轮全量执行失败记录仍保留：[恢复后的实际失败报告](../reports/phase1/20261222T124939Z_1f1f90/recovered_report.md)。该轮 JUnit 为 83 通过、3 失败、7 准备错误，出现 OpenCV/PyTorch 内存分配失败；原运行器还发生 GBK 日志编码错误。后续限制测试线程为 1、修复 UTF-8 输出后，完整 93 项通过。恢复报告没有补造当时未保存的 pytest 退出码或保护校验结果。

## 6. 未解决问题与适用范围

1. **模型精度没有重新验收。** 现有审计记录“不规范”样本不足、训练/验证存在精确重复，以及原评估指标的覆盖限制。本阶段没有复核全量标签、去重、重划分或重新评估，这些历史问题仍应在独立模型质量阶段处理。
2. **实际观察到跨类别重叠框。** `demo_incorrect_wear.png` 有“已佩戴”和“佩戴不规范”两框 IoU 约 0.909。核心保留原有按类别 NMS 的模型输出和三个独立计数，没有引入新的跨类别去重规则。因此统计是检测框数，不能宣称为唯一人数或无误判。
3. **资源与平台覆盖有限。** 完整通过基于本机 Windows、上述版本和 OpenCV/PyTorch 各 1 线程。首次运行出现的系统内存压力记录已保留；没有完成生产容量、长时间并发、Linux 字体或其他显卡验收。后续宿主应明确线程和队列预算。
4. **字体尚未随项目分发。** Windows 实际中文绘制通过；Linux/macOS 路径仅有代码支持，未在对应平台执行。部署时应提供具有分发许可的中文字体并显式指定路径。
5. **原 Streamlit 的历史缺陷保留。** 原应用仍有未知标签默认计入合规、合并两类展示、依赖文件含 `pytorch`、坏输入和视频生命周期等审计问题。新的独立核心已解决自身的类别契约、独立统计与图片输入路径，但没有把核心替换进 `app.py`，也没有修改旧分支。
6. **真实摄像头、视频与 UI 未在本阶段验收。** AppTest 不等于真实浏览器拍照、摄像头授权、上传视频或长时运行。Figma 图片检测和模型评估页面还没有在 React 中落地，本阶段不宣称已使用或还原这些设计。

## 7. 下一阶段 FastAPI 与前端接入建议

以下是接入建议，没有对应实现。

- 在 FastAPI 生命周期启动时创建一个 `ModelManager` 并预加载；契约或加载失败时不进入 ready 状态。所有请求复用同一个 `InferenceService`。
- HTTP 图片请求由适配层做上传大小和类型校验，再调用 `ImageCodec.decode → predict_image → to_dict/render`。建议提供模型信息、图片检测和 readiness 接口；Pydantic DTO 放在适配层，沿用本阶段字段与 xyxy 坐标约定。
- 同步推理放入有界工作队列或线程执行器，避免阻塞 ASGI 事件循环；保留共享实例的锁，控制线程和排队数。将图片/参数错误、模型不可用和内部推理失败分别转换为清晰 HTTP 错误。
- 图片检测成功后返回独立三类统计、真实设备和分阶段耗时；标注 PNG 可作为单独输出。评估接口读取已有可信评估报告，明确来源、数据集和是否属于本次实测。
- 后续 WebSocket 继续复用 `predict_image`；浏览器使用 `getUserMedia` 采集帧，适配层管理帧序号、背压和过期帧，不把 OpenCV 本机摄像头当作远程浏览器摄像头。
- 前端采用既定 `React + TypeScript + Vite`，组件优先使用已在 `PRODUCT.md` 记录的 shadcn/ui 与 Recharts。本次已联网读取 [shadcn/ui Vite 集成文档](https://ui.shadcn.com/docs/installation/vite) 和 [Chart 文档](https://ui.shadcn.com/docs/components/base/chart)：Vite 支持 React/TypeScript 模板，当前 Chart 基于 Recharts v3；本阶段没有安装前端依赖。
- 将 Figma 的**图片检测**和**模型评估**作为两个独立验收页面。先读取对应设计节点的布局、颜色、字体、间距和组件，再使用 Card、Button、Select、Slider、Table、Tabs、Chart 等组件落实；在 1920 桌面视口逐页核对截图。图片页保留原图/标注图、三个独立计数、真实检测明细与 PNG 下载；评估页使用真实报告和已有训练图，不用示例业务数字替代模型指标。
- 将字体、图标、样式和图片作为本地构建资源打包，满足现有离线演示要求。下一阶段独立制定前端和 API 的验收，不把本阶段 Python 测试当作页面设计验收。

本阶段交付到此结束。
