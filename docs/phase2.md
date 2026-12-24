# Phase 2 Web 控制台交付

本文保留 React + FastAPI 阶段的历史交付与验收记录。当前前端已采用纯静态浏览器推理，启动、部署和当前验证入口以 [纯静态改造说明](features/static-browser-inference.md) 为准。

控制台有三个页面，生产构建由 FastAPI 在同一地址提供页面、HTTP API 和 WebSocket。页面布局采用当前空间玻璃控制台设计。检测、设备状态和实时指标分别来自推理结果、服务状态和当前媒体帧。 [实施约束](phase2-surface-brief.md) · [设计规范](../DESIGN.md)

## 启动

已验证 Windows 运行环境为 Python 3.12.3、Node.js 24.21.0 和 npm 11.19.0。新机先在独立 Python 环境安装项目的 PyTorch、Ultralytics、OpenCV、Pillow 等推理依赖，再安装 Web 适配器依赖。现有项目环境已具备这些包时，可以直接构建和启动。 [原项目依赖说明](../README.md#2-安装依赖) · [Web 适配器依赖](../backend/requirements.txt)

~~~powershell
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
~~~

打开 [本地控制台](http://127.0.0.1:8000/#/image) 或 [API 文档](http://127.0.0.1:8000/docs)。开发时在另一个终端运行 `npm.cmd --prefix frontend run dev`，访问 5180 端口。Vite 会将 `/api` 的 HTTP 和 WebSocket 请求转发到 8000。生产运行直接使用已有构建，浏览器本地加载字体、图标、示例和 ONNX Runtime Web 的 WASM 资源。局域网 HTTPS 入口使用根目录的 `start_mask_console_lan.ps1 -Device cuda:0`。 [Vite 配置](../frontend/vite.config.ts) · [局域网启动脚本](../start_mask_console_lan.ps1)

服务启动时加载模型、校验本地历史报告并初始化中文渲染。默认设备为 `auto`，可用 `MASK_DEVICE=cpu` 或 `MASK_DEVICE=cuda:0` 指定。默认 OpenCV 和 PyTorch 各用 1 线程。浏览器摄像头需授权，在 `127.0.0.1`、`localhost` 或 HTTPS 下打开。 [运行设置](../backend/settings.py)

## 页面和接口

| 页面 | 操作和数据来源 |
| --- | --- |
| 图片检测 | 上传 JPG 或 PNG，切换六张内置示例，调节 Confidence 与 IoU，查看原图、检测图、三类统计和明细，下载 PNG 或 JSON。页眉可以选择服务端推理或浏览器本地推理。 |
| 拍照检测 | 浏览器采集照片。服务端模式经图片接口返回结果，浏览器模式在本机 ONNX Runtime Web 中完成推理。 |
| 实时媒体 | 服务端模式通过 WebSocket 发送采样帧，浏览器模式直接在本机处理视频帧。同一连接或本地任务同时最多等待一帧，界面显示实际完成帧数及处理帧率。 |

| 入口 | 数据 |
| --- | --- |
| `GET /api/v1/health`、`GET /api/v1/model` | 当前模型状态、契约、实际格式和设备，模型接口另返回三类定义。 |
| `GET /api/v1/models`、`POST /api/v1/model/select` | 九套模型目录、三代模型分组、SHA-256 校验状态、原始类别和运行时模型切换。切换会先完整加载校验，成功后才替换当前模型。 |
| `GET /api/v1/models/{model_id}/weights` | 为浏览器本地模式提供目录内的 ONNX 权重文件。当前只读取本地已核验文件，远程模型仓库拉取留到部署阶段。 |
| `POST /api/v1/telemetry/browser-inference` | 接收浏览器本地推理的模型、执行提供程序、成功状态、尺寸和耗时埋点，不接收图片内容。 |
| `GET /api/v1/samples`、`POST /api/v1/samples/{id}/predict` | 六个本地示例、阈值和推理结果。 |
| `POST /api/v1/predict/file` | Multipart 字段 `file`、`conf`、`iou`，默认阈值 0.40 / 0.45，返回 PNG 和结构化结果。 |
| `WS /api/v1/stream` | 建连返回 `ready`。客户端发送 `frame` 消息，携带递增的 `frame_id`、Base64 图像和阈值，服务返回同编号的 `result` 或 `error`。 |
| `GET /api/v1/evaluation` | 保留已有评测快照、训练曲线、素材和出处，当前控制台不提供评估页面入口。 |

FastAPI 默认推理使用 `yolov8s_unified_3cls_best.pt`、`detect` 和 640 输入，静态控制台默认使用 `final_merged_onnx`。模型目录另外包含同一三分类权重、难例专项 v3、二分类权重和七分类权重的 PT/ONNX 版本，并按原始模型、第一次训练模型、当前模型三组归档。九套权重都按 SHA-256、任务、输入尺寸和原始类别校验，预测结果统一映射为三种合规语义，同时返回原始类别 ID 与名称。检测结果提供原图像素 `[x1, y1, x2, y2]`、置信度、独立的三个类别计数、设备和耗时。计数单位为检测框，同一个人可能产生重叠框。历史评测数据继续由评估接口保留，页面当前不展示评估内容。街拍基线含 853 张图片，自训验证含 170 张。独立人像集第三类无标注，接口记录“未评估”。 [模型目录](../config/model_catalog.json) · [冻结契约](../config/model_contract.json) · [历史报告来源](../backend/data/sources.json) · [接口实现](../backend/app.py)

## 本轮实测

| 检查 | 结果和证据 |
| --- | --- |
| Python 回归 | 93 项通过，涵盖推理核心、真实六图、CPU 补测及原 Streamlit 冒烟。[JUnit](../reports/phase2/verification/20261223T005550167789Z/python-junit.xml) |
| HTTP 和 WebSocket | 14 项通过，包含六模型目录、切换到 `unified_onnx` 后真实街拍预测、切回默认 PT、未知模型 404、六图统计、无效输入响应、WebSocket 推理及重复帧编号校验。实际设备为 RTX 3060 / `cuda:0`。[API 记录](../reports/phase2/api/20261223T050547Z/api-record.json) |
| 生产服务与浏览器 | 17 项通过。下载文件实际读回校验，模型下拉切换 ONNX 并恢复 PT，键盘调节阈值实际触发推理，模拟摄像头拍照和实时传帧经过真实后端，上传短 WebM 实测通过。[浏览器记录](../reports/phase2/ui/20261223T050847527406Z/ui-record.json) |
| 六模型真实加载 | 六个目录项都在 `cuda:0` 上完成真实加载和一次街拍预测，PT / ONNX 都通过 `[1, 3, 640, 640]` 输入校验，二分类与七分类结果转换为三种语义。[模型目录记录](../reports/phase2/model-catalog/20261223T050542Z/model-catalog-record.json) |
| 浏览器本地推理 | 当前 Chrome 生产页面从服务端目录加载三分类和二分类 ONNX，页面均显示 `WebGPU 已启用`，真实图片输出 10 个和 2 个检测框，三类统计与坐标契约正常。禁用 WebGPU 的 Edge 实测回退为 `WASM CPU 已启用`，内置示例完成推理且没有页面错误。浏览器扩展未开放本地文件上传权限，本轮没有通过自动化文件选择器验证本地 ONNX 文件读取。 |
| 空间控制台和布局 | 图片、拍照和实时媒体三个页面在 1920、1440、760 宽度下无页面横向溢出，检测框、遥测和控制区保持可见。本轮使用下方 UI 验证命令完成检查。 |
| 构建及代码检查 | TypeScript 和 Vite 构建通过。干净目录安装和构建与工作区的 110 个输出文件逐字节一致。Python 静态编译通过。[构建记录](../reports/phase2/verification/20261223T005550167789Z/verification.json) |
| 保护文件 | 32 个保护文件的 SHA-256 与 Phase 1 记录一致，18 个 Phase 1 源码清单项一致，16,095 个训练文件的路径、大小及修改时间一致。[对比记录](../reports/phase2/verification/20261223T005550167789Z/verification.json) |

在生产服务运行时复现。浏览器检查使用 Microsoft Edge、Playwright 和 httpx。`--with-media` 使用 FFmpeg 把仓库示例临时编码为模拟摄像头输入和短 WebM，真实模型处理采集帧。

~~~powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts/verify_phase2_api.py
.\.venv\Scripts\python.exe scripts/verify_model_catalog.py --device cuda:0
.\.venv\Scripts\python.exe scripts/verify_phase2_ui.py --base-url http://127.0.0.1:8000 --verify-build --with-media
~~~

本机浏览器收到的 HTML 含由 Kaspersky 注入的外部脚本，直接读取 FastAPI 根路径的响应与 Vite 构建逐字节一致。测试拦截了外部网络请求，三个页面与媒体操作均正常。共享 `.venv` 的 `pip check` 列出 19 项涉及其他工具包的依赖冲突。本轮使用既有环境实测，未调整已安装版本。验证命令会在本机 `reports/phase2/ui/` 生成记录。 [环境检查](../reports/phase2/verification/20261223T005550167789Z/verification.json)

覆盖范围为本机 Windows、Edge、浏览器模拟摄像头和短 WebM。实体摄像头、长视频、其他视频编码、Linux 及公网部署仍待实测。模型精度沿用历史评测，当前控制台不包含模型评估页面。
