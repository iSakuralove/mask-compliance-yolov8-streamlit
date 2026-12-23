# 实时媒体性能优化

2026-12-23 按已确认的平衡方案完成：实时流程使用二进制帧上传、检测数据返回和浏览器标注。相同浏览器短视频基准从 **4.9 FPS 提升到 21.0 FPS**；45 秒循环采样完成 1014 帧，观察帧率为 **22.5 FPS**。代码和本机回归已完成，实体摄像头与用户验收仍待验证。

## 目标与修改范围

原实时流程在收到结果后才采集下一帧，并将请求周期补足到 100 ms；后端逐帧绘制、编码 PNG 和回传 Base64。目标是减少整帧编解码与传输，重叠浏览器采集和模型推理，保留正确的帧对应、三类统计和下载。

后端修改 `backend/stream.py`、`schemas.py`、`runtime.py`、`app.py` 和错误映射。前端修改实时 Hook、媒体工具、实时页面和共享结果类型/下载组件。增加协议回归、帧对应验证与浏览器基准脚本。图片与拍照继续复用已有图片接口。

本轮保留逐次完整权重 SHA-256 校验、共享模型预测锁、640×640 输入、现有精度和类别映射。没有训练、导出、修改权重或引入新的应用依赖。

## 核心实现

### 帧协议与对应关系

`WS /api/v1/stream` 建连返回 `ready`，包括 `frame_protocol="binary-v1"`、模型信息、图像字节上限及元数据头上限。客户端发送一条二进制消息：

```text
4 字节大端 JSON 头长度 | UTF-8 JSON 元数据 | JPG/PNG 图像字节
```

元数据示例为 `{"type":"frame","frame_id":0,"conf":0.4,"iou":0.45}`。头部最多 1024 字节，图像默认最多 5 MiB、200 万像素。编号必须为递增非负整数，阈值必须为有限的 0–1 数值。文本消息、错误长度、无效 UTF-8/JSON、非法图像及重复编号会返回错误。

成功返回 `{"type":"result","frame_id":0,"dropped_frames":0,"result":...}`。`result` 包含框、统计、实际模型与设备、参数和耗时，省去 `annotation`、`original`。HTTP 图片响应仍包含这两个字段。

浏览器复用两张采集画布：一张保留等待结果的提交帧，另一张采集并编码最新画面。最多发送一帧等待结果；结果返回后，在对应提交帧上绘制，随后发送已准备好的最新帧。JPEG 编码与服务推理重叠，待发旧帧可以被新帧替代。显示画布独立保存最近完成结果，PNG 仅在用户下载时编码。

视频回调按新画面采集，旧浏览器使用动画回调和视频时间去重。暂停、停止、切换输入或模型会取消回调并使旧连接结果失效。错误帧编号不会进入显示画布。

### 服务调度与指标

每个连接最多保留一个处理中帧和一个最新待处理帧，队列满时替换旧待处理帧。默认最多四个连接、两项工作进入服务。实时工作等待有界容量，HTTP 工作在容量已满时返回 429。

CPU 解码、图片绘制与编码采用有界线程调度；共享模型预测和模型切换使用同一个串行容量限制。返回结果使用该次预测取得的模型信息，避免绘图期间模型切换造成标注结果与模型名称错配。

`processing_ms.total` 为各处理阶段实际执行时间之和；`request_total` 包含容量、线程及推理等待，`queue_and_dispatch` 是两者之差。实时结果的 `render`、`encode` 为零。浏览器的完整帧耗时包含采集编码、待发等待、请求往返和绘制；FPS 使用最近两秒完成帧计算。

## 本次实测

环境为 Linux、RTX 3050 Laptop GPU、Python 3.11.14、Ultralytics 8.4.253、PyTorch 2.12.1+cu130、无界面 Chromium 149.0.7827.55。使用既有三分类 PT，batch=1、640×640 模型输入；同一张示例生成的 1280×720、30 FPS WebM，上传 JPEG 质量 0.9。对比均排除前两张完成帧。

| 指标 | 优化前 | 优化后 |
| --- | ---: | ---: |
| 观察帧数 / 时间 | 41 / 8.12 秒 | 170 / 8.05 秒 |
| 完成帧率 | 4.93 FPS | 21.00 FPS |
| 服务请求耗时中位数 | 61.58 ms | 37.88 ms |
| 模型推理中位数 | 13.16 ms | 12.37 ms |
| PNG 编码中位数 | 22.67 ms | 0 ms |
| 响应 JSON 字节中位数 | 1,182,670 | 1,085 |

帧率约为原来的 4.26 倍，响应 JSON 减少约 99.9%。模型推理数值变化属于运行波动，本轮收益来自流程优化。响应大小按 WebSocket 压缩前 JSON 计算，不能当作实际网络字节数。

随后单路循环同一视频观察 45.05 秒，完成 1014 帧：22.49 FPS，P95 帧间隔 51.60 ms，P95 服务请求耗时 41.08 ms，无页面错误。它验证短片循环与持续调度，不代表实体摄像头或长视频全场景验收。

证据：[对比汇总](../../reports/phase2/performance/comparison.json) · [优化前逐帧](../../reports/phase2/performance/stream-before.json) · [优化后逐帧](../../reports/phase2/performance/stream-after.json) · [持续采样](../../reports/phase2/performance/stream-sustained.json)。

## 验证与复现

本次执行结果：

- Python：111 项通过，包含真实六图 CPU 回归和新增二进制协议、非法输入、最新帧替换、四连接进展及资源上限测试。
- 真实 API：15 项通过，包含六图统计、GPU ONNX 切换并恢复 PT、图片 PNG 和新 WebSocket 协议。[记录](../../reports/phase2/api/20261223T051830Z/api-record.json)
- 浏览器：18 项通过，包含四页三种宽度、模拟摄像头、短视频、暂停恢复、停止释放、Canvas PNG/JSON 对应帧下载和模型切换。[记录](../../reports/phase2/ui/20261223T052322799953Z/ui-record.json)
- 帧对应：使用变化画面和 120 ms 延迟测试服务，验证显示像素对应提交 JPEG、最多一帧等待响应、暂停无后续绘制及错误编号拒绝。[记录](../../reports/phase2/performance/stream-frames.json)
- TypeScript/Vite 生产构建及 `git diff --check` 通过。

在已有项目环境中启动服务后运行：

```bash
.venv/bin/python -m pytest -q --inference-device cpu
.venv/bin/python scripts/verify_phase2_api.py
.venv/bin/python scripts/verify_phase2_ui.py --base-url http://127.0.0.1:8000 --verify-build --with-media
.venv/bin/python scripts/verify_stream_frames.py
```

生成与本次相同的基准视频，再记录浏览器吞吐量：

```bash
ffmpeg -hide_banner -loglevel error -y -loop 1 \
  -i Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit/test_images/demo_mask_man.jpg \
  -vf scale=1280:-2 -t 20 -r 30 -c:v libvpx-vp9 -b:v 800k -an /tmp/mask-stream-benchmark.webm
.venv/bin/python scripts/benchmark_stream.py --video /tmp/mask-stream-benchmark.webm \
  --seconds 45 --output /tmp/mask-stream-benchmark.json
```

浏览器验证和变化帧验证需要 Playwright Chromium，媒体生成需要 FFmpeg。基准脚本循环输入视频，记录完成帧和阶段耗时，不把单次 GPU 推理倒数作为 FPS。

## 环境处理与限制

本机已有 Noto 字体位于用户字体目录，渲染器增加该候选及 Arch 的 Noto 路径，并支持 `MASK_FONT_PATH`。历史评估清单记录的是 CRLF 字节指纹；Git 检出的 LF 文件内容与原始 JSON/CSV 数据一致，已固定快照换行为 LF 并重新计算清单指纹，继续执行完整字节校验。

项目 `.venv` 补齐 README 已列出的 Streamlit 和 GPU 版 ONNX Runtime；系统环境未修改。前后端需同步更新，旧 Base64 客户端需迁移到 `binary-v1`。输入帧率、CPU 编码、完整权重校验和目标硬件仍会影响实际帧率；实体摄像头、其他视频编码及公网部署尚未验收。
