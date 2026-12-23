# Phase 2 验收记录

| 证据 | 已执行内容 |
| --- | --- |
| [实时媒体性能优化](../../docs/features/realtime-stream-performance.md) | 二进制传帧、浏览器标注、短时对比及持续采样，含最新 Linux API、浏览器与帧对应证据。 |
| [HTTP 和 WebSocket](api/20261223T023421Z/api-record.json) | 四套模型均列出，切换到 `unified_onnx` 后完成真实预测并恢复 `unified_pt`，未知模型返回 404 且未改变当前模型，同时覆盖六图、错误响应、评估快照和 WebSocket。 |
| [四模型真实加载](model-catalog/20261223T022621Z/model-catalog-record.json) | 四套本地权重完成真实加载和街拍推理，校验 PT / ONNX 格式、640 输入、原始类别数和三语义映射。 |
| [生产浏览器验收（模型切换）](ui/20261223T015340566228Z/ui-record.json) | 17 项检查，新增模型下拉切换 ONNX、恢复 PT、页面错误和三种窗口宽度检查，含模拟摄像头和短 WebM。 |
| [Python JUnit](verification/20261223T005550167789Z/python-junit.xml) | 93 项回归测试。 |
| [几何、构建和文件校验](verification/20261223T005550167789Z/verification.json) | Figma 面板坐标对比、干净安装和工作区构建的文件指纹、保护文件及依赖检查。 |

## 1920 × 1080 页面与 Figma 对照

| 页面 | Figma 参考 | 生产截图 |
| --- | --- | --- |
| 图片检测 | [参考图](design/image-reference.png) | [检测结果](ui/20261223T005550167789Z/image-1920.png) |
| 模型评估 | [参考图](design/evaluation-reference.png) | [评估结果](ui/20261223T005550167789Z/evaluation-1920.png) |
| 拍照检测 | [参考图](design/camera-reference.png) | [初始状态](ui/20261223T005550167789Z/camera-1920.png) · [模拟拍照结果](ui/20261223T005550167789Z/camera-fake-device-result.png) |
| 实时媒体 | [参考图](design/live-reference.png) | [初始状态](ui/20261223T005550167789Z/live-1920.png) · [模拟摄像头推理](ui/20261223T005550167789Z/live-fake-device-result.png) |

模拟摄像头的输入由仓库街拍示例生成，推理由真实 YOLOv8s 权重执行。图片与拍照的页面标签定位基于返回的检测框，其 PNG 由后端生成。实时媒体的最新实现由浏览器绘制并在下载时生成 PNG，历史截图保留旧流程的证据。评估图片和训练曲线源自已归档的历史产物。 [示例图目录](../../Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit/test_images/) · [评估素材目录](../../Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit/assets/metrics/) · [来源清单](../../backend/data/sources.json)

首轮浏览器网络检查因本机环境向页面注入外部脚本而标记失败。随后核对了直接 HTTP 响应和浏览器接收的 HTML，在外部网络请求被拦截的条件下重跑验收。独立视觉首轮发现的标签重叠已修正，最终浏览器记录包含相邻标签不重叠和媒体按钮留在面板内的断言。 [首轮浏览器检查](ui/20261223T003059133674Z/ui-record.json) · [首轮视觉复核](design/fidelity-review-first-pass.md) · [最终浏览器检查](ui/20261223T005550167789Z/ui-record.json)
