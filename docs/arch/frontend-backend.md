# 前后端分离架构

状态：首版架构，2026-12-22。需求背景与取舍见[改造方案](../prd/frontend-backend-separation.md)，接口字段见[API v1](../api/mask-detection-v1.md)。

## 系统边界

```mermaid
flowchart LR
    Browser[桌面浏览器：React + Vite] -->|图片 / 视频 HTTP| API[FastAPI]
    Browser <-->|JPEG 帧与结果 WebSocket| API
    Browser -->|getUserMedia 摄像头采集| Media[用户设备]
    API --> Jobs[进程内视频任务与 FFmpeg]
    API --> Runner[有界串行推理执行器]
    Jobs --> Runner
    Runner --> Models[YOLO .pt / ONNX 权重]
    API --> Assets[白名单示例与历史评测素材]
```

浏览器承担页面、设备摄像头、帧采集、Canvas 绘图和下载。FastAPI 负责输入校验、错误契约、资源读取、视频任务与推理调度；训练和数据整理脚本继续离线运行。模型及素材仍位于旧 Streamlit 目录，拆分首版不复制或迁移大文件。

## 模块职责

| 模块 | 负责 | 不负责 |
| --- | --- | --- |
| `frontend/src` | 桌面页面、检测参数、媒体采集、结果展示和文件导出 | 模型加载、可信输入校验、上传内容落盘 |
| `backend/app/main.py` | HTTP/WebSocket 路由、生命周期和统一错误 | 直接调用 YOLO 或页面渲染 |
| `backend/app/inference.py` | 模型白名单执行、预热、串行预测与分类统计 | 训练、模型下载、并发共享模型状态 |
| `backend/app/videos.py` | 有界任务、FFmpeg 解码、进度、取消和临时文件清理 | 跨进程任务持久化、跨帧人数跟踪 |
| `backend/app/catalog.py` | 模型、示例和评测资源白名单及类别映射 | 接受客户端路径 |
| 旧项目资源目录 | 模型权重、样例与历史评测图 | 新 API 入口或浏览器可遍历的静态目录 |

## 关键决策

| 决策 | 选择 | 原因与代价 |
| --- | --- | --- |
| 页面和推理拆分 | React + TypeScript + Vite，后端 FastAPI | 两端可独立构建；增加 Node 工具链和接口维护工作 |
| 模型并发 | 单个专用线程执行加载与推理，队列有界 | 避免 YOLO 实例共享状态和无界排队；吞吐受单模型执行速度限制 |
| 实时摄像头 | 浏览器 `getUserMedia`，WebSocket 每连接一帧在途 | 支持远程用户设备并防止旧帧积压；需要 localhost/HTTPS 与帧往返网络开销 |
| 视频任务 | 单进程内存状态，FFmpeg 子进程解码 | 便于首版部署并可取消；服务重启丢失任务，多 worker 不共享状态 |
| UI 目标 | 桌面浏览器 | 本次明确不做移动端布局；窄屏不属于验收范围 |
| 资源复用 | 继续引用旧目录的模型和素材 | 避免重复存储并保持旧演示可回滚；部署时需保留该目录 |

## 核心数据流

图片检测将文件和固定参数通过 HTTP 发送到 API；上传入口在解析表单前预留容量并限制收到的请求体，解码、校验后提交唯一推理执行器，返回原始尺寸坐标与结构化摘要，浏览器绘制并导出结果。

实时摄像头在用户主动启动后由浏览器采集 JPEG；客户端等待每帧结果后才发送下一帧，服务端以 `frame_id` 回传匹配检测。视频上传生成服务端临时文件和任务 ID，FFmpeg 按帧解码，逐帧排队推理；轮询返回状态、最新预览和同一帧的检测结果。

## 部署约束

- 开发使用 Vite 代理 `/api` 与 WebSocket；生产建议同源 HTTPS，Nginx 托管静态前端并反代单个后端进程。
- API 当前没有用户认证，只适合本地或受控演示网络；公开部署前必须补充访问控制和滥用防护。
- 进程内视频任务不能用于多 worker 或跨实例调度；权重和视频解码进程均占用服务端资源。
- CPU 已验证四套权重与 ONNX CPU provider；CUDA 和目标 GPU 兼容性尚未验证。
