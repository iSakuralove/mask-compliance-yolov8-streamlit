# 本地部署与开发

## 前置条件

- Python 3.11 或 3.12；Node.js 22.12+（22.x）、24.x 或 26+；pnpm 10+。Node 支持范围以 `frontend/package.json` 的 engines 为准。
- YOLO 权重与示例文件继续位于现有 Streamlit 子目录。
- 视频检测要求系统可执行 ffmpeg 与 ffprobe。
- PyTorch wheel 按本机 CPU/CUDA 及驱动单独选择；ONNX Runtime CUDA provider 也要针对同一设备验证。

## 安装

在仓库根目录创建项目环境：

    python3.12 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip

先按官方 PyTorch 安装页选择机器平台和 CPU/CUDA 版本安装 Torch 与 TorchVision，再执行：

    python -m pip install -r backend/requirements-dev.txt
    cd frontend
    pnpm install
    cp .env.example .env.local

基础需求安装 CPU 版 ONNX Runtime。需要 ONNX CUDA 时，移除 CPU 包后按该机器的 CUDA/驱动安装匹配的 onnxruntime-gpu；服务在 /api/v1/models 及 /api/v1/ready 报告实际已用设备。不能只凭 PyTorch 的 CUDA 状态推断 ONNX 也启用 CUDA。

## 开发运行

从仓库根目录启动 FastAPI，默认单进程模型执行器：

    MASK_DEVICE=cpu .venv/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --ws-max-size 10485760

另一个终端启动 Vite：

    cd frontend
    pnpm dev --host 127.0.0.1

打开 Vite 显示的 localhost 地址。代理会转发 /api 和 WebSocket。摄像头权限只在用户点击拍照/实时检测后申请；停止和离开页面会释放媒体轨道。检查 /api/v1/ready、/api/v1/models 和 /docs。

没有 GPU 时使用 MASK_DEVICE=cpu；GPU 主机用 MASK_DEVICE=auto 自动选择。MASK_DEVICE=cuda 只在实际加载对应 PyTorch/ONNX CUDA 后端成功时通过。

## 验证

从仓库根目录执行：

    .venv/bin/ruff check backend
    .venv/bin/python -m pytest backend/tests -q
    cd frontend
    pnpm run typecheck
    pnpm test
    pnpm run build

测试覆盖解析前上传准入与接收限额、实时帧协议、真实 FFmpeg 视频成功/取消/损坏与旋转朝向、推理队列容量和参数隔离；前端组件回归覆盖上传中离页、查询重试、失效任务恢复，以及按绘制帧统计 FPS。桌面浏览器与 CPU 冒烟证据见[功能记录](../features/frontend-backend-separation.md)。真实摄像头权限/断连、HTTPS 与 CUDA 仍需设备验收，移动端布局不在范围内。

图片使用点击检测时的参数；视频、拍照和实时摄像头在启动时固定参数。摄像头运行中调整侧栏不会更新当前会话，需停止并重新启动。

## 生产部署

同一 HTTPS 域名上由 Nginx 托管 frontend/dist；HTTP API 路径和 WebSocket 反代到后端单进程。反代需转发 Upgrade/Connection，限制单帧 10 MiB，WebSocket 空闲时间不少于 30 秒。生产 Uvicorn 不开 reload、不启多个 worker；多个 worker 各自加载模型且无法共享进程内视频任务。

当前无账户认证，仅适合本机/受控演示网络。公开部署前应完成访问控制、TLS、滥用限额和上传保护。进程内视频任务重启后丢失；文件在任务终态、到期与服务重启清理。

回滚继续使用原应用入口：

    streamlit run Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit/app.py

拆分版本不移动原权重、示例图和训练脚本。
