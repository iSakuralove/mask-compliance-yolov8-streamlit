# 口罩合规视觉巡检系统（React + FastAPI + YOLOv8）

基于 **YOLOv8s** 的三分类口罩佩戴合规检测系统，支持 **已佩戴口罩 / 未佩戴口罩 / 佩戴不规范** 检测，提供 **React + TypeScript + Vite** 独立前端与 **FastAPI** 推理 API，并继续复用 **PyTorch (`.pt`)** 和 **ONNX Runtime (`.onnx`)** 权重。未知模型类别单列，不计入合规人数。

## 一、核心功能

当前新界面：`frontend/`；API 入口：`backend/app/main.py`。原 Streamlit 页面仍可独立运行，作为迁移期间的对照与回滚入口。
新界面面向桌面浏览器；移动端布局不在本次改造范围内。

- **图片检测**：内置 6 张多场景测试图，也支持上传本地 JPG / PNG 图片，输出检测框与明细统计。
- **拍照与实时摄像头**：由浏览器申请当前用户的摄像头，通过图片 API 或单帧在途 WebSocket 实时检测；服务停止/断线会释放摄像头。
- **视频检测**：后端限额后逐帧解码，支持进度、最近帧预览与取消；人数统计表示最近帧目标数，不做跨帧去重。
- **模型训练与部署评估**：内置重训前后跨数据集量化评测表、训练收敛曲线与街拍验证集预测图，支持在侧边栏一键切换对比 4 套模型权重。

## 二、仓库目录结构

```text
.
├── backend/app/                   # FastAPI、模型执行器、视频任务和错误契约
├── frontend/src/                  # React 检测界面、浏览器摄像头和 API 客户端
├── docs/api/                      # HTTP / WebSocket 接口契约
├── docs/arch/                     # 前后端边界与关键架构决策
├── docs/deploy/                   # 前后端分离部署步骤与验证
├── docs/features/                 # 已完成改造的交付记录
├── Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit/
│   ├── app.py                     # 旧版 Streamlit 入口（可回滚）
│   ├── utils.py                   # 工具函数
│   ├── model/                     # 推理权重（.pt / .onnx，已随仓库提交）
│   │   ├── yolov8s_unified_3cls_best.pt    # 推荐：自训三分类 PyTorch 权重（21.5 MB）
│   │   ├── yolov8s_unified_3cls_best.onnx  # 推荐：自训三分类 ONNX 权重（42.7 MB）
│   │   ├── yolov8s_mask_best.pt            # 基线对比：重训前开源 YOLOv8s
│   │   └── face_mask_model.pt              # 基线对比：原仓库 YOLOv8n
│   ├── test_images/               # 内置测试示例图
│   └── assets/metrics/            # 训练曲线与重训对比图
├── prepare_unified_dataset.py     # 多来源数据集统一清洗脚本
├── train_and_eval_yolov8s.py      # YOLOv8s 重训与 ONNX 导出脚本
├── benchmark_eval.py              # 模型量化基准评测脚本
├── verify_app_ui.py               # Streamlit 界面校验脚本
├── screenshots/                   # 界面实测截图
├── 项目执行总手册.md               # 团队整体执行手册
├── 团队48小时冲刺分工方案.md       # 9人分工方案
├── 答辩技术设计与模型重训说明文档.md
└── 阶段任务文档/                   # 五大方向分阶段任务书
```

> 注：`.venv/`、`.cache/`、`datasets/`、`runs_retrain/` 已在 `.gitignore` 中忽略；原始数据集、多人实拍视频与答辩 PPT 素材请通过团队网盘/群文件同步。

## 三、前后端分离版本地启动

需要 Python 3.11 或 3.12、Node.js 22.12+（22.x）、24.x 或 26+、pnpm 10+，视频检测另需 ffmpeg 和 ffprobe。先创建并激活项目环境，再在该环境中安装 Torch/TorchVision 和其他依赖。以下默认使用 CPU；GPU 主机将 Torch 安装命令替换为官方 PyTorch 安装选择器给出的命令：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r backend/requirements-dev.txt
cd frontend
pnpm install
cp .env.example .env.local
```

两个终端分别从仓库根目录启动 API 和 UI：

```bash
MASK_DEVICE=cpu .venv/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --ws-max-size 10485760
```

```bash
cd frontend && pnpm dev --host 127.0.0.1
```

摄像头在 localhost 或 HTTPS 下使用。默认 ONNX Runtime 为 CPU 版本；安装 CUDA PyTorch 不代表 ONNX provider 也启用 CUDA，需按目标 CUDA/驱动选择 `onnxruntime-gpu` 并检查 `/api/v1/models` 的实际设备。视频任务只在单个 API 进程内存在；生产不得多 worker 扩容。完整限制、反向代理、验证与回滚步骤见[本地部署文档](docs/deploy/local.md)。

开发验证命令（从仓库根目录执行）：`.venv/bin/ruff check backend`、`.venv/bin/python -m pytest backend/tests -q`；在 `frontend/` 执行 `pnpm run typecheck`、`pnpm test` 和 `pnpm run build`。架构边界见[架构说明](docs/arch/frontend-backend.md)，完整交付证据见[功能记录](docs/features/frontend-backend-separation.md)。

## 四、原版 Streamlit 快速启动（回滚/对照）

旧版原项目使用 **Python 3.12**（历史说明中的开发环境版本：`Python 3.12.3`）。此环境只用于独立启动旧 Streamlit 入口。

### 1. 克隆仓库并创建虚拟环境

```bash
git clone https://github.com/iSakuralove/mask-compliance-yolov8-streamlit.git
cd mask-compliance-yolov8-streamlit

# Linux / macOS
python3.12 -m venv .venv-legacy
source .venv-legacy/bin/activate
```

### 2. 安装依赖

> 注意：子目录原仓库遗留的 `requirements.txt` 中包含无效包名 `pytorch` 且缺少 `onnxruntime`，**请直接执行下方命令安装**：

- **有 NVIDIA GPU（推荐，支持 PyTorch CUDA + ONNX GPU）**：
  ```bash
  pip install --upgrade pip
  pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
  pip install streamlit ultralytics opencv-python onnxruntime-gpu pillow pandas numpy matplotlib scipy
  ```

- **无 GPU / 普通笔记本 CPU 调试**：
  ```bash
  pip install --upgrade pip
  pip install torch torchvision streamlit ultralytics opencv-python onnxruntime pillow pandas numpy matplotlib scipy
  ```

### 3. 启动 Web 应用

```bash
streamlit run Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit/app.py
```

浏览器打开终端提示的地址（默认 `http://localhost:8501`）即可使用。

> 根目录下的 `start_mask_demo.ps1` / `start_mask_demo.bat` 为本机 `F:\YOLO` 路径的快捷启动脚本，其他电脑请使用上面的 `streamlit run` 命令。

## 五、原版 Streamlit 部署说明（给负责部署的同学）

### 方式 A：Linux 云服务器部署（阿里云 / 腾讯云 / AutoDL 等）

1. 服务器无图形界面时可改用 `opencv-python-headless`（避免缺少 `libGL.so.1` 报错）；无 GPU 服务器安装 `onnxruntime`（CPU 版）即可。
2. 开放安全组端口（如 `8501`）并后台启动：
   ```bash
   nohup streamlit run Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit/app.py \
     --server.address 0.0.0.0 --server.port 8501 --server.headless true > streamlit.log 2>&1 &
   ```
3. **摄像头说明**：云端部署无法直接调用用户本机的 OpenCV 摄像头（`cv2.VideoCapture`）；线上演示请使用页面内的 **拍照检测（浏览器摄像头）**、**图片检测** 和 **视频检测**（若浏览器调用摄像头需 HTTPS，请配合 Nginx + SSL 证书或域名反代）。

### 方式 B：Streamlit Community Cloud

- 直接绑定本 GitHub 仓库，Main file path 填写：`Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit/app.py`。
- 部署前需先整理根目录或应用目录的 `requirements.txt`（把 `pytorch` 改为 `torch`，`opencv-python` 改为 `opencv-python-headless`，并补上 `onnxruntime`）。

## 六、团队 Git 协作规范

1. **分支约定**：
   - `main`：始终保持可运行、可部署的稳定版本。
   - 日常开发请各自切分支，例如 `dev-app`（界面/部署）、`dev-model`（模型重训/评测）、`docs-update`（文档整理）。
2. **标准提交流程**：
   ```bash
   # 1. 开始工作前先同步最新 main
   git checkout main
   git pull origin main

   # 2. 创建或切换到个人功能分支
   git checkout -b dev-app

   # 3. 修改代码后提交并推送
   git add <修改的文件>
   git commit -m "feat: 简述本次改动"
   git push -u origin dev-app
   ```
3. 推送后在 GitHub 提 Pull Request 合并到 `main`，避免多人直接硬推 `main` 产生冲突。
4. **切勿提交大体积临时文件**：数据集图片、训练中间权重（`runs_retrain/`）、虚拟环境（`.venv/`）不要提交进 Git。

## 七、前后端分离方案与当前契约

[前后端分离改造方案](docs/prd/frontend-backend-separation.md)、[API v1 契约](docs/api/mask-detection-v1.md)和[本地部署说明](docs/deploy/local.md)。代码已在方案分支实施；原权重、训练/数据整理脚本和旧 Streamlit 入口保留。
