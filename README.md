# YOLOv8s 三分类口罩合规检测系统

React + FastAPI 控制台提供图片检测、拍照检测、实时媒体和模型评估。默认使用冻结的三分类 PyTorch 权重，也支持在运行时切换到已校验的 PT/ONNX 本地权重。浏览器本地模式使用 ONNX Runtime Web，优先 WebGPU，失败时回退 WASM CPU。所有模型结果都统一统计**已佩戴口罩、未佩戴口罩、佩戴不规范**，并保留原始模型类别。原 Streamlit 应用仍可单独启动，支持其既有的 PyTorch 和 ONNX 推理模式。

## 本地 Web 控制台

在已有项目 Python 环境中，从仓库根目录运行以下 PowerShell 命令。首次构建需要 Node.js，已验证版本为 Node.js 24.21.0 和 Python 3.12.3。

```powershell
npm.cmd --prefix frontend ci
npm.cmd --prefix frontend run build
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

等终端显示服务启动后，打开 [本地控制台](http://127.0.0.1:8000/#/image)。构建产物已存在时可以直接启动 Uvicorn。新环境依赖、开发模式和可复现验证见 [Phase 2 交付说明](docs/phase2.md)。

## 一、原 Streamlit 应用

主应用入口：`Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit/app.py`

- **图片检测**：内置 6 张多场景测试图，也支持上传本地 JPG / PNG 图片，输出检测框与明细统计。
- **拍照检测**：通过浏览器 `st.camera_input` 拍照并即时检测（本地与云端部署均可用）。
- **视频检测**：上传视频文件逐帧检测并统计结果。
- **摄像头实时检测**：本地通过 OpenCV 调用本机摄像头实时推理（显示 FPS、推理耗时与合规人数）。
- **模型训练与部署评估**：内置重训前后跨数据集量化评测表、训练收敛曲线与街拍验证集预测图，支持在侧边栏一键切换对比 4 套模型权重。

## 二、仓库目录结构

```text
.
├── Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit/
│   ├── app.py                     # Streamlit 主应用（相对路径，可直接跨机器运行）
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
├── config/model_catalog.json      # 六套可运行模型及 SHA-256 / 类别映射
├── mask_detection/                # 独立推理核心与模型切换支持
├── backend/                       # FastAPI / WebSocket 适配层
├── frontend/                      # React 控制台
├── screenshots/                   # 界面实测截图
├── 项目执行总手册.md               # 团队整体执行手册
├── 团队48小时冲刺分工方案.md       # 9人分工方案
├── 答辩技术设计与模型重训说明文档.md
└── 阶段任务文档/                   # 五大方向分阶段任务书
```

> 注：`.venv/`、`.cache/`、`datasets/`、`runs_retrain/` 已在 `.gitignore` 中忽略；原始数据集、多人实拍视频与答辩 PPT 素材请通过团队网盘/群文件同步。

## 三、队友本地快速启动

推荐使用 **Python 3.12**（当前开发环境验证版本：`Python 3.12.3`）。

### 1. 克隆仓库并创建虚拟环境

```bash
git clone https://github.com/iSakuralove/mask-compliance-yolov8-streamlit.git
cd mask-compliance-yolov8-streamlit

# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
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

### 4. React 控制台的执行位置

本机需要服务端 PyTorch CUDA 推理时，使用 `unified_pt` 并显式指定 CUDA 设备：

```powershell
$env:MASK_DEVICE = "cuda:0"
$env:MASK_MODEL_ID = "unified_pt"
.\.venv\Scripts\python.exe -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

控制台顶部的执行位置可以切换为“浏览器本地推理”。该模式只允许模型目录中已校验的 ONNX 文件。模型来源选择“服务端目录”时由当前 FastAPI 提供权重，选择“本地 ONNX 文件”时可以从队员电脑读取匹配 SHA-256 的模型文件。图片、摄像头和视频帧在浏览器完成推理，页面会显示实际使用的 WebGPU 或 WASM CPU。

服务端只接收浏览器推理的模型 ID、执行提供程序、耗时、输入尺寸和成功状态埋点，不接收浏览器本地推理的图片内容。后端暂时使用当前本地模型目录提供权重，远程模型仓库拉取留到部署阶段。

### 5. 局域网真实测试

在 Windows 主机上先构建控制台，再启动带本机自签名证书的局域网地址：

```powershell
.\start_mask_console_lan.ps1 -Device cuda:0
```

脚本会绑定 `0.0.0.0:8000`，打印当前局域网地址，并从 `frontend/dist` 提供 React 控制台。队员首次访问 HTTPS 地址时需要接受本机自签名证书。浏览器 WebGPU 和摄像头使用安全上下文，局域网测试应优先使用该 HTTPS 入口。若只验证服务端推理，可以使用 `-HttpOnly`，该模式不作为 WebGPU 验收地址。

若 Windows 防火墙拦截访问，需要放行 TCP 8000。队员打开页面后先选择“服务端推理”记录服务端 GPU/CPU，再选择“浏览器本地推理”记录浏览器侧的 WebGPU/WASM CPU，后端日志会记录浏览器埋点。

## 四、线上部署说明（给负责部署的同学）

### 方式 A：Linux 云服务器部署（阿里云 / 腾讯云 / AutoDL 等）

1. 服务器无图形界面时，建议把 `opencv-python` 替换为 `opencv-python-headless`（避免缺少 `libGL.so.1` 报错），无 GPU 服务器安装 `onnxruntime`（CPU 版）即可。
2. 开放安全组端口（如 `8501`）并后台启动：
   ```bash
   nohup streamlit run Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit/app.py \
     --server.address 0.0.0.0 --server.port 8501 --server.headless true > streamlit.log 2>&1 &
   ```
3. **摄像头说明**：云端部署无法直接调用用户本机的 OpenCV 摄像头（`cv2.VideoCapture`）；线上演示请使用页面内的 **拍照检测（浏览器摄像头）**、**图片检测** 和 **视频检测**（若浏览器调用摄像头需 HTTPS，请配合 Nginx + SSL 证书或域名反代）。

### 方式 B：Streamlit Community Cloud

- 直接绑定本 GitHub 仓库，Main file path 填写：`Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit/app.py`。
- 部署前需先整理根目录或应用目录的 `requirements.txt`（把 `pytorch` 改为 `torch`，`opencv-python` 改为 `opencv-python-headless`，并补上 `onnxruntime`）。

## 五、团队 Git 协作规范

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

## 六、Phase 1 独立推理核心

新增 `mask_detection/`，提供 `ModelContract`、`ModelCatalog`、`ModelManager`、`InferenceService`、`DetectionResult`、`AnnotationRenderer` 和 `ImageCodec`。Phase 1 冻结的正式候选仍是 `yolov8s_unified_3cls_best.pt`。Phase 2 的 `config/model_catalog.json` 记录六套已核验本地权重的 SHA-256、格式、类别和三语义映射。加载和每次推理前核对权重指纹、模型类别及 640 输入，返回原图像素 `xyxy` 坐标、三种合规语义统计和原始类别字段。

Phase 1 将推理核心整理为可独立调用的 Python 包。Phase 2 的 Web 控制台通过独立适配器复用该接口。原 Streamlit 入口与检查范围见 [Phase 1 交付说明](docs/phase1.md)。

在现有虚拟环境中执行可复现测试：

```powershell
.\.venv\Scripts\python.exe scripts\run_phase1_tests.py --device auto
```

运行器使用 OpenCV/PyTorch 各 1 线程，在 `reports/phase1/` 新建证据目录，保存真实六图重复推理、中文标注 PNG、JUnit、环境、静态检查及文件保护记录。已保留的完整执行为 **93 项测试通过、25 项静态检查通过**；这些结果不等于精度、性能或真实摄像头验收。

完整文件清单、模块架构、契约、接口、测试范围、未解决问题，以及下一阶段 FastAPI/Figma 页面接入建议见 [Phase 1 交付说明](docs/phase1.md)；实际测试和失败轮次见 [证据索引](reports/phase1/README.md)。
