# YOLOv8s 三分类口罩合规检测系统

React 控制台以纯静态站点交付，图片、拍照和视频检测都在用户浏览器运行。默认选择合并多人场景与非口罩遮挡难例后的最终融合三分类 ONNX 单文件，可切换已校验的历史 ONNX 模型或读取本地文件。网站模型按需下载并缓存，本地模型校验三分类和 640 输入契约。ONNX Runtime Web 优先使用 WebGPU，失败时回退 WASM CPU。检测结果统一统计**已佩戴口罩、未佩戴口罩、佩戴不规范**，并保留原始模型类别。原 Streamlit 应用和 FastAPI 接口作为独立的 Python 工具保留。

最终融合模型的训练数据、类别映射、参数调整、遮挡难例处理、导出和验收命令见 [最终融合三分类模型训练与验证说明](docs/model-training-final-merged.md)。

## 本地 Web 控制台

使用 Node.js 24，从仓库根目录运行下列命令。前端沿用现有 `package-lock.json` 锁定依赖，运行和部署均无需 Python 后端。

```bash
npm --prefix frontend ci
npm --prefix frontend run build
npm --prefix frontend run preview
```

打开 `http://127.0.0.1:5180/#/image`，点击“加载模型”完成下载后检测，已缓存模型再次打开时自动复用。开发时运行 `npm --prefix frontend run dev`。默认构建将模型、字体、示例与 WASM 随 `frontend/dist/` 交付；需要把大文件放到七牛云时，设置 `VITE_ASSET_BASE_URL`，构建会将模型和运行时另存到 `frontend/dist-assets/` 并生成上传清单。配置方法、测试域名限制、子目录部署和验收命令见 [纯静态改造与部署说明](docs/features/static-browser-inference.md)。

`main` 上的相关修改会触发 `.github/workflows/deploy-cloudflare.yml`，先增量上传并核验七牛资源，再发布 Cloudflare Workers 静态站点。六项配置全部读取仓库级 Secrets；具体名称、HTTPS 和跨域要求见 [自动部署约定](docs/features/static-browser-inference.md#自动部署约定)。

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
│   │   ├── yolov8s_unified_3cls_best.pt    # 历史对比：自训三分类 PyTorch 权重（21.5 MB）
│   │   ├── yolov8s_unified_3cls_best.onnx  # 历史对比：自训三分类 ONNX 权重（42.7 MB）
│   │   ├── yolov8s_final_merged_best.onnx  # 当前默认：多人 + 遮挡难例融合单文件 ONNX（42.7 MB）
│   │   ├── yolov8s_mask_best.pt            # 基线对比：重训前开源 YOLOv8s
│   │   └── face_mask_model.pt              # 基线对比：原仓库 YOLOv8n
│   ├── test_images/               # 内置测试示例图
│   └── assets/metrics/            # 训练曲线与重训对比图
├── prepare_unified_dataset.py     # 多来源数据集统一清洗脚本
├── train_and_eval_yolov8s.py      # YOLOv8s 重训与 ONNX 导出脚本
├── benchmark_eval.py              # 模型量化基准评测脚本
├── verify_app_ui.py               # Streamlit 界面校验脚本
├── config/model_catalog.json      # 九套可运行模型、三代分组及 SHA-256 / 类别映射
├── mask_detection/                # 独立推理核心与模型切换支持
├── backend/                       # 独立的 FastAPI / WebSocket 工具
├── frontend/                      # React 纯静态控制台及资源构建
├── docs/defense/                  # 答辩专题拆解、通俗宝典、复习资料与技术设计文档
├── screenshots/                   # 界面实测截图
├── 项目执行总手册.md               # 团队整体执行手册
├── 团队48小时冲刺分工方案.md       # 9人分工方案
└── 阶段任务文档/                   # 五大方向分阶段任务书
```

> 注：`.venv/`、`.cache/`、`datasets/`、`runs_retrain/` 已在 `.gitignore` 中忽略；原始数据集、多人实拍视频与答辩 PPT 素材请通过团队网盘/群文件同步。

## 三、原 Streamlit 与可选 Python 工具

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

### 4. 可选 FastAPI 接口

需要独立调用服务端 PyTorch CUDA 推理接口时，使用 `unified_pt` 并显式指定 CUDA 设备：

```bash
export MASK_DEVICE=cuda:0
export MASK_MODEL_ID=unified_pt
python -m uvicorn backend.app:app --host 127.0.0.1 --port 8000
```

接口文档位于 `http://127.0.0.1:8000/docs`。纯静态控制台不调用这些接口；其模型与示例来源为构建生成的静态目录，检测图片、视频帧和埋点均不发送到后端。

### 5. 浏览器与局域网验证

本机可使用上述 localhost 预览地址。其他设备访问时应使用可信的 HTTPS 站点，以满足摄像头、模型指纹校验和 WebGPU 的安全上下文要求。普通局域网 HTTP 地址不作为拍照或 WebGPU 验收地址。

验收时分别记录浏览器实际使用的 WebGPU 或 WASM CPU，检查图片、拍照、视频、模型切换和下载结果。网络请求应只包含静态文件 GET，请勿将 Python 服务的 GPU 状态当作浏览器设备状态。

## 四、线上部署说明（给负责部署的同学）

React 控制台使用静态网页托管，构建命令为 `npm --prefix frontend run build`，发布目录为 `frontend/dist`。默认产物包含模型和 WASM 大文件；设置 `VITE_ASSET_BASE_URL` 后，将 `frontend/dist-assets/` 按清单上传七牛云，网页托管仅发布 `frontend/dist/`。具体步骤与子目录构建方式见 [纯静态部署说明](docs/features/static-browser-inference.md)。以下两种方式只适用于原 Streamlit 应用。

### 原 Streamlit 方式 A：Linux 云服务器部署

1. 服务器无图形界面时，建议把 `opencv-python` 替换为 `opencv-python-headless`（避免缺少 `libGL.so.1` 报错），无 GPU 服务器安装 `onnxruntime`（CPU 版）即可。
2. 开放安全组端口（如 `8501`）并后台启动：
   ```bash
   nohup streamlit run Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit/app.py \
     --server.address 0.0.0.0 --server.port 8501 --server.headless true > streamlit.log 2>&1 &
   ```
3. **摄像头说明**：云端部署无法直接调用用户本机的 OpenCV 摄像头（`cv2.VideoCapture`）；线上演示请使用页面内的 **拍照检测（浏览器摄像头）**、**图片检测** 和 **视频检测**（若浏览器调用摄像头需 HTTPS，请配合 Nginx + SSL 证书或域名反代）。

### 原 Streamlit 方式 B：Streamlit Community Cloud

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

新增 `mask_detection/`，提供 `ModelContract`、`ModelCatalog`、`ModelManager`、`InferenceService`、`DetectionResult`、`AnnotationRenderer` 和 `ImageCodec`。Phase 1 冻结的正式候选仍是 `yolov8s_unified_3cls_best.pt`。Phase 2 的 `config/model_catalog.json` 记录已核验本地权重的 SHA-256、格式、类别和三语义映射，并将 `final_merged_onnx` 设为静态控制台默认模型。统一模型和 hardcase v3 仍保留为历史对比和回滚候选。加载和每次推理前核对权重指纹、模型类别及 640 输入，返回原图像素 `xyxy` 坐标、三种合规语义统计和原始类别字段。

Phase 1 将推理核心整理为可独立调用的 Python 包。Phase 2 的 Web 控制台通过独立适配器复用该接口。原 Streamlit 入口与检查范围见 [Phase 1 交付说明](docs/phase1.md)。

在现有虚拟环境中执行可复现测试：

```powershell
.\.venv\Scripts\python.exe scripts\run_phase1_tests.py --device auto
```

运行器使用 OpenCV/PyTorch 各 1 线程，在 `reports/phase1/` 新建证据目录，保存真实六图重复推理、中文标注 PNG、JUnit、环境、静态检查及文件保护记录。已保留的完整执行为 **93 项测试通过、25 项静态检查通过**；这些结果不等于精度、性能或真实摄像头验收。

完整文件清单、模块架构、契约、接口、测试范围、未解决问题，以及下一阶段 FastAPI/Figma 页面接入建议见 [Phase 1 交付说明](docs/phase1.md)；实际测试和失败轮次见 [证据索引](reports/phase1/README.md)。
