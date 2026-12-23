# 仓库协作指南

## 项目结构

新前端在 `frontend/`（React、TypeScript、Vite），推理 API 在 `backend/app/`（FastAPI、串行 YOLO 执行器、视频任务）；接口、架构、部署和功能记录分别见 `docs/api/`、`docs/arch/`、`docs/deploy/`、`docs/features/`。原 Streamlit 应用、权重、示例图及评测素材仍保存在 `Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit/`，根目录训练与数据脚本继续用于离线工作。开发入口和依赖说明以根目录 `README.md` 为准。

## 开发与运行命令

- `python -m venv .venv` 后执行 `python -m pip install -r backend/requirements-dev.txt`：创建 API 开发环境；Torch/ONNX CUDA 依赖按目标设备另行选择。
- `MASK_DEVICE=cpu .venv/bin/uvicorn backend.app.main:app --host 127.0.0.1 --port 8000 --ws-max-size 10485760`：启动 FastAPI。
- 在 `frontend/` 执行 `pnpm install`、`pnpm dev --host 127.0.0.1`：启动 Vite 前端。视频检测还要求系统可执行 `ffmpeg` 与 `ffprobe`。
- 旧版 Streamlit 可按 README 的回滚说明独立启动；其目录内遗留 `requirements.txt` 包含无效包名 `pytorch`。
- 数据集整理、训练和评测脚本使用硬编码的 `F:\YOLO` 路径。运行前先核对并修改路径，确认本地数据集和所需 GPU 可用。

## 代码风格与命名

Python 使用 4 个空格缩进；函数和变量使用 `snake_case`，类使用 `PascalCase`。类型标注和文档字符串沿用相邻代码的写法。后端 Ruff 配置位于根目录 `pyproject.toml`；前端使用 TypeScript 类型检查、Vitest 和构建门禁，尚未配置统一格式化工具。修改应范围明确，并与现有代码保持一致。

## 测试与验证

后端运行 `.venv/bin/ruff check backend` 与 `.venv/bin/python -m pytest backend/tests -q`；前端运行 `pnpm run typecheck`、`pnpm test`、`pnpm run build`。页面、Canvas 和摄像头交互变更还需在浏览器验证关键路径；模型评测要记录模型、设备和数据集。旧版 `verify_app_ui.py` 依赖本机路径且会重启已有进程，不作为新前端的通用冒烟测试。

## 提交与 Pull Request

现有 Git 历史使用简短的 Conventional Commits 前缀，例如 `feat:` 和 `docs:`。提交标题应简洁说明改动。Pull Request 合入 `main`，并说明改动内容、验证步骤和结果；涉及界面时附截图。有相关 issue 时添加链接，并注明模型、数据集或依赖变更。不要提交生成的数据集、训练产物、虚拟环境或本地日志。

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

## Agent 工作约定

先用 `rg` 定位相关代码，只读取完成任务所需的章节；默认不要通读整份规则文件或整个目录。修改环境配置或部署说明前，先核对根目录 `README.md`。
