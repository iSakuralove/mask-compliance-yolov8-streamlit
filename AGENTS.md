# 仓库协作指南

## 项目结构

React 纯静态控制台位于 `frontend/`，模型和示例在构建时从 `Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit/` 交付到 `frontend/dist/`。该目录还保留原 Streamlit 应用，`backend/` 与 `mask_detection/` 保留独立 Python 接口和推理核心。仓库根目录的 Python 脚本用于整理数据集、训练、评测和界面校验。环境配置和部署说明以根目录 `README.md` 为准；团队执行资料位于根目录的 Markdown 文件和 `阶段任务文档/`。

## 开发与运行命令

- `npm --prefix frontend ci`、`npm --prefix frontend run build`：按现有锁文件安装并生成完整静态站点。`npm --prefix frontend run dev` 或 `run preview` 启动独立前端，不需要 FastAPI。
- `npm --prefix frontend test`：静态资源交付与模型指纹测试。静态部署与子目录说明见 `docs/features/static-browser-inference.md`。
- `python -m venv .venv`：创建独立 Python 环境。依赖安装方式见根目录 `README.md` 的 CPU/GPU 说明；子目录的 `requirements.txt` 含有无效的旧包名 `pytorch`。
- `streamlit run Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit/app.py`：启动本地应用。修改后在浏览器检查图片上传和检测流程。
- 数据集整理、训练和评测脚本使用硬编码的 `F:\YOLO` 路径。运行前先核对并修改路径，确认本地数据集和所需 GPU 可用。

## 代码风格与命名

Python 使用 4 个空格缩进；函数和变量使用 `snake_case`，类使用 `PascalCase`。类型标注和文档字符串沿用相邻代码的写法。目前没有配置统一的格式化或 lint 工具；修改应范围明确，并与现有代码保持一致。

## 测试与验证

修改 React 控制台后，运行前端测试和构建，并用普通静态服务验证。`scripts/verify_static_ui.py --with-media` 执行真实 WASM 模型、模拟摄像头和短视频检查，默认将证据保存到临时目录；脚本不会启动或重启已有服务。修改原应用后再检查 Streamlit。修改数据或模型时，记录所用数据集、模型和评测命令。旧 `verify_app_ui.py` 依赖 Windows 本机路径且会重启应用，不适合作为通用冒烟测试。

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

先用 `rg` 定位相关代码，只读取完成任务所需的文件；默认不要通读整份文件或整个目录。修改环境配置或部署说明前，先核对根目录 `README.md`。
