# 仓库协作指南

## 项目结构

Streamlit 应用及推理辅助代码位于 `Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit/`，模型、示例图片、预览图和评测图也保存在该目录。仓库根目录的 Python 脚本用于整理数据集、训练并导出 YOLOv8 模型、评测模型及辅助界面校验。环境配置和部署说明以根目录 `README.md` 为准；团队执行资料位于根目录的 Markdown 文件和 `阶段任务文档/`。

## 开发与运行命令

- `python -m venv .venv`：创建独立 Python 环境。依赖安装方式见根目录 `README.md` 的 CPU/GPU 说明；子目录的 `requirements.txt` 含有无效的旧包名 `pytorch`。
- `streamlit run Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit/app.py`：启动本地应用。修改后在浏览器检查图片上传和检测流程。
- 数据集整理、训练和评测脚本使用硬编码的 `F:\YOLO` 路径。运行前先核对并修改路径，确认本地数据集和所需 GPU 可用。

## 代码风格与命名

Python 使用 4 个空格缩进；函数和变量使用 `snake_case`，类使用 `PascalCase`。类型标注和文档字符串沿用相邻代码的写法。目前没有配置统一的格式化或 lint 工具；修改应范围明确，并与现有代码保持一致。

## 测试与验证

仓库没有统一的自动化测试套件。修改应用后，启动 Streamlit，手动检查改动涉及的交互，并用有代表性的图片或视频验证。修改数据或模型时，记录所用数据集、模型和评测命令。`verify_app_ui.py` 依赖 Windows 本机路径，且会重启已有应用进程，不适合作为通用冒烟测试。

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
