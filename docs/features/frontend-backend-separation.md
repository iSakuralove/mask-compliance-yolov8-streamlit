# 功能记录

## 1: 前后端分离与桌面检测界面

**日期：** 2026-12-23（方案与首版实现始于 2026-12-22） &emsp; **关联 PRD：** [前后端分离改造方案](../prd/frontend-backend-separation.md)

### 目标

将原 Streamlit 检测流程拆分为可独立启动的 React 前端和 FastAPI 推理服务，保留模型及训练素材原路径；首版以桌面浏览器为目标，不实现移动端布局。

### 修改范围

- 新增：`backend/app/`、`backend/tests/`、`backend/requirements.txt`、`backend/requirements-dev.txt`、`pyproject.toml`。
- 新增：`frontend/` React + TypeScript + Vite 工程、API 客户端、检测画布、摄像头组件及 Vitest 测试。
- 新增：`docs/api/mask-detection-v1.md`、`docs/arch/frontend-backend.md`、`docs/deploy/local.md`、`docs/features/frontend-backend-separation.md`。
- 修改：`.gitignore`、`AGENTS.md`、`README.md`、`docs/prd/frontend-backend-separation.md`、`docs/frontend/STYLE_GUIDE.md`。

### 核心实现

React 页面提供图片检测、浏览器拍照与实时流、视频任务和历史评测入口。FastAPI 校验上传、维护 HTTP/WebSocket 契约，并将模型调用串行提交给有界执行器；视频使用有界进程内任务及 FFmpeg。模型权重、示例素材和原 Streamlit 入口保留，允许独立回滚。类别未知时单列统计。

桌面布局使用常驻参数侧栏和双栏工作区。图片 Canvas 以源图坐标绘制检测框，视频状态将预览和检测结果绑定为同帧快照；更换视频文件会先请求取消尚未终结的旧任务。

图片推理尚未返回时更换输入曾导致旧结果写到新图。现已在换图和离页时取消图片/示例请求，并只接收当前请求的结果，延迟响应下的浏览器回归通过。侧栏明确图片参数在下次检测应用，视频和实时摄像头在启动时固定参数；运行中调整后需停止并重新启动。

架构边界见[架构说明](../arch/frontend-backend.md)，视觉规范见[桌面前端风格指南](../frontend/STYLE_GUIDE.md)。

### 验证方式

- [x] 后端：`.venv/bin/ruff check backend` 通过；`PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest backend/tests -q` 通过，16 项。包含真实 FFmpeg 成功/取消/损坏场景、队列满额拒绝、取消后容量保持、单线程参数隔离及 EXIF 方向校正。
- [x] 前端：在 `frontend/` 执行 `pnpm run typecheck`、`pnpm test`、`pnpm run build` 均通过；Vitest 4 项，新增示例请求中止回归。
- [x] 模型 CPU 冒烟：`unified-pt`、`unified-onnx`、`baseline-s`、`baseline-n` 对多人示例图均成功返回；统一 PT 与 ONNX 均为 10 个目标（7 compliant、3 non-compliant）。该记录只描述当前 CPU 环境，不代表 CUDA 结果。
- [x] 实时协议 CPU 冒烟：JPEG 经 Vite WebSocket 代理和真实模型返回匹配帧号；四套模型均成功。统一 PT 在 confidence=0.40、iou=0.45 时返回 9 个目标（6 已戴、3 未戴），confidence=0.90 时返回 0 个。JPEG 压缩输入与前述原 PNG 不同，不能将两者差异解读为接口不一致。
- [x] 桌面浏览器：实际 `window.innerWidth/innerHeight` 为 1440×900，无横向溢出；多人图返回 10 个目标（7 已戴、3 未戴），两张评测表和三张素材正常加载，应用来源的控制台错误检查为空。
- [x] PNG 下载：浏览器生成 `mask-detection-result.png`，完整解码为 400×267 PNG、193,892 字节，并核对与原图不同，包含检测绘图。浏览器工具未回报下载事件，以上以实际文件为证据。
- [x] 图片异步回归：临时 API 将真实推理延迟 2 秒，检测多人图时切换单人图，旧的 10 目标结果不会回写；新图重新检测返回 1 个目标。检测中离页再返回也不保留过期结果。临时服务已停止，未加入运行入口。
- [x] 独立启动：FastAPI 与 Vite 按部署命令运行，直接及代理 `/api/v1/ready` 均返回 ready、cpu。
- [ ] 真实摄像头权限、设备断连、HTTPS 摄像头及 CUDA/ONNX CUDA provider 仍需目标设备验收。

### 已知限制

- 实时协议已用 JPEG 帧验证；真实摄像头采集、权限和设备断连尚未实测，HTTPS 摄像头也待目标环境验收。
- CUDA PyTorch 与 ONNX CUDA provider 未在目标 GPU 上验证；ONNX provider 需单独确认。
- 视频任务为单进程内存状态，服务重启后任务丢失，不支持多 worker 间共享。
- API 当前无认证，仅适合本地或受控演示网络。
- 移动端布局不在本次范围内；没有适配断点或移动端侧栏交互。
- 历史评测数据来自仓库既有材料，不是本次 CPU 冒烟测量结果。
