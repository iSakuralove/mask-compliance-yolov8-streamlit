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

- [x] 后端：`.venv/bin/ruff check backend` 通过；`PYTHONDONTWRITEBYTECODE=1 .venv/bin/python -m pytest backend/tests -q` 通过，26 项。包含解析前上传准入、未知/低报长度的接收限制、失败后容量释放、真实 FFmpeg 成功/取消/损坏与旋转朝向、队列满额拒绝、单线程参数隔离及 EXIF 方向校正。
- [x] 前端：在 `frontend/` 执行 `pnpm run typecheck`、`pnpm test`、`pnpm run build` 均通过；Vitest 11 项，包含图片请求中止、视频离页/重试/404 恢复与摄像头显示指标回归。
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

## 2: 审查问题修复

**日期：** 2026-12-23

### 目标

修复审查确认的上传资源限制、视频任务生命周期、旋转朝向、摄像头显示指标和安装说明问题。

### 修改范围

后端修改上传准入、配置、视频探测/解码与对应测试；显式声明使用的 Starlette 版本。前端修改视频页面、API 客户端、摄像头指标与组件测试，增加开发期 DOM 测试环境；Node engines 和 pnpm 存储设置同步到项目配置。安装、接口与架构说明同步更新。

### 核心实现

上传在表单解析前占用有界容量，复用 Starlette 原生请求体限制器处理 Content-Length 和流式接收。终态或异常归还容量，413 响应沿用中文错误、请求 ID 与 CORS 契约。视频由 FFmpeg 校正显示朝向，探测结果同步换算输出尺寸。

视频上传响应在离页后返回时，客户端取得任务 ID 后自动请求取消。轮询在暂时失败后继续调度，恢复时清除旧错误；404 会清除失效任务，取消和换文件也能从任务丢失中恢复。任务变化或离页时中止在途查询，迟到结果不会覆盖新的任务。

摄像头从采集前开始计时，在画布完成绘制后结算端到端耗时；实际显示 FPS 按最近绘制帧的时间间隔统计。会话切换清空样本，同一快照只计一次。Torch 安装放在虚拟环境激活之后，Node 版本范围与锁定依赖保持一致。

### 影响范围

超限上传与繁忙请求会更早被拒绝；失效视频任务可直接重新提交。摄像头指标反映完整处理与显示过程。视频固定尺寸解码支持 90° 整数倍显示旋转，其他角度需转换后上传。

### 验证方式

自动化门禁结果见上方“验证方式”。新增回归先在原代码确认失败，再验证修复后的提前拒绝、容量释放、旋转尺寸与色块方向、离页取消、重试、404 恢复和显示指标。

- [x] 当前 CPU 冒烟：真实 FastAPI TestClient 使用 CPU 执行四套模型，图片 API 和 WebSocket 均成功返回 400×267 结果。统一 PT 与 ONNX 对原 PNG 均返回 10 个目标（7 已戴、3 未戴）；本次 quality=90 的 JPEG 帧在四套模型下均返回匹配的 `frame_id=7`。这些结果不代表 CUDA 验收。
- [x] 当前视频浏览器回归：Chromium 在 1440×900 的当前 Vite 页面注入延迟与错误响应，确认上传中离页后自动取消迟到任务、503 后继续查询并清除错误、查询/取消/换文件遇到 404 后可重新提交，以及离页中止在途查询。六条路径通过，页面无运行异常，除预期的 503/404 外无控制台错误。
- [x] 当前摄像头浏览器回归：模拟摄像头与 WebSocket，注入 80 ms 编码等待和 50 ms 响应等待。实际画布约 6.68 FPS，界面为 6.7 FPS；采集到绘制约 136.3 ms，界面为 137 ms，拍照约 157.7 ms、界面为 158 ms。保持单帧在途与图框帧号一致，停止、重启及离页后轨道和连接正确释放；页面无横向溢出、运行异常或控制台错误。以上仅验证指标口径，不是模型性能测量。

### 已知限制

设备验收与部署限制沿用上一节；模拟摄像头测试不能替代真实设备权限、断连和 HTTPS 验收。
