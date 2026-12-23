# 纯静态浏览器推理

## 目标与范围

React 控制台可独立部署到静态网页托管服务。图片、拍照与视频推理均在用户设备执行，页面启动、模型目录、示例与检测过程不依赖 FastAPI，也不发送后端埋点。页面优先使用 WebGPU，失败时回退 WASM CPU。

此前的浏览器模式仍依赖后端健康检查、模型目录和示例接口，因此单独发布前端只能显示页面。本次改造将这些依赖替换为静态资源，并沿用现有 ONNX 推理、原图坐标、三语义映射与 SHA-256 校验。Python 推理核心、FastAPI 和 Streamlit 独立保留。

## 核心实现

- `frontend/static-assets.ts` 从 `config/model_catalog.json` 生成 `catalog.json`，仅交付三套 ONNX 模型。构建时核对模型指纹、输入尺寸和类别映射；缺少模型、示例或运行文件时停止构建。
- 模型与示例使用含内容指纹的文件名，目录使用相对地址；`frontend/src/lib/catalog.ts` 根据 Vite 构建基路径解析地址，兼容根目录和项目子目录。
- 页面根据浏览器模型的加载状态启用检测。网站模型与本地文件都核对大小和 SHA-256。本地文件校验不会覆盖用户较新的模型或来源选择。
- 实时媒体直接读取视频画布，沿用最新主线的画布和输入缓冲区复用，一次处理一帧；暂停、停止、切换模型时取消旧任务。检测中的模型切换在新模型就绪后恢复，隐藏的图片页暂停推理。
- `frontend/dist/` 同时包含页面、字体、模型、六张示例及 ONNX Runtime Web 的 JS/WASM 文件。前端没有 API 请求、WebSocket 或埋点代码。

## 构建与本机预览

使用 Node.js 24，在仓库根目录执行。沿用项目现有 `package-lock.json`，不引入第二套依赖锁文件。

```bash
npm --prefix frontend ci
npm --prefix frontend test
npm --prefix frontend run build
npm --prefix frontend run preview
```

预览地址为 `http://127.0.0.1:5180/#/image`。开发命令为 `npm --prefix frontend run dev`，开发服务也直接提供静态模型与示例。构建后的页面可以由任何能发送静态文件的 HTTP 服务提供，不需要启动 Python 推理。

## 静态托管配置

| 项目 | 设置 |
| --- | --- |
| 构建环境 | Node.js 24，检出完整仓库及已提交的模型和示例 |
| 安装命令 | `npm --prefix frontend ci` |
| 构建命令 | `npm --prefix frontend run build` |
| 发布目录 | `frontend/dist` 的全部内容 |
| 访问入口 | `/#/image`、`/#/camera`、`/#/live` |
| MIME 类型 | `.wasm` 为 `application/wasm`，`.mjs` 为 JavaScript |
| 缓存 | HTML、`catalog.json` 应及时更新；升级时同时替换页面和运行文件 |

页面使用哈希路由，无需将接口请求重写到首页。公网入口须为 HTTPS，以满足模型指纹校验、摄像头与 WebGPU 的安全上下文要求；不能通过双击 `index.html` 验收。WASM 单线程回退不要求额外的跨源隔离响应头。

如果部署到 `https://example.com/mask-console/`，构建时指定对应路径：

```bash
npm --prefix frontend run build -- --base=/mask-console/
```

将构建目录全部发布到该子目录，访问 `/mask-console/#/image`。GitHub Pages 项目站点按实际仓库名设置 `--base`；自定义域名根目录使用默认构建。发布后需在最终 HTTPS 地址重新验证媒体权限、模型加载和设备状态。

## 平台文件限制与取舍

当前构建共 125 个文件，未压缩大小约 173.3 MiB。两套 YOLOv8s ONNX 各约 42.65 MiB，Asyncify WASM 约 27.42 MiB。部署前核对平台的单文件限制和总容量，不要只检查首页能否打开。

[Cloudflare Pages 单文件上限为 25 MiB](https://developers.cloudflare.com/pages/platform/limits/)，当前完整构建不能直接上传到该服务。需要另行托管大文件并适配运行资源地址，或选择允许这些文件大小的平台。[GitHub Pages 已发布站点上限为 1 GB](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits)，当前产物在此容量以内；实际发布尚未执行。

优势是省去应用服务器，图片与视频内容在浏览器处理。取舍是模型会交付给用户，首次下载较大，速度和内存占用取决于用户设备；普通 CPU 的 WASM 回退不承诺实时帧率。模型加载后本地上传和拍照推理可在断网时继续使用，但当前没有 PWA 或离线安装承诺。

## 验证方式

资源构建测试使用 Node.js 自带测试框架，覆盖目录与发布文件对应关系、模型更新缓存地址、权重替换、越界路径、非法类别和缺少运行文件。

真实浏览器验证使用独立安装的 Playwright、Pillow 和 Chromium；`--with-media` 另需 FFmpeg。脚本不启动或重启任何已有服务，默认把报告和下载结果写到 `/tmp`。先启动普通静态文件服务，再在另一终端执行：

```bash
python -m http.server 4173 --bind 127.0.0.1 --directory frontend/dist
```

```bash
python scripts/verify_static_ui.py --with-media
```

脚本禁用 WebGPU，实际执行 WASM CPU 推理；检查三套模型、六图统计、上传、下载、模型指纹拒绝与重试、快速选择、模拟拍照和实时媒体，并拦截所有 `/api/` 请求。结果与当前验证范围见 [静态验收记录](../../reports/static/verification.json)。历史 FastAPI 验收继续保留在 [Phase 2 文档](../phase2.md)。

## 已知限制

本轮以 Linux Chromium、WASM CPU、模拟摄像头与短 WebM 为验证范围。实体摄像头、长视频、其他编码、真机 WebGPU 和最终公网托管仍需在目标环境验收。静态控制台没有服务端 PT/CUDA 入口；需要服务端推理时可独立使用现有 Python 接口。
