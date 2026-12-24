# 纯静态浏览器推理

## 目标与范围

React 控制台可独立部署到静态网页托管服务。图片、拍照与视频推理均在用户设备执行，页面启动、模型目录、示例与检测过程不依赖 FastAPI，也不发送后端埋点。页面优先使用 WebGPU，失败时回退 WASM CPU。

此前的浏览器模式仍依赖后端健康检查、模型目录和示例接口，因此单独发布前端只能显示页面。本次改造将这些依赖替换为静态资源，并沿用现有 ONNX 推理、原图坐标、三语义映射与 SHA-256 校验。Python 推理核心、FastAPI 和 Streamlit 独立保留。

## 核心实现

- `frontend/static-assets.ts` 从 `config/model_catalog.json` 生成 `catalog.json`，交付目录中登记的四套 ONNX 模型。构建时核对模型指纹、输入尺寸和类别映射；缺少模型、示例或运行文件时停止构建。
- 模型与示例使用含内容指纹的文件名，目录使用相对地址；`frontend/src/lib/catalog.ts` 根据 Vite 构建基路径解析地址，兼容根目录和项目子目录。
- 页面根据浏览器模型的加载状态启用检测。网站模型与本地文件都核对大小和 SHA-256。本地文件校验不会覆盖用户较新的模型或来源选择。
- 网站模型保存在 `aether-vision-model-cache` IndexedDB 中，ONNX Runtime Web 的 WASM/MJS 文件保存在 `aether-vision-runtime-cache` IndexedDB 中。运行时缓存按文件名和 SHA-256 复用，多个页面同时启动时使用浏览器锁并在锁内二次检查，避免对同一运行时文件重复下载。
- 选择本地 ONNX 文件时，权重直接从浏览器的 `File` 对象读取，不请求网站模型地址。首次使用仍可能下载并缓存浏览器推理引擎，之后从本地运行时缓存加载。
- 实时媒体直接读取视频画布，沿用最新主线的画布和输入缓冲区复用，一次处理一帧；暂停、停止、切换模型时取消旧任务。检测中的模型切换在新模型就绪后恢复，隐藏的图片页暂停推理。
- 默认 `frontend/dist/` 同时包含页面、字体、模型、六张示例及 ONNX Runtime Web 的 JS/WASM 文件；外链配置将模型和配套运行文件移至单独上传目录。前端没有 API 请求、WebSocket 或埋点代码。

## 拍照结果与实时取景

已确认交互：使用完整尺寸的主画面和画中画。拍照前主画面实时取景；拍照后主画面显示检测照片，实时取景在小窗持续播放。点击小窗直接交换两个画面，不另设交换按钮，交换时使用 280ms 的大小和位置过渡；尊重浏览器的减少动画设置。小窗可用鼠标、触屏或触控笔在取景区内自由拖动，拖动时直接跟随指针；拖动不会触发交换，调整窗口尺寸后小窗保持在取景区内。键盘 Enter / 空格交换，方向键移动小窗。

拍照记录独立保存拍摄时间、原图、标注图、统计、检测框、使用的模型和阈值。历史缩略图参照图片页的内置测试示例模块，位于相机取景模块的正下方、同一列内，保持单行并支持横向滚动。选择记录时主画面、摘要、明细和下载入口同步切换；继续拍照、切换模型或关闭摄像头均不删除旧记录。未检出目标也保存，失败或中断保留照片供重试。记录和图片在一次 IndexedDB 事务中保存，事务提交成功才显示“已保存”；保存失败保留当前页面的照片并提示，禁止静默覆盖或清理旧记录。

记录保存在同一浏览器、同一站点的独立本地数据库，刷新或重新打开拍照页面时恢复。列表先读取记录和缩略图，选中时再读取完整图片，避免一次加载全部照片。支持删除单条和清空全部记录，删除前在页面内确认；只有数据库删除成功后才更新列表，清空记录不关闭摄像头。

优势是主要画面恢复完整尺寸，连续拍照和回看都有记录；取舍是小窗遮挡少量画面，可通过拖动避开。浏览器清除网站数据、隐私窗口关闭或回收存储空间会影响本地记录，重要结果应下载备份。

验收门禁：前端测试和类型构建通过；`scripts/verify_static_ui.py --with-media` 验证真实 WASM 拍照、画面交换与连续播放、拖动及边界、窄屏和触屏交互、历史恢复、删除及清空、保存失败和重试，并检查页面及控制台错误。2026-12-24 验证：30 项前端测试、类型检查与构建、88 项真实浏览器检查全部通过，页面及控制台无错误；实体摄像头兼容性仍需在目标设备验证。

## 对象存储交付

已确认采用页面与大文件分开交付的方式：前端构建产物中的 ONNX 模型、WASM 和配套 MJS 上传七牛云，模型原文件继续保留在 Git。不配置外链时仍生成完整的同源站点。

构建时设置 `VITE_ASSET_BASE_URL` 为资源域名和对象前缀。`frontend/dist/` 交付页面、目录、字体和示例，`frontend/dist-assets/` 交付模型与运行时，并生成包含对象路径、大小、SHA-256、内容类型和缓存建议的上传清单。运行时使用整组文件指纹作为目录名，升级时避免新旧 MJS/WASM 混用。Vite 选择 ONNX Runtime 的外置 WASM 入口，避免重复打包运行文件。

例如资源位于 `https://assets.example.com/mask-assets/`，在仓库根目录执行（请替换为控制台中的实际资源地址）：

```bash
VITE_ASSET_BASE_URL=https://assets.example.com/mask-assets/ npm --prefix frontend run build
```

1. 将 `frontend/dist-assets/models/` 与 `frontend/dist-assets/ort-runtime/` 上传至七牛云，保留目录结构和文件名，并放在 `mask-assets/` 前缀下。`upload-manifest.json` 的 `file_name` 是本地相对路径，`key` 是包含此前缀的七牛云对象名；清单用于核对，不需要上传为站点资源。
2. 按清单设置文件 Content-Type 和 Cache-Control。MJS 使用 `text/javascript`，WASM 使用 `application/wasm`；所有模型和运行文件使用含指纹的路径，允许长缓存。不要覆盖已有指纹版本，先上传新文件再发布新页面。
3. 核验最终资源域名返回允许页面来源的跨域响应。七牛云 [Kodo 跨域设置说明](https://developer.qiniu.com/products/kodo/kodo-console-guide/bucket-management/space-settings/5-set-the-cross-domain-resource-sharing) 指出默认允许跨域；如配置了自定义规则，需允许网页来源和 `GET`、`HEAD`，并实际核验所用域名的响应。
4. 网页托管只发布 `frontend/dist/`。页面的 `--base` 与资源前缀独立，例如上面的命令可追加 `-- --base=/mask-console/`。修改资源域名后需重新构建；开发服务也支持该环境变量。

暂用七牛云测试域名时，以控制台提供的实际协议和剩余有效期为准。[官方测试域名使用规范](https://developer.qiniu.com/faq/cdn/other-fusion/1319-test-domain-access-restriction-rules) 明确域名在 30 个自然日后自动回收且不能续期，每自然日回源总流量限制为 10 GB，不用于正式生产环境。HTTPS 页面需要 HTTPS 模型和运行时地址；代码会在发起资源请求前明确拒绝 HTTP 地址。如果测试域名仅提供 HTTP，先从 localhost 页面测试，公网验收需要可用的 HTTPS 资源地址。模型原文件继续保留在 Git；此配置不涉及训练数据集或 PT 权重归档。

取消环境变量后重新构建即可恢复完整同源交付，同时清除上次生成的 `dist-assets/`，避免误上传旧文件。实际资源域名和凭据由 GitHub Secrets 提供，不能从仓库读取其值。

### 自动部署约定

采用 GitHub Actions 统一执行测试、外链构建、七牛云增量上传和 Cloudflare Workers Static Assets 发布。站点名默认为 `mask-compliance`，由根目录 `wrangler.jsonc` 管理；仅发布 `main`，也支持从 `main` 手动触发。

以下六项全部放在仓库级 Secrets：`CLOUDFLARE_ACCOUNT_ID`、`CLOUDFLARE_API_TOKEN`、`QINIU_ACCESS_KEY`、`QINIU_SECRET_KEY`、`QINIU_BUCKET`、`VITE_ASSET_BASE_URL`。部署配置统一通过 `secrets.*` 读取，不依赖 Variables。Cloudflare 令牌使用对应账号的 Workers 编辑权限；AK/SK 只在上传步骤读取，不进入网页。资源地址会进入公开页面，这是浏览器下载模型所需的信息。

流程必须先核对本地清单和 SHA-256，再按七牛 ETag 检查远端对象。已存在且一致的文件跳过上传，指纹不符时停止，不覆盖或删除旧版本。新上传凭证限定单个对象并禁止覆盖；设置 MIME 与长缓存后核验公开 HTTPS 地址，全部成功才发布网页。

默认要求资源支持公共跨域响应 `Access-Control-Allow-Origin: *`。如已有固定站点域名和跨域白名单，可额外设置 `CLOUDFLARE_SITE_ORIGIN` Secret，按该真实来源核验。HTTP 测试域名会在上传前被拒绝，需要改用 HTTPS 资源地址。首次公网执行和凭据有效性仍需以 Actions 实际结果为准。

本地验证上传清单可执行 `VITE_ASSET_BASE_URL=<构建时使用的 HTTPS 资源目录> node frontend/scripts/upload-qiniu.mjs --dry-run`，该模式不连接云服务。Actions 失败时查看对应步骤：缺少配置或 HTTP 地址会停在 Secrets 检查；七牛查询、上传、公开地址或响应头失败会停在资源核验；Cloudflare 权限或站点设置问题会停在发布步骤。公开网络故障只输出预定义的 DNS、TLS 或超时类别，不输出原始网络错误或地址；重定向按实际 HTTP 状态报告。修正 Secrets 或空间配置后，从 `main` 手动重跑工作流。

验收门禁：默认与外链构建均通过资源测试和类型检查；外链页面目录没有 ONNX/WASM；上传清单逐项对应文件指纹；双端口静态服务下完成真实 WASM 推理和媒体流程。最终七牛云环境还需验证跨域响应、MIME、域名有效期和 HTTPS。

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

此前完整构建约 173.3 MiB，含 Vite 重复打包的 Asyncify WASM。现在通过依赖官方外置 WASM 入口消除副本：默认完整构建为 124 个文件、约 145.8 MiB；外链构建为 117 个页面文件、约 7.2 MiB，另交付 7 个模型和运行文件、约 138.6 MiB。两套 YOLOv8s ONNX 各约 42.65 MiB，Asyncify WASM 约 27.42 MiB。部署前核对平台的单文件限制和总容量，不要只检查首页能否打开。

[Cloudflare Pages 单文件上限为 25 MiB](https://developers.cloudflare.com/pages/platform/limits/)，默认完整构建仍超限；外链构建的页面文件均小于该上限，可单独交付网页目录。[GitHub Pages 已发布站点上限为 1 GB](https://docs.github.com/en/pages/getting-started-with-github-pages/github-pages-limits)，默认产物在此容量以内；实际发布尚未执行。

优势是省去应用服务器，图片与视频内容在浏览器处理。取舍是模型会交付给用户，首次下载较大，速度和内存占用取决于用户设备；普通 CPU 的 WASM 回退不承诺实时帧率。模型加载后本地上传和拍照推理可在断网时继续使用，但当前没有 PWA 或离线安装承诺。

## 验证方式

资源构建测试使用 Node.js 自带测试框架，覆盖目录与发布文件对应关系、模型更新缓存地址、权重替换、越界路径、非法类别和缺少运行文件。

2026-12-23 的对象存储改造验收记录见 [对象存储交付验收](../../reports/static/object-storage-verification.json)：11 项资源测试通过，默认与外链构建通过；双端口、页面子目录下执行 `--with-media` 的 35 项检查全部通过，三套模型和运行文件均从资源端口加载，浏览器无页面或控制台错误。另通过默认同源冒烟、外链开发服务冒烟，以及 HTTPS 页面拒绝 HTTP 资源的验证。这些结果证明本地跨域交付成立，不代表实际七牛云域名已验收。

主线合并验证（2026-12-23）：以 `a836f73` 的主线与 `9218a5c` 的静态推理分支合并，保留主线的视频播放、快进后退和停止摄像头清空摘要行为；手动暂停或跳转进度会取消模型切换的待恢复任务。11 项资源测试、默认与外链构建通过，扩展后的 43 项真实 WASM 与媒体检查全部通过，浏览器无页面或控制台错误。证据见 [主线合并验收](../../reports/static/main-merge-verification.json)。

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
