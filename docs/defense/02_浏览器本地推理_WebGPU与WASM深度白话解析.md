# 专题 02：浏览器本地推理（WebGPU / WASM + ONNX Runtime Web）深度白话解析

> **为什么这一块是答辩王炸亮点？**  
> 绝大多数课程项目都只是“网页传图 → Python 后端算 → 返回结果”，服务器一关或者没显卡就彻底废了。而咱们项目接入了 **ONNX Runtime Web**，支持**直接在用户浏览器里跑 YOLOv8s**，而且优先调用 **WebGPU 显卡加速**，没 WebGPU 时自动优雅降级到 **WASM CPU**！

---

## 一、用大白话讲透：WebGPU 和 WASM 到底是什么？

### 1. 两个核心概念的生活比喻
- **ONNX Runtime Web**：就像一个**能塞进浏览器里的迷你 AI 发动机**，专门用来读标准 `.onnx` 模型文件。
- **WebGPU（首选高速档）**：以前网页里的 JavaScript 只能干干巴巴用 CPU 一行行算，跑深度学习特别慢；**WebGPU** 是现代浏览器的新一代底层显卡接口，允许网页直接把矩阵乘法交给用户电脑自己的 GPU 并行算，速度快好几倍！
- **WASM（WebAssembly，自动兜底档）**：如果用户的浏览器太老、或者电脑没开 WebGPU / 显卡驱动不支持某个算子怎么办？系统会自动切换到 **WASM**——它是一种跑在浏览器里接近原生 C/C++ 速度的二进制字节码格式，用用户的 **CPU** 稳稳把模型算完，绝不直接报错罢工！

### 2. 一句话对比“服务端推理”和“浏览器本地推理”
- **服务端推理**：点外卖——把照片发给服务器，用服务器的 PyTorch / ONNX Runtime 算，适合集中管理和跑 `.pt` 权重。
- **浏览器本地推理**：在家自己做饭——照片**不出用户电脑**（保护隐私！）、不占服务器算力和带宽，哪怕 100 个人同时访问网站，算力也是各用各的电脑！

---

## 二、浏览器里跑一次 YOLOv8s 到底经历了哪 7 步？（真实源码拆解）

核心代码全部位于 `frontend/src/lib/browserInference.ts`，每一步都严格对齐 `config/model_catalog.json` 和 `config/model_contract.json`：

### 第 1 步：拿模型 + SHA-256 指纹验真（防篡改、防拿错）
- 模型既可以从后端 `/api/v1/models/{model_id}/weights` 拉取，也支持用户在页面上直接选本地 `.onnx` 文件（`identifyLocalModel`）。
- 加载前，必须用浏览器原生的 `crypto.subtle.digest('SHA-256', buffer)` 算一遍文件哈希，**跟模型目录里登记的 SHA-256 一字不差才放行**！否则直接拒绝加载（防止用户传了个别的模型导致类别错乱）。

### 第 2 步：WebGPU 优先 + WASM 自动回退 + 运行时配置
- `configureOrt(ort)` 指定本地托管的 runtime 资源目录 `/ort-runtime/`（不依赖外网 CDN，断网也能跑！）。
- 线程数策略：如果页面开启了跨域隔离（`globalThis.crossOriginIsolated` 支持 `SharedArrayBuffer`），WASM 会自动开启多线程（最多 4 线程）；否则安全回退到单线程 `numThreads = 1`。
- `loadSession(ort, buffer)` 逻辑：
  1. 先检查 `globalThis.isSecureContext`（必须是 HTTPS 或 localhost）且 `navigator.gpu` 存在；
  2. 调用 `navigator.gpu.requestAdapter()` 申请 GPU 适配器；
  3. 尝试 `ort.InferenceSession.create(buffer, { executionProviders: ['webgpu'], graphOptimizationLevel: 'all' })`；
  4. **如果上述任意一步失败或抛异常**（比如某些老显卡不支持某算子），`catch` 静默兜底，立刻改用 `executionProviders: ['wasm']` 创建会话！

### 第 3 步：模型契约校验 + 空白张量预热
- `validateSession` 检查模型输入形状必须是 `[1, 3, 640, 640]`，输出形状必须是 `[1, 4 + 类别数, 8400]`（咱们三分类就是 `[1, 7, 8400]`）。
- `warmupSession` 先喂一张全 0 的 `[1, 3, 640, 640]` 张量空跑一次，把 WebGPU 着色器编译和显存分配提前做完，让用户真正点检测时**第一张图就不卡顿**！

### 第 4 步：Letterbox 预处理（等比缩放 + 灰边填充 + NHWC→NCHW）
- 这一步在 `prepareInput()` 里手写完成，完全对齐 YOLO 官方预处理标准：
  1. 计算等比缩放比例 `scale = Math.min(640 / width, 640 / height)`，**不把人脸拉变形**；
  2. 用 YOLO 经典的灰色 `rgb(114, 114, 114)` 填满 640×640 的复用 Canvas，再把缩放后的图居中贴上去，记下左右/上下留白 `padX, padY`；
  3. `getImageData` 拿到的是 RGBA 交错排列（NHWC），循环把 R、G、B 三个通道拆开排成平面（NCHW），并除以 `255` 归一化到 `[0, 1]`，写进复用的 `Float32Array(3 * 640 * 640)` 缓冲区里。

### 第 5 步：执行推理 + 读取张量数据
- 构造 `new ort.Tensor('float32', prepared.input, [1, 3, 640, 640])`；
- 调用 `await runtime.session.run({ [inputName]: tensor })`；
- **WebGPU 细节**：如果输出张量还在显存里（`output.location !== 'cpu'`），调用 `await output.getData()` 异步把结果从显存拷回 CPU 内存；WASM 模式则直接读 `output.data`。

### 第 6 步：解码 `[1, 7, 8400]` + 坐标还原 + 按类别 NMS
- 这一步在 `decodeOutput()` 里完成（很多同学说不清模型输出长啥样，记住这个数字老师直接刮目相看！）：
  - YOLOv8s 在 640×640 下会一次性预测 **8,400 个候选框**（来自 80×80 + 40×40 + 20×20 三个尺度的特征图：`6400 + 1600 + 400 = 8400`）；
  - 每个候选框有 **7 个数字**（三分类）：前 4 个是 `cx, cy, w, h`，后 3 个是 3 个类别的置信度分数；
  - 挑出最高分类别，过滤掉 `< confThreshold` 的低分框；
  - **坐标还原回原图**：减去灰边 `padX / padY`，再除以 `scale`，并裁剪到 `[0, imageWidth]` 和 `[0, imageHeight]`；
  - 按置信度从高到低排序，执行 **按类别 NMS（IoU > iouThreshold 抑制）**，最多保留 `MAX_DETECTIONS = 300` 个框；
  - 把原始类别映射到统一的三分类中文语义。

### 第 7 步：Canvas 绘框 + 轻量遥测上报
- 单图模式用 `drawImages()` 在 Canvas 上画绿/红/橙框和中文标签，生成可下载的 PNG；
- 实时视频模式直接在 `predictVideoFrame` 里把画面画到预览 Canvas，省去重复编码；
- 完成后异步通过 `api.browserTelemetry` 上报本次推理引擎（`webgpu` 或 `wasm`）、推理耗时、总耗时和图片尺寸（不影响主流程）。

---

## 三、WebGPU / WASM——老师最爱追问的 5 个“为什么”

1. **Q：你们为什么要在浏览器里再写一遍预处理和 NMS，不能直接调 Python 吗？**
   - **答**：Python 的 Ultralytics 库没法在浏览器里运行。ONNX 导出的只是神经网络纯计算图（输入 `[1, 3, 640, 640]` 张量，输出 `[1, 7, 8400]` 原始张量），不包含 Letterbox 缩放和 NMS 后处理，所以我们在 TypeScript 里按完全相同的数学标准手写了 `prepareInput` 和 `decodeOutput`，确保浏览器算出来的结果和服务端一致。
2. **Q：为什么图片缩放时要填 `rgb(114, 114, 114)` 的灰边（Letterbox），直接强行拉伸成正方形不行吗？**
   - **答**：强行拉伸会把瘦长脸压成大饼脸，破坏人脸和口罩的长宽比特征，导致检测精度下降。Letterbox 等比缩放加灰边填充是 YOLO 训练和推理的标准做法，`114` 是灰度中值附近，对卷积特征干扰最小。
3. **Q：为什么浏览器本地推理也要 HTTPS 或 localhost？**
   - **答**：两个浏览器原生安全 API 都强制要求安全上下文：一是 `navigator.gpu`（WebGPU），二是 `crypto.subtle`（用来校验模型文件的 SHA-256 指纹）。
4. **Q：为什么你们还要把 ONNX 模型从服务器下到浏览器？40 多 MB 不会很慢吗？**
   - **答**：只需要在首次切换模型时加载一次（局域网或本地不到 1 秒），加载并预热后就常驻浏览器内存里，之后的每一帧检测都是零网络传输的纯本地计算，特别适合多人并发访问或隐私敏感场景；并且也支持直接选择本机硬盘里的 `.onnx` 文件，连下载都省了。
5. **Q：浏览器里跑多了会不会内存爆掉？你们怎么防内存泄漏？**
   - **答**：做了三处防泄漏优化：① 复用 `preprocessCanvas`、`Float32Array` 输入缓冲和 `previewCanvas`，不每帧新建；② 每次解码 `ImageBitmap` 都在 `finally` 里 `bitmap.close()`，视频预览每次换新帧都 `URL.revokeObjectURL` 释放旧帧；③ 切换模型或销毁客户端时调用 `dispose()` 执行 `session.release()` 释放显存/WASM 内存。
