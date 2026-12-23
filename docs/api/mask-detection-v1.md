# 口罩检测 API v1

状态：与后端 Pydantic schema 和路由同步的当前接口契约。HTTP 定义由 FastAPI OpenAPI 生成，服务启动后在 /docs 查看；WebSocket 协议由本文件定义。Uvicorn 应将单帧大小限制设为 10 MiB。

## 错误响应

错误统一返回 HTTP 状态码和包含错误码、中文提示、请求 ID 的 JSON。服务器不会向客户端暴露磁盘路径。

| HTTP | 错误码 | 说明 |
|---:|---|---|
| 404 | MODEL_NOT_FOUND、EXAMPLE_NOT_FOUND、EVALUATION_ASSET_NOT_FOUND、VIDEO_NOT_FOUND | ID 不在白名单、资源不存在或任务过期 |
| 408 | STREAM_TIMEOUT | WebSocket 等待帧头或帧超时 |
| 413 | FILE_TOO_LARGE、IMAGE_TOO_LARGE、VIDEO_TOO_LARGE、VIDEO_TOO_LONG、STREAM_MESSAGE_TOO_LARGE | 输入超过配置限制 |
| 415 | UNSUPPORTED_IMAGE、UNSUPPORTED_VIDEO | 媒体类型不受支持 |
| 422 | INVALID_REQUEST、INVALID_OPTIONS、EMPTY_FILE、INVALID_IMAGE、INVALID_VIDEO、INVALID_STREAM_MESSAGE、INVALID_STREAM_CONFIG、INVALID_FRAME_HEADER | 请求、内容或实时协议无效 |
| 429 | INFERENCE_BUSY、VIDEO_BUSY | 有界推理队列或任务容量已满 |
| 503 | SERVICE_NOT_READY、MODEL_UNAVAILABLE、CUDA_UNAVAILABLE | 模型未预热、权重缺失、模型后端失败或请求设备无法满足 |

## HTTP 路由

| 方法 / 路径 | 成功 | 行为 |
|---|---|---|
| GET /api/v1/health | 200 | 进程存活，不触发权重加载 |
| GET /api/v1/ready | 200 / 503 | 默认权重预热后报告实际推理设备 |
| GET /api/v1/models | 200 | 四个模型白名单、权重是否存在、活动模型和设备；不返回本机路径 |
| GET /api/v1/examples | 200 | 六张示例图 ID、名称与白名单图片地址 |
| GET /api/v1/examples/{example_id}/image | image | 仅返回登记的示例图 |
| GET /api/v1/evaluation | 200 | 历史结果、分类统计和存在的评测图引用；明确表示并非当前实测 |
| GET /api/v1/evaluation/assets/{asset_id} | image | 仅返回登记的历史评测图 |
| POST /api/v1/detections/image | 200 | 图片或浏览器拍照，multipart/form-data，立即返回检测 JSON |
| POST /api/v1/videos | 202 | 有界上传后返回进程内任务 ID |
| GET /api/v1/videos/{job_id} | 200 | 任务进度、检测结果、对应缩略图 Base64 快照 |
| GET /api/v1/videos/{job_id}/preview | 200 / 204 | 独立无缓存 JPEG 预览；前端叠框使用同一任务 JSON 内的快照 |
| DELETE /api/v1/videos/{job_id} | 200 | 幂等请求取消，当前帧结束后进入 cancelled 状态 |

## 图片检测

必填字段 file。选项 model_id 默认 unified-pt，只允许 unified-pt、unified-onnx、baseline-s、baseline-n。confidence 默认 0.4，iou 默认 0.45；均要求有限值且范围 0–1。服务端校验内容确为 JPEG/PNG、最大 10 MiB 和 20 MP，并校正 EXIF 朝向；上传图不写入长期存储。

上传在解析 multipart 前预留容量，并逐块统计收到的请求体。图片请求最多同时占用 8 个槽位；视频上传和未终态任务合计最多 2 个。请求体上限为对应文件限额加 64 KiB 表单余量；Content-Length 超限时提前拒绝，无长度或低报长度也不能绕过限制。文件本身仍受上述大小限制。超限返回统一 413，容量不足返回 429。

检测响应中的 width/height 是方向校正后的源图尺寸。每个 bbox_xyxy 是 [x1, y1, x2, y2] 的源图像素坐标；confidence 是 0–1 数值。类别分组为 compliant、non_compliant、incorrect 或 unknown，各组数相加应等于 total。unknown 不计入合规。

    {
      "request_id": "...",
      "model_id": "unified-pt",
      "device": "cpu",
      "width": 400,
      "height": 267,
      "detections": [{
        "class_id": 0,
        "raw_label": "with_mask",
        "label": "已佩戴口罩",
        "group": "compliant",
        "confidence": 0.91,
        "bbox_xyxy": [12, 18, 94, 130]
      }],
      "summary": {"total": 1, "compliant": 1, "non_compliant": 0, "incorrect": 0, "unknown": 0},
      "inference_ms": 82.1,
      "service_ms": 86.0
    }

## 视频

multipart 字段与图片相同。最大 100 MiB、120 秒、3600 帧、1920×1080。支持 MP4/MOV/AVI/M4V；FFmpeg 只处理本机文件与管道。服务自生成临时名，不使用上传文件名拼磁盘路径。

视频按显示旋转信息校正朝向，检测结果与预览使用校正后的尺寸。固定尺寸解码支持 90° 整数倍方向（含负角度）；其他旋转角度需先转换为常规视频，服务返回 INVALID_VIDEO。

任务状态为 queued/running/succeeded/failed/cancelled。目标数是最近处理帧里的框数，不代表跨帧去重人数。任务驻留在单一进程内；服务重启后状态丢失，应重新上传。

## WebSocket /api/v1/streams/detect

1. 建立连接后发送 JSON 配置：type=configure、model_id、confidence、iou。
2. 收到 type=configured 和 request_id 后再送帧。
3. 每帧依次发送 JSON 文本头 {"type":"frame","frame_id":0} 和一条 JPEG 二进制；帧号必须递增。
4. 收到 type=result、相同 frame_id 和完整检测响应后，把框叠到对应捕获图。
5. 错误返回 type=error、稳定 error.code/message 与 request_id，错误协议随后关闭连接。

配置在连接开始时固定；当前协议不支持运行中重新发送 configure。调整模型或阈值后，客户端需关闭当前连接并用新参数建立连接。

最多四条实时流、每条一帧在途；超容量返回 1013，空闲超时 30 秒。图片校验和推理队列限制同样适用。生产使用同源 HTTPS/WSS。
