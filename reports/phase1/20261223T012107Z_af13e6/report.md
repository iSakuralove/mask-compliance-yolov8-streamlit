# Phase 1 可复现测试记录

- 执行时间（UTC）：2026-12-23T01:21:07.121425+00:00
- 请求设备：`auto`；Python：`3.12.3`
- Pytest 退出码：`0`；整体状态：`passed`
- 实际执行：93 通过、0 失败、0 错误、0 跳过。
- 静态检查：25/25。
- 依赖版本保持一致：`True`。
- 测试前后保护校验：`True`；完整 SHA-256 32 个文件；训练文件元数据 16095 个。

## 六张现有示例图片（真实模型执行）

| 图片 | 原图尺寸 | 已佩戴 | 未佩戴 | 不规范 | 模型推理 ms | 服务总耗时 ms | 重复推理 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| [demo_crowd_mixed.png](demo_crowd_mixed_annotated.png) | 400×267 | 7 | 3 | 0 | 7.700 | 32.005 | True |
| [demo_incorrect_wear.png](demo_incorrect_wear_annotated.png) | 510×287 | 2 | 1 | 2 | 8.036 | 25.906 | True |
| [demo_mask_man.jpg](demo_mask_man_annotated.png) | 1920×1080 | 1 | 0 | 0 | 7.378 | 24.973 | True |
| [demo_mask_woman.jpg](demo_mask_woman_annotated.png) | 1920×1080 | 1 | 0 | 0 | 8.965 | 27.228 | True |
| [demo_nomask_man.jpg](demo_nomask_man_annotated.png) | 1920×1080 | 0 | 1 | 0 | 8.597 | 27.266 | True |
| [demo_nomask_woman.jpg](demo_nomask_woman_annotated.png) | 1920×1080 | 0 | 1 | 0 | 8.007 | 26.191 | True |

实际设备：`cuda:0` / NVIDIA GeForce RTX 3060；格式：`pt`；实际网络输入：`[1, 3, 640, 640]`。
权重版本：`8.4.253`；运行时 Ultralytics：`8.4.253`；PyTorch：`2.14.0+cu126`。

## 证据与范围

- [机器可读总报告](report.json)、[完整执行日志](pytest.log)、[JUnit](junit.xml)、[源码指纹](source_manifest.json)。
- 每张图片的 JSON 保存全部检测框、两个真实推理结果、逐项断言、字体、输入/输出 SHA-256；PNG 保存中文标注结果。
- 单元测试中的未知类别、替换权重、加载失败及非法输入属于实际执行的控制输入测试，不是对真实模型精度的评价。
- 静态语法与导入检查独立记录，不能替代真实模型测试。
- Streamlit 使用真实 AppTest，默认图片实际推理；拍照、视频未上传和摄像头关闭状态只做页面冒烟，没有实际摄像头或长视频验收。
- timing_ms.total 包含指纹校验、参数校验、锁等待、推理及结果转换；不包含解码、绘制、HTTP 或浏览器传输。单次时间不是性能基准。
- datasets/runs_retrain 比较文件列表、大小和修改时间；本阶段没有重新执行全量数据集评估。
