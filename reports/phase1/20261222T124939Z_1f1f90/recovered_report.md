# 第一轮全量执行失败记录

根据本轮实际 JUnit 记录恢复：83 通过、3 失败、7 错误、0 跳过。

六图共享准备过程在 1920×1080 图片绘制时出现 OpenCV 内存分配错误，导致七个用例准备失败；CPU、并发参数和原 Streamlit 冒烟用例随后也出现内存分配失败。原运行器在转发含 emoji 的日志时触发 GBK UnicodeEncodeError，未保存完整总报告。

本轮仅依据已有 JUnit 恢复实际用例状态；没有补造 pytest 退出码、执行后的环境或保护校验结果。后续运行器使用 UTF-8 输出，并在测试子进程限制 OpenCV/PyTorch 线程数为 1。

[实际 JUnit](junit.xml) · [保留日志](pytest.log) · [恢复后的机器可读记录](recovered_report.json) · [后续完整通过记录](../20261222T125502Z_19f764/report.md)
