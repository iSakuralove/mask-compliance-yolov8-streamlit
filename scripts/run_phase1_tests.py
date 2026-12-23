"""Run Phase 1 tests and preserve real execution and static-check evidence separately."""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import uuid
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP_DIR = ROOT / "Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit"
PACKAGES = (
    "ultralytics", "torch", "torchvision", "opencv-python", "numpy", "Pillow",
    "pytest", "streamlit", "onnx", "onnxruntime-gpu",
)


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def environment() -> dict:
    packages = {}
    for name in PACKAGES:
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "NOT_INSTALLED"
    return {"python": platform.python_version(), "executable": sys.executable, "platform": platform.platform(), "packages": packages}


def protected_snapshot() -> dict:
    files = [APP_DIR / name for name in (
        "app.py", "app_original_en.py", "utils.py", "requirements.txt", "config_facemask_detection.yaml",
    )]
    files += [ROOT / name for name in (
        "prepare_unified_dataset.py", "train_and_eval_yolov8s.py", "benchmark_eval.py",
        "verify_app_ui.py", "start_mask_demo.ps1", "start_mask_demo.bat",
    )]
    for folder in ("model", "test_images", "assets/metrics"):
        files += sorted((APP_DIR / folder).rglob("*"))
    hashes = {}
    for path in files:
        if path.is_file():
            with path.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            hashes[path.relative_to(ROOT).as_posix()] = {"sha256": digest, "size_bytes": path.stat().st_size}
    training = {}
    for folder in ("datasets", "runs_retrain"):
        for path in sorted((ROOT / folder).rglob("*")):
            if path.is_file():
                stat = path.stat()
                training[path.relative_to(ROOT).as_posix()] = {"size_bytes": stat.st_size, "mtime_ns": stat.st_mtime_ns}
    return {"protected_file_hashes": hashes, "training_file_metadata": training}


def compare_snapshots(before: dict, after: dict) -> dict:
    changes = {}
    for key in ("protected_file_hashes", "training_file_metadata"):
        old, new = before[key], after[key]
        changes[key] = [name for name in sorted(set(old) | set(new)) if old.get(name) != new.get(name)]
    return {
        "passed": not any(changes.values()),
        "sha256_verified_files": len(before["protected_file_hashes"]),
        "training_metadata_verified_files": len(before["training_file_metadata"]),
        "changes": changes,
        "scope": "Protected app/weights/examples/metrics/scripts: full SHA-256. Training trees: file list, size and mtime_ns only; no full dataset rehash.",
    }


def static_checks() -> tuple[list[dict], dict]:
    results = []
    manifest = {}
    paths = sorted((ROOT / "mask_detection").glob("*.py")) + sorted((ROOT / "tests").glob("*.py"))
    paths += [Path(__file__).resolve()]
    for path in paths:
        relative = path.relative_to(ROOT).as_posix()
        source = path.read_text(encoding="utf-8")
        manifest[relative] = hashlib.sha256(path.read_bytes()).hexdigest()
        try:
            tree = ast.parse(source, filename=relative)
            compile(tree, relative, "exec")
            results.append({"execution_type": "static", "check": "python_syntax", "file": relative, "passed": True})
            if path.parent.name == "mask_detection":
                modules = []
                for node in ast.walk(tree):
                    if isinstance(node, ast.Import):
                        modules.extend(alias.name for alias in node.names)
                    elif isinstance(node, ast.ImportFrom) and node.module:
                        modules.append(node.module)
                forbidden = [module for module in modules if module.split(".")[0] in {"streamlit", "fastapi", "starlette", "pandas"}]
                results.append({"execution_type": "static", "check": "framework_independent_imports", "file": relative, "passed": not forbidden, "forbidden_imports": forbidden})
        except SyntaxError as exc:
            results.append({"execution_type": "static", "check": "python_syntax", "file": relative, "passed": False, "error": str(exc)})
    contract_path = ROOT / "config/model_contract.json"
    manifest[contract_path.relative_to(ROOT).as_posix()] = hashlib.sha256(contract_path.read_bytes()).hexdigest()
    return results, manifest


def junit_results(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    results = []
    for case in ET.parse(path).getroot().iter("testcase"):
        classname = case.get("classname", "")
        execution_type = (
            "real_weights_real_images" if "test_real_inference" in classname else
            "real_streamlit_apptest_no_real_camera" if "test_streamlit_smoke" in classname else
            "executed_unit_test_controlled_inputs"
        )
        status, detail = "passed", None
        for tag in ("failure", "error", "skipped"):
            child = case.find(tag)
            if child is not None:
                status, detail = tag, child.text or child.get("message")
                break
        results.append({"name": case.get("name"), "classname": classname, "execution_type": execution_type, "status": status, "duration_seconds": float(case.get("time", "0")), "detail": detail})
    return results


def markdown_report(report: dict, run_dir: Path) -> str:
    counts = report["counts"]
    lines = [
        "# Phase 1 可复现测试记录", "",
        f"- 执行时间（UTC）：{report['started_at_utc']}",
        f"- 请求设备：`{report['requested_device']}`；Python：`{report['environment_before']['python']}`",
        f"- Pytest 退出码：`{report['pytest_exit_code']}`；整体状态：`{report['status']}`",
        f"- 实际执行：{counts['passed']} 通过、{counts['failure']} 失败、{counts['error']} 错误、{counts['skipped']} 跳过。",
        f"- 静态检查：{sum(item['passed'] for item in report['static_checks'])}/{len(report['static_checks'])}。",
        f"- 依赖版本保持一致：`{report['packages_unchanged']}`。",
        f"- 测试前后保护校验：`{report['protected_files']['passed']}`；完整 SHA-256 {report['protected_files']['sha256_verified_files']} 个文件；训练文件元数据 {report['protected_files']['training_metadata_verified_files']} 个。",
        "", "## 六张现有示例图片（真实模型执行）", "",
        "| 图片 | 原图尺寸 | 已佩戴 | 未佩戴 | 不规范 | 模型推理 ms | 服务总耗时 ms | 重复推理 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    inference_path = run_dir / "real_inference.json"
    if inference_path.is_file():
        inference = json.loads(inference_path.read_text(encoding="utf-8"))
        model = inference["model"]
        lines += [
            f"| [{Path(sample['source']).name}]({sample['annotated_png']}) | {sample['first_result']['image_width']}×{sample['first_result']['image_height']} | {sample['first_result']['summary']['with_mask']} | {sample['first_result']['summary']['without_mask']} | {sample['first_result']['summary']['mask_weared_incorrect']} | {sample['first_result']['timing_ms']['inference']:.3f} | {sample['first_result']['timing_ms']['total']:.3f} | {sample['checks']['repeated_prediction']} |"
            for sample in inference["samples"]
        ]
        lines += ["", f"实际设备：`{model['device']}` / {model['device_name']}；格式：`{model['model_format']}`；实际网络输入：`{model['input_shape']}`。", f"权重版本：`{model['checkpoint_ultralytics_version']}`；运行时 Ultralytics：`{model['runtime_ultralytics_version']}`；PyTorch：`{model['runtime_torch_version']}`。"]
    else:
        lines += ["", "没有生成六图真实推理记录，不能认定该项通过。"]
    lines += [
        "", "## 证据与范围", "",
        "- [机器可读总报告](report.json)、[完整执行日志](pytest.log)、[JUnit](junit.xml)、[源码指纹](source_manifest.json)。",
        "- 每张图片的 JSON 保存全部检测框、两个真实推理结果、逐项断言、字体、输入/输出 SHA-256；PNG 保存中文标注结果。",
        "- 单元测试中的未知类别、替换权重、加载失败及非法输入属于实际执行的控制输入测试，不是对真实模型精度的评价。",
        "- 静态语法与导入检查独立记录，不能替代真实模型测试。",
        "- Streamlit 使用真实 AppTest，默认图片实际推理；拍照、视频未上传和摄像头关闭状态只做页面冒烟，没有实际摄像头或长视频验收。",
        "- timing_ms.total 包含指纹校验、参数校验、锁等待、推理及结果转换；不包含解码、绘制、HTTP 或浏览器传输。单次时间不是性能基准。",
        "- datasets/runs_retrain 比较文件列表、大小和修改时间；本阶段没有重新执行全量数据集评估。",
    ]
    failures = [item for item in report["tests"] if item["status"] in {"failure", "error"}]
    if failures:
        lines += ["", "## 实际失败项", ""] + [f"- `{item['classname']}.{item['name']}`：查看 JUnit 和日志。" for item in failures]
    return "\n".join(lines) + "\n"


def main() -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="auto, cpu, or cuda:N")
    args = parser.parse_args()
    started = datetime.now(timezone.utc)
    run_dir = ROOT / "reports/phase1" / f"{started:%Y%m%dT%H%M%SZ}_{uuid.uuid4().hex[:6]}"
    run_dir.mkdir(parents=True, exist_ok=False)
    before = protected_snapshot()
    before_env = environment()
    checks, manifest = static_checks()
    write_json(run_dir / "environment_before.json", before_env)
    write_json(run_dir / "source_manifest.json", manifest)
    command = [sys.executable, "-m", "pytest", "tests", "-v", "--phase1-artifacts", str(run_dir), "--inference-device", args.device, "--junitxml", str(run_dir / "junit.xml")]
    env = os.environ.copy()
    env.update({
        "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8", "YOLO_AUTOINSTALL": "false",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false",
        "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    })
    print(f"Evidence directory: {run_dir}", flush=True)
    with (run_dir / "pytest.log").open("w", encoding="utf-8") as log:
        with subprocess.Popen(command, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace") as process:
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                log.flush()
                print(line, end="", flush=True)
            exit_code = process.wait()
    after_env = environment()
    write_json(run_dir / "environment_after.json", after_env)
    protected = compare_snapshots(before, protected_snapshot())
    tests = junit_results(run_dir / "junit.xml")
    counts = {status: sum(test["status"] == status for test in tests) for status in ("passed", "failure", "error", "skipped")}
    packages_unchanged = before_env["packages"] == after_env["packages"]
    passed = exit_code == 0 and bool(tests) and all(item["passed"] for item in checks) and protected["passed"] and packages_unchanged
    report = {
        "started_at_utc": started.isoformat(), "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "requested_device": args.device, "pytest_command": command, "pytest_exit_code": exit_code,
        "status": "passed" if passed else "failed", "counts": counts, "tests": tests,
        "environment_before": before_env, "environment_after": after_env,
        "packages_unchanged": packages_unchanged, "static_checks": checks, "protected_files": protected,
        "test_environment": {key: env[key] for key in (
            "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
            "YOLO_AUTOINSTALL", "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
        )},
    }
    original_path = ROOT / "reports/phase1/protected_files_before.json"
    if original_path.is_file():
        report["since_phase1_start"] = compare_snapshots(json.loads(original_path.read_text(encoding="utf-8")), protected_snapshot())
        if not report["since_phase1_start"]["passed"]:
            passed = False
            report["status"] = "failed"
    write_json(run_dir / "report.json", report)
    (run_dir / "report.md").write_text(markdown_report(report, run_dir), encoding="utf-8")
    print(f"Phase 1 status: {report['status']}; counts: {counts}; report: {run_dir / 'report.md'}", flush=True)
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
