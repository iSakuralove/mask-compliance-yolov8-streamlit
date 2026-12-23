"""Verify the running Phase 2 HTTP and WebSocket adapters with real assets."""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import websocket

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "Face-Mask-Detection-with-YOLOv8-OpenCV-and-Streamlit"
OUT_ROOT = ROOT / "reports" / "phase2" / "api"
EXPECTED = {
    "demo_crowd_mixed": {"total": 10, "with_mask": 7, "without_mask": 3, "mask_weared_incorrect": 0},
    "demo_incorrect_wear": {"total": 5, "with_mask": 2, "without_mask": 1, "mask_weared_incorrect": 2},
    "demo_mask_man": {"total": 1, "with_mask": 1, "without_mask": 0, "mask_weared_incorrect": 0},
    "demo_mask_woman": {"total": 1, "with_mask": 1, "without_mask": 0, "mask_weared_incorrect": 0},
    "demo_nomask_man": {"total": 1, "with_mask": 0, "without_mask": 1, "mask_weared_incorrect": 0},
    "demo_nomask_woman": {"total": 1, "with_mask": 0, "without_mask": 1, "mask_weared_incorrect": 0},
}
FILES = {
    "demo_crowd_mixed": "demo_crowd_mixed.png",
    "demo_incorrect_wear": "demo_incorrect_wear.png",
    "demo_mask_man": "demo_mask_man.jpg",
    "demo_mask_woman": "demo_mask_woman.jpg",
    "demo_nomask_man": "demo_nomask_man.jpg",
    "demo_nomask_woman": "demo_nomask_woman.jpg",
}
MODEL_IDS = {"unified_pt", "unified_onnx", "baseline_pt", "original_7cls_pt"}


def response_summary(response: httpx.Response) -> dict:
    body = response.json()
    summary = body.get("summary")
    return {
        "status_code": response.status_code,
        "request_id": response.headers.get("x-request-id"),
        "summary": summary,
        "image_width": body.get("image_width"),
        "image_height": body.get("image_height"),
        "bbox_format": body.get("bbox_format"),
        "bbox_coordinate_space": body.get("bbox_coordinate_space"),
        "device": body.get("device"),
        "timing_ms": body.get("timing_ms"),
        "processing_ms": body.get("processing_ms"),
        "detection_count": len(body.get("detections", [])),
        "annotation_mime_type": body.get("annotation", {}).get("mime_type"),
        "original_mime_type": (body.get("original") or {}).get("mime_type"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    args = parser.parse_args()
    base_url = args.base_url.rstrip("/")
    os.environ["NO_PROXY"] = "127.0.0.1,localhost"
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = OUT_ROOT / timestamp
    output.mkdir(parents=True, exist_ok=True)
    records: dict = {"execution_type": "real_http_and_websocket_against_running_service", "base_url": base_url, "samples": {}, "checks": {}}
    with httpx.Client(base_url=base_url, timeout=120, trust_env=False) as client:
        health = client.get("/api/v1/health")
        health.raise_for_status()
        model = health.json()["model"]
        records["model"] = {key: model[key] for key in ("model_id", "display_name", "engine", "class_count", "contract_id", "sha256", "task", "model_format", "input_shape", "device", "device_name", "checkpoint_ultralytics_version", "runtime_ultralytics_version")}
        model_list = client.get("/api/v1/models")
        model_list.raise_for_status()
        model_options = model_list.json()
        records["model_catalog"] = {
            "active_model_id": model_options.get("active_model_id"),
            "model_ids": [item.get("model_id") for item in model_options.get("models", [])],
            "class_counts": {item.get("model_id"): item.get("class_count") for item in model_options.get("models", [])},
        }
        records["checks"]["four_verified_models_listed"] = (
            set(records["model_catalog"]["model_ids"]) == MODEL_IDS
            and all(item.get("available") for item in model_options.get("models", []))
        )
        samples = client.get("/api/v1/samples")
        samples.raise_for_status()
        records["checks"]["sample_list_six"] = len(samples.json()["samples"]) == 6
        for key, filename in FILES.items():
            response = client.post(f"/api/v1/samples/{key}/predict", json={"conf": 0.40, "iou": 0.45})
            response.raise_for_status()
            record = response_summary(response)
            record["expected_summary"] = EXPECTED[key]
            record["summary_matches_phase1"] = record["summary"] == EXPECTED[key]
            records["samples"][key] = record
        invalid = client.post("/api/v1/samples/missing-sample/predict", json={"conf": 0.40, "iou": 0.45})
        records["invalid_sample"] = {"status_code": invalid.status_code, "body": invalid.json()}
        invalid_parameter = client.post("/api/v1/samples/demo_crowd_mixed/predict", json={"conf": 1.5, "iou": 0.45})
        records["invalid_parameter"] = {"status_code": invalid_parameter.status_code, "body": invalid_parameter.json()}
        empty = client.post("/api/v1/predict/file", files={"file": ("empty.png", b"", "image/png")}, data={"conf": "0.40", "iou": "0.45"})
        records["empty_upload"] = {"status_code": empty.status_code, "body": empty.json()}
        evaluation = client.get("/api/v1/evaluation")
        evaluation.raise_for_status()
        records["evaluation"] = {"comparison_rows": len(evaluation.json()["comparison"]), "training_epochs": evaluation.json()["training"]["epochs"], "execution_type": evaluation.json()["execution_type"]}

        switched = client.post("/api/v1/model/select", json={"model_id": "unified_onnx"})
        switched.raise_for_status()
        switched_model = switched.json()["model"]
        onnx_prediction = client.post("/api/v1/samples/demo_crowd_mixed/predict", json={"conf": 0.40, "iou": 0.45})
        onnx_prediction.raise_for_status()
        onnx_body = onnx_prediction.json()
        records["model_switch"] = {
            "selection_status_code": switched.status_code,
            "selected_model_id": switched.json().get("active_model_id"),
            "selected_format": switched_model.get("model_format"),
            "selected_engine": switched_model.get("engine"),
            "prediction_model_id": onnx_body.get("model_id"),
            "prediction_engine": onnx_body.get("engine"),
            "prediction_summary": onnx_body.get("summary"),
        }
        records["checks"]["onnx_switch_and_real_prediction"] = (
            records["model_switch"]["selected_model_id"] == "unified_onnx"
            and records["model_switch"]["selected_format"] == "onnx"
            and records["model_switch"]["selected_engine"] == "ONNX Runtime"
            and records["model_switch"]["prediction_model_id"] == "unified_onnx"
            and records["model_switch"]["prediction_engine"] == "ONNX Runtime"
            and records["model_switch"]["prediction_summary"] == EXPECTED["demo_crowd_mixed"]
        )
        restored = client.post("/api/v1/model/select", json={"model_id": "unified_pt"})
        restored.raise_for_status()
        records["model_switch"]["restored_model_id"] = restored.json().get("active_model_id")
        records["checks"]["model_restored_to_default"] = records["model_switch"]["restored_model_id"] == "unified_pt"
        unknown_model = client.post("/api/v1/model/select", json={"model_id": "missing_model"})
        records["unknown_model"] = {"status_code": unknown_model.status_code, "body": unknown_model.json()}
        records["checks"]["unknown_model_rejected_without_switch"] = (
            unknown_model.status_code == 404
            and unknown_model.json().get("error", {}).get("code") == "model_not_found"
            and client.get("/api/v1/health").json()["model"]["model_id"] == "unified_pt"
        )

    image_bytes = (APP / "test_images" / FILES["demo_crowd_mixed"]).read_bytes()
    url = urlsplit(base_url)
    ws_url = ("wss" if url.scheme == "https" else "ws") + "://" + url.netloc + "/api/v1/stream"
    ws = websocket.create_connection(ws_url, timeout=120, origin=base_url)
    try:
        ready = json.loads(ws.recv())
        header = json.dumps({"type": "frame", "frame_id": 0, "conf": 0.40, "iou": 0.45}).encode("utf-8")
        packet = len(header).to_bytes(4, "big") + header + image_bytes
        ws.send_binary(packet)
        result = json.loads(ws.recv())
        ws.send_binary(packet)
        stale = json.loads(ws.recv())
        records["websocket"] = {
            "ready_type": ready.get("type"), "ready_device": ready.get("model", {}).get("device"),
            "result_type": result.get("type"), "result_frame_id": result.get("frame_id"),
            "result_summary": (result.get("result") or {}).get("summary"),
            "frame_protocol": ready.get("frame_protocol"),
            "images_returned": any(key in (result.get("result") or {}) for key in ("annotation", "original")),
            "stale_type": stale.get("type"), "stale_code": (stale.get("error") or {}).get("code"),
        }
    finally:
        ws.close()

    records["checks"].update({
        "six_real_http_summaries_match_phase1": all(item["summary_matches_phase1"] for item in records["samples"].values()),
        "http_coordinate_contract": all(item["bbox_format"] == "xyxy" and item["bbox_coordinate_space"] == "original_image_pixels" for item in records["samples"].values()),
        "http_png_outputs": all(item["annotation_mime_type"] == "image/png" and item["original_mime_type"] == "image/png" for item in records["samples"].values()),
        "invalid_sample_rejected": records["invalid_sample"]["status_code"] == 404,
        "invalid_parameter_rejected": records["invalid_parameter"]["status_code"] == 422,
        "empty_upload_rejected": records["empty_upload"]["status_code"] in (413, 422),
        "evaluation_snapshot_read": records["evaluation"]["comparison_rows"] == 4 and records["evaluation"]["training_epochs"] == 40,
        "websocket_frame_result": records["websocket"]["ready_type"] == "ready" and records["websocket"]["result_type"] == "result" and records["websocket"]["result_frame_id"] == 0,
        "websocket_stale_frame_rejected": records["websocket"]["stale_type"] == "error" and records["websocket"]["stale_code"] == "stale_frame",
        "websocket_binary_data_only": records["websocket"]["frame_protocol"] == "binary-v1" and not records["websocket"]["images_returned"],
    })
    records["passed"] = all(records["checks"].values())
    (output / "api-record.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(output), "passed": records["passed"], "checks": records["checks"]}, ensure_ascii=False))
    if not records["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
