from concurrent.futures import ThreadPoolExecutor

import pytest

from mask_detection import CLASS_NAMES, ImageCodec, InferenceService, ModelManager
from conftest import APP_DIR, DEMO_NAMES, same_detections, write_json

pytestmark = pytest.mark.integration


def test_actual_model_load_contract_and_cache(primary_manager, artifact_dir):
    model = primary_manager.load()
    assert primary_manager.load() is model
    assert model.task == "detect"
    assert model.names == dict(CLASS_NAMES)
    assert model.model.model[-1].nc == 3
    assert model.ckpt["train_args"]["imgsz"] == 640
    assert primary_manager.info.input_shape == (1, 3, 640, 640)
    assert primary_manager.info.model_format == "pt"
    assert primary_manager.info.checkpoint_ultralytics_version == "8.4.253"
    write_json(artifact_dir / "model_load.json", primary_manager.info.to_dict())


@pytest.mark.parametrize("name", DEMO_NAMES)
def test_existing_image_full_pipeline(real_runs, name):
    checks = real_runs[name]["record"]["checks"]
    assert all(checks.values()), {key: value for key, value in checks.items() if not value}


def test_six_examples_cover_all_three_actual_classes(real_runs):
    observed = {d.class_id for run in real_runs.values() for d in run["first"].detections}
    assert observed == {0, 1, 2}


def test_explicit_cpu_reports_actual_cpu(artifact_dir):
    manager = ModelManager(device="cpu")
    image = ImageCodec().read(APP_DIR / "test_images" / "demo_mask_man.jpg")
    result = InferenceService(manager).predict_image(image, 0.40, 0.45)
    assert result.device == manager.info.device == "cpu"
    assert result.summary["total"] > 0
    write_json(artifact_dir / "cpu_smoke.json", {"model": manager.info.to_dict(), "result": result.to_dict()})


def test_concurrent_parameter_settings_are_serialized(primary_manager, artifact_dir):
    service = InferenceService(primary_manager)
    image = ImageCodec().read(APP_DIR / "test_images" / "demo_incorrect_wear.png")
    settings = (0.40, 0.90)
    baseline = {conf: service.predict_image(image, conf, 0.45) for conf in settings}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(service.predict_image, image, conf, 0.45) for conf in settings]
        actual = [future.result() for future in futures]
    checks = [same_detections(baseline[conf], result) for conf, result in zip(settings, actual, strict=True)]
    write_json(artifact_dir / "concurrent_parameters.json", {
        "checks": checks,
        "results": [{"conf": conf, "result": result.to_dict()} for conf, result in zip(settings, actual, strict=True)],
        "scope": "Two concurrent Python callers with distinct thresholds; not a multi-user load or FPS benchmark.",
    })
    assert all(checks)
