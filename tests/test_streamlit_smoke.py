import hashlib

import pytest

from conftest import APP_DIR, write_json


@pytest.mark.streamlit_smoke
def test_unchanged_streamlit_modes_without_real_camera(artifact_dir):
    from streamlit.testing.v1 import AppTest

    app_path = APP_DIR / "app.py"
    before = hashlib.sha256(app_path.read_bytes()).hexdigest()
    app = AppTest.from_file(str(app_path), default_timeout=60).run()
    evidence = {"app_sha256_before": before, "modes": {}, "real_camera_tested": False}

    def record(mode):
        evidence["modes"][mode] = {
            "exceptions": [exception.message for exception in app.exception],
            "metrics": [{"label": metric.label, "value": metric.value} for metric in app.metric],
        }
        write_json(artifact_dir / "streamlit_smoke.json", evidence)
        assert len(app.exception) == 0

    record("image_default_real_inference")
    assert len(app.metric) == 4
    assert len(app.get("download_button")) == 1
    modes = app.sidebar.radio[0].options
    assert len(modes) == 4
    for mode in modes[1:]:
        app.sidebar.radio[0].set_value(mode).run()
        record(mode)
    # Exercise the existing local-camera view with the toggle off, without opening hardware.
    app.sidebar.radio[0].set_value(modes[2]).run()
    source_radio = next(radio for radio in app.radio if radio.label == "输入源选择")
    source_radio.set_value("调用本机摄像头（实时流）").run()
    record("local_camera_toggle_off")
    assert app.toggle[0].value is False
    after = hashlib.sha256(app_path.read_bytes()).hexdigest()
    evidence["app_sha256_after"] = after
    evidence["app_unchanged"] = before == after
    write_json(artifact_dir / "streamlit_smoke.json", evidence)
    assert before == after
