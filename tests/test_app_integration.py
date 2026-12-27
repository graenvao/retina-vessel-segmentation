"""Opt-in real Streamlit + original checkpoint inference regression test.

RUN_MODEL_INTEGRATION=1 python -m pytest -q tests/test_app_integration.py
"""
import io
import json
import os
import zipfile

import pytest

pytestmark = pytest.mark.skipif(
    os.getenv("RUN_MODEL_INTEGRATION") != "1",
    reason="opt-in model/Streamlit integration; materialized Git LFS checkpoint required",
)


def test_real_app_inspection_and_source_state():
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_file("app.py", default_timeout=180).run()
    assert not app.exception
    assert app.selectbox[0].value == "dev-23"
    app.button[0].click().run()
    assert not app.exception
    assert app.session_state.segmentation["scores"].shape == (584, 565)
    assert app.session_state.segmentation["checkpoint"]["matches_manifest"]
    assert app.metric[0].label == "Dice overlap"
    assert float(app.metric[0].value) == pytest.approx(.661, abs=.002)
    before = app.metric[0].value
    elapsed = app.session_state.segmentation["seconds"]
    app.slider[0].set_value(.30).run()
    assert not app.exception
    assert app.metric[0].value != before
    assert app.session_state.segmentation["seconds"] == elapsed

    app.radio[1].set_value("Error map").run()
    assert not app.exception
    app.button[1].click().run()
    assert not app.exception
    with zipfile.ZipFile(io.BytesIO(app.session_state.prepared_export[1])) as archive:
        assert archive.testzip() is None
        record = json.loads(archive.read("analysis.json"))
        assert record["threshold"] == .30
        assert record["checkpoint"]["matches_manifest"] is True

    app.selectbox[0].set_value("test-01").run()
    assert "segmentation" not in app.session_state
    assert "prepared_export" not in app.session_state
    app.button[0].click().run()
    assert not app.exception
    assert app.session_state.segmentation["truth"] is None
    assert not any(m.label == "Dice overlap" for m in app.metric)
    app.toggle[0].set_value(True).run()
    assert not app.session_state.segmentation["tta"]
    app.button[0].click().run()
    assert not app.exception
    assert app.session_state.segmentation["tta"] is True

    app.radio[0].set_value("Upload de-identified image").run()
    assert not app.exception
    assert "segmentation" not in app.session_state
    assert app.button[0].disabled
