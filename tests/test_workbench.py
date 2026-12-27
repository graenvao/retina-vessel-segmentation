import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.workbench import (
    binary_image, checkpoint_info, error_image, export_bundle, load_sample,
    overlay_image, score_image, summarize, threshold_scores, validate_scores,
)


def test_fov_and_threshold_agreement():
    scores = np.array([[.7, .6, .9], [.2, .1, .2]], dtype=np.float32)
    fov = np.array([[1, 1, 0], [1, 1, 1]], dtype=bool)
    truth = np.array([[1, 0, 1], [1, 0, 0]], dtype=bool)
    low = summarize(scores, .5, truth, fov)
    assert low["region_pixels"] == 5 and low["predicted_pixels"] == 2
    assert low["comparison"]["dice"] == pytest.approx(.5)
    assert [low["comparison"][k] for k in ("tp", "fp", "fn", "tn")] == [1, 1, 1, 2]
    assert threshold_scores(scores, .65, fov).sum() == 1
    assert summarize(scores, .5, None, None)["comparison"] is None
    assert summarize(scores, .5, None, None)["region_pixels"] == 6


def test_validate_shape_score_and_mask():
    with pytest.raises(ValueError):
        validate_scores(np.ones((3, 2)), (3, 2))
    with pytest.raises(ValueError):
        validate_scores(np.array([[np.nan]]), (1, 1))
    with pytest.raises(ValueError):
        validate_scores(np.array([[1.1]]), (1, 1))
    with pytest.raises(ValueError):
        threshold_scores(np.ones((2, 3)), .5, np.zeros((2, 3), bool))
    with pytest.raises(ValueError):
        threshold_scores(np.ones((2, 3)), 1.01)


def test_sample_pair_and_unannotated_sample():
    annotated = load_sample("dev-23")
    original = annotated["original"]
    assert annotated["truth"].shape == annotated["fov"].shape == (original.height, original.width)
    assert annotated["fov"].any() and annotated["truth"].any()
    unlabeled = load_sample("test-01")
    assert unlabeled["truth"] is None and unlabeled["fov"] is None
    with pytest.raises(ValueError):
        load_sample("../../etc/passwd")


def test_checkpoint_pointer_and_hash(tmp_path):
    checkpoint = tmp_path / "model.pth"
    manifest = tmp_path / "manifest.json"
    checkpoint.write_text("version https://git-lfs.github.com/spec/v1\n")
    with pytest.raises(ValueError, match="LFS pointer"):
        checkpoint_info(checkpoint, manifest)
    checkpoint.write_bytes(b"example")
    import hashlib
    hexhash = hashlib.sha256(b"example").hexdigest()
    manifest.write_text(json.dumps({"sha256": hexhash, "bytes": 7}))
    assert checkpoint_info(checkpoint, manifest)["matches_manifest"]
    manifest.write_text(json.dumps({"sha256": "not matching", "bytes": 7}))
    assert not checkpoint_info(checkpoint, manifest)["matches_manifest"]


def test_native_rendering_and_export_round_trip():
    scores = np.array([[.2, .8], [.6, .3]], dtype=np.float32)
    original = Image.new("RGB", (2, 2), "black")
    truth = np.array([[False, True], [False, True]])
    fov = np.array([[True, True], [True, False]])
    mask = threshold_scores(scores, .5, fov)
    assert np.asarray(binary_image(mask)).ravel().tolist() == [0,255,255,0]
    assert overlay_image(original, mask, 0).tobytes() == original.tobytes()
    assert error_image(original, mask, truth, fov).size == original.size
    quantized = np.asarray(score_image(scores)).astype(float) / 65535
    assert np.allclose(scores, quantized, atol=1/65535)
    result = {
        "original": original, "scores": scores, "truth": truth, "fov": fov,
        "source": "test fixture", "source_kind": "fixture", "tta": False,
        "device": "cpu", "seconds": 1.0, "checkpoint": {"sha256": "fixture"},
    }
    payload = export_bundle(result, threshold=.5, opacity=.65)
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == {"analysis.json","README.txt","mask.png","scores_uint16.png","overlay.png","reference_annotation.png","error_map.png","fov.png"}
        report = json.loads(archive.read("analysis.json"))
        assert report["threshold"] == .5 and report["readout"]["comparison"]["tp"] == 1
        for name in ("mask.png","scores_uint16.png","overlay.png","reference_annotation.png","error_map.png","fov.png"):
            with Image.open(io.BytesIO(archive.read(name))) as img:
                assert img.size == original.size
        with Image.open(io.BytesIO(archive.read("scores_uint16.png"))) as img:
            assert np.allclose(np.asarray(img) / 65535, scores, atol=1/65535)
    result["truth"] = result["fov"] = None
    with zipfile.ZipFile(io.BytesIO(export_bundle(result,threshold=.5,opacity=.65))) as archive:
        assert "error_map.png" not in archive.namelist()
        assert json.loads(archive.read("analysis.json"))["readout"]["comparison"] is None
