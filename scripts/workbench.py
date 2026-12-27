"""Native-resolution inspection, provenance and exports for Retina Workbench.

No medical interpretation is produced. The model outputs scores, not calibrated
probabilities or vessel disease classifications. Annotation comparisons are
restricted to explicitly paired DRIVE development images and their true FOV.
"""
from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image

from .metrics import metrics_from_counts

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT = ROOT / "output" / "unet_best.pth"
DRIVE = ROOT / "data" / "DRIVE"
SAMPLE_IDS = ("23", "35", "39", "36")
SAMPLE_LABELS = {
    **{f"dev-{i}": f"DRIVE {i} · development / annotated" for i in SAMPLE_IDS},
    "test-01": "DRIVE 01 · test / unannotated",
}
PALETTE = {"agreement": "#76dac1", "extra": "#f5b967", "missed": "#bc9cf2"}


def checkpoint_info(checkpoint: Path, manifest: Path | None = None) -> dict:
    """Hash actual materialized weights (never an LFS pointer)."""
    manifest = manifest or ROOT / "results" / "checkpoint_manifest.json"
    if not checkpoint.is_file():
        raise FileNotFoundError("Model weights are missing. Run git lfs pull and git lfs checkout.")
    sha = hashlib.sha256()
    with checkpoint.open("rb") as handle:
        header = handle.read(128)
        if header.startswith(b"version https://git-lfs.github.com/spec/v1"):
            raise ValueError("Model weights are a Git LFS pointer. Run git lfs install, git lfs pull, and git lfs checkout.")
        sha.update(header)
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(chunk)
    digest = sha.hexdigest()
    size = checkpoint.stat().st_size
    expected = json.loads(manifest.read_text(encoding="utf-8"))
    return {
        "sha256": digest,
        "bytes": size,
        "matches_manifest": digest == expected["sha256"] and size == expected["bytes"],
        "manifest_sha256": expected["sha256"],
        "architecture": "U-Net",
        "model_input": "512 × 512 grayscale; normalized to [0,1]",
        "native_output": "Bilinear resize of continuous model scores, before thresholding",
    }


def load_sample(sample_id: str, root: Path = DRIVE) -> dict:
    """Return an original image and only the explicitly paired native masks."""
    if sample_id not in SAMPLE_LABELS:
        raise ValueError("Unknown built-in sample.")
    if sample_id == "test-01":
        path = root / "test" / "images" / "01_test.tif"
        truth = fov = None
    else:
        ident = sample_id.removeprefix("dev-")
        path = root / "images" / f"{ident}_training.tif"
        with Image.open(root / "1st_manual" / f"{ident}_manual1.gif") as handle:
            truth = np.array(handle.convert("L")) > 0
        with Image.open(root / "1st_manual" / "mask" / f"{ident}_training_mask.gif") as handle:
            fov = np.array(handle.convert("L")) > 0
    with Image.open(path) as handle:
        original = handle.convert("RGB")
    shape = (original.height, original.width)
    if truth is not None and (truth.shape != shape or fov.shape != shape or not fov.any()):
        raise ValueError("Sample masks do not match its native image.")
    return {
        "original": original, "truth": truth, "fov": fov,
        "sample_id": sample_id,
        "source": SAMPLE_LABELS[sample_id],
        "source_kind": "DRIVE checkpoint-selection development split" if truth is not None else "DRIVE test (annotation unavailable)",
    }


def validate_scores(scores: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    scores = np.asarray(scores, dtype=np.float32)
    if scores.shape != (size[1], size[0]) or not np.isfinite(scores).all():
        raise ValueError("Model returned invalid native-resolution scores.")
    if (scores < 0).any() or (scores > 1).any():
        raise ValueError("Model scores must be inside [0,1].")
    return scores


def threshold_scores(scores: np.ndarray, threshold: float, fov: np.ndarray | None = None) -> np.ndarray:
    if not 0 < threshold < 1:
        raise ValueError("Threshold must be strictly between zero and one.")
    mask = np.asarray(scores) >= threshold
    if fov is not None:
        if fov.shape != mask.shape or not fov.any():
            raise ValueError("Field-of-view mask is empty or mismatched.")
        mask &= fov
    return mask


def summarize(scores: np.ndarray, threshold: float, truth: np.ndarray | None, fov: np.ndarray | None) -> dict:
    mask = threshold_scores(scores, threshold, fov)
    pixels = int(fov.sum()) if fov is not None else scores.size
    count = int(mask.sum())
    data = {
        "predicted_pixels": count,
        "region_pixels": pixels,
        "predicted_fraction": count / pixels,
        "region": "DRIVE supplied field of view" if fov is not None else "full image; no FOV annotation",
        "comparison": None,
    }
    if truth is not None:
        if fov is None or truth.shape != scores.shape:
            raise ValueError("Ground-truth comparison requires matching supplied FOV.")
        truth = np.asarray(truth, dtype=bool)
        counts = (
            int(np.count_nonzero(mask & truth & fov)),
            int(np.count_nonzero(mask & ~truth & fov)),
            int(np.count_nonzero(~mask & truth & fov)),
            int(np.count_nonzero(~mask & ~truth & fov)),
        )
        data["comparison"] = metrics_from_counts(*counts)
    return data


def binary_image(mask: np.ndarray) -> Image.Image:
    return Image.fromarray(mask.astype(np.uint8) * 255)


def score_image(scores: np.ndarray) -> Image.Image:
    return Image.fromarray(np.rint(scores * 65535).astype(np.uint16))


def overlay_image(original: Image.Image, mask: np.ndarray, opacity: float = 0.65) -> Image.Image:
    if original.size != (mask.shape[1], mask.shape[0]) or not 0 <= opacity <= 1:
        raise ValueError("Invalid overlay input.")
    base = original.convert("RGB")
    ink = Image.new("RGB", base.size, PALETTE["agreement"])
    return Image.composite(Image.blend(base, ink, opacity), base, binary_image(mask))


def heatmap_image(scores: np.ndarray) -> Image.Image:
    # Perceptually ordered dark -> cyan -> pale yellow score rendering.
    knots = np.array([0.0, 0.25, 0.65, 1.0])
    colors = np.array([[17, 25, 34], [32, 65, 86], [60, 160, 171], [255, 236, 180]])
    flat = scores.ravel()
    data = np.empty((scores.size, 3), np.uint8)
    for k in range(3):
        data[:, k] = np.rint(np.interp(flat, knots, colors[:, k])).astype(np.uint8)
    return Image.fromarray(data.reshape((*scores.shape, 3)))


def error_image(original: Image.Image, mask: np.ndarray, truth: np.ndarray, fov: np.ndarray) -> Image.Image:
    if mask.shape != truth.shape or mask.shape != fov.shape:
        raise ValueError("Comparison masks do not match.")
    canvas = Image.blend(original.convert("L").convert("RGB"), Image.new("RGB", original.size, (11, 17, 26)), .45)
    for color, pixels in [
        (PALETTE["agreement"], mask & truth & fov),
        (PALETTE["extra"], mask & ~truth & fov),
        (PALETTE["missed"], ~mask & truth & fov),
    ]:
        canvas = Image.composite(Image.new("RGB", canvas.size, color), canvas, binary_image(pixels))
    return canvas


def image_png(image: Image.Image) -> bytes:
    out = io.BytesIO()
    image.save(out, format="PNG", compress_level=3)
    return out.getvalue()


def export_bundle(result: dict, *, threshold: float, opacity: float) -> bytes:
    """Return one reproducible, self-explaining native-resolution analysis ZIP."""
    scores = result["scores"]
    original = result["original"]
    fov, truth = result["fov"], result["truth"]
    mask = threshold_scores(scores, threshold, fov)
    metadata = {
        "schema": "retina-workbench/1",
        "source": result["source"],
        "source_kind": result["source_kind"],
        "width_px": original.width,
        "height_px": original.height,
        "threshold": threshold,
        "overlay_opacity": opacity,
        "flip_tta": result["tta"],
        "inference_device": result["device"],
        "inference_seconds": result["seconds"],
        "checkpoint": result["checkpoint"],
        "readout": summarize(scores, threshold, truth, fov),
        "score_encoding": "uint16 PNG; score = encoded value / 65535; uncalibrated model score, not clinical probability; entire image",
        "mask_encoding": "uint8 PNG; 0 background, 255 predicted vessel; clipped to supplied FOV only where available",
        "research_only": True,
        "limitations": "Development cases selected the checkpoint. Test/upload data have no paired annotation here. No clinical validity. No disease diagnosis. Full-image pixel fraction is not vessel density.",
    }
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        archive.writestr("analysis.json", json.dumps(metadata, indent=2, allow_nan=False) + "\n")
        archive.writestr("mask.png", image_png(binary_image(mask)))
        archive.writestr("scores_uint16.png", image_png(score_image(scores)))
        archive.writestr("overlay.png", image_png(overlay_image(original, mask, opacity)))
        if fov is not None:
            archive.writestr("fov.png", image_png(binary_image(fov)))
        if truth is not None:
            archive.writestr("reference_annotation.png", image_png(binary_image(truth)))
            archive.writestr("error_map.png", image_png(error_image(original, mask, truth, fov)))
        archive.writestr(
            "README.txt",
            "RETINA WORKBENCH · research only.\n"
            "Native pixel coordinates; all PNG dimensions agree.\n"
            "mask.png uses threshold and supplied FOV, when available.\n"
            "scores_uint16.png preserves full-frame raw model scores (divide by 65535).\n"
            "Reference/error/FOV files exist only for paired DRIVE development cases.\n"
            "Overlay and error images contain the source image; do not share sensitive images.\n"
            "See analysis.json for model SHA-256, settings, counts and limitations.\n",
        )
    return out.getvalue()
