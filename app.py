"""Interactive, research-only retinal vessel segmentation workbench."""

from __future__ import annotations

import json
import logging
import time

import numpy as np
import streamlit as st
import torch
from PIL import Image

from scripts.predict import load_model, predict_probability
from scripts.upload import validate_upload
from scripts.workbench import (
    CHECKPOINT, ROOT, SAMPLE_LABELS, PALETTE,
    binary_image, checkpoint_info, error_image, export_bundle,
    heatmap_image, load_sample, overlay_image, summarize,
    threshold_scores, validate_scores,
)


TITLE = "RETINA / Vessel Workbench"
LOGGER = logging.getLogger(__name__)

STYLE = """
<style>
    .stMainBlockContainer {max-width: 86rem; padding: 2.8rem clamp(1rem,3vw,2.5rem) 3rem;}
    .retina-kicker {font: 650 .75rem ui-monospace,SFMono-Regular,monospace; letter-spacing:.15em; color:#83d9c6; margin:0 0 .8rem}
    .retina-hero {border-top:1px solid #3c545b; border-bottom:1px solid #3c545b; padding:1.4rem 0 1.65rem; margin-bottom:1rem}
    .retina-hero h1 {font-size:clamp(2.1rem,5vw,3.7rem); letter-spacing:-.055em; line-height:1; margin:0 0 .8rem;padding:0;color:#e8efe9;}
    .retina-hero p {max-width:55rem; font-size:1rem; line-height:1.55; color:#afbec0; margin:0;}
    .st-key-workspace button[kind=primary], .st-key-workspace [data-testid=stBaseButton-primary], .st-key-workspace [data-testid=stBaseButton-downloadPrimary] {color:#102a25!important;font-weight:660!important}
    .st-key-workspace button[kind=primary] p, .st-key-workspace [data-testid=stBaseButton-primary] p, .st-key-workspace [data-testid=stBaseButton-downloadPrimary] p {color:inherit!important}
    .st-key-workspace [data-testid=stImage] img {border:1px solid #3a5156; border-radius:.4rem}
    .st-key-workspace [data-testid=stMetric] {padding:.65rem 1rem;border-left:2px solid #76dac1;background:rgba(118,218,193,.045)}
    .st-key-workspace [data-testid=stMetricValue] {font-variant-numeric:tabular-nums;letter-spacing:-.035em}
    .st-key-workspace [data-testid=stMetricLabel] {font-size:.82rem}
    .st-key-workspace h3, .st-key-evidence h3 {letter-spacing:-.035em;}
    .retina-legend {display:flex; flex-wrap:wrap;gap:.45rem 1.2rem; margin:.55rem 0;font-size:.83rem;color:#bac9c9}
    .retina-legend b {display:inline-block;width:.65rem;height:.65rem;margin-right:.35rem;border:1px solid #c0d0cd}
    .retina-step {font:650 .7rem ui-monospace,SFMono-Regular,monospace;letter-spacing:.1em;color:#83d9c6; margin-top:.2rem}
    @media(max-width: 640px) {.stMainBlockContainer {padding-top:2.5rem}.retina-hero h1 {font-size:2.45rem}}
</style>
"""


@st.cache_resource(show_spinner=False)
def cached_model(checkpoint, modified_ns: int, device: str):
    # Keep CPU worker overhead bounded on shared demo hardware.
    if device == "cpu":
        torch.set_num_threads(2)
    return load_model(checkpoint, torch.device(device))


@st.cache_data(show_spinner=False)
def cached_checkpoint(checkpoint, modified_ns: int):
    return checkpoint_info(checkpoint)


def clear_result() -> None:
    st.session_state.pop("segmentation", None)
    st.session_state.pop("prepared_export", None)


def clear_export() -> None:
    st.session_state.pop("prepared_export", None)


def fmt(value, precision=3) -> str:
    return "—" if value is None else f"{value:.{precision}f}"


def step(text: str) -> None:
    st.markdown(f'<div class="retina-step">{text}</div>', unsafe_allow_html=True)


def legend() -> None:
    st.markdown(
        '<div class="retina-legend">'
        f'<span><b style="background:{PALETTE["agreement"]}"></b>Agreement (TP)</span>'
        f'<span><b style="background:{PALETTE["extra"]}"></b>Extra prediction (FP)</span>'
        f'<span><b style="background:{PALETTE["missed"]}"></b>Missed annotation (FN)</span>'
        '</div>', unsafe_allow_html=True,
    )


def render_results(result: dict, desired_tta: bool) -> None:
    if desired_tta != result["tta"]:
        st.info("The displayed run uses the previous TTA setting. Run segmentation again to apply the new inference setting.")
    st.caption(
        f'{result["source"]} • {result["original"].width} × {result["original"].height} px native output • '
        f'{result["device"].upper()} • {result["seconds"]:.2f} s inference • '
        f'{"4-view flip TTA" if result["tta"] else "single pass"}'
    )
    with st.container(border=True):
        step("02 / INSPECT")
        st.subheader("Vessel inspector")
        a, b = st.columns(2)
        threshold = a.slider("Vessel score threshold", 0.05, 0.95, 0.50, 0.05,
                             key="threshold", on_change=clear_export,
                             help="Adjust the binary mask without running the model again.")
        opacity = b.slider("Overlay opacity", 0.10, 1.0, .65, .05,
                           key="opacity", on_change=clear_export,
                           help="Visual only; does not alter the mask or metrics.")
        available = ["Overlay", "Binary mask", "Score heatmap"]
        if result["truth"] is not None:
            available += ["Reference annotation", "Error map"]
        view = st.radio("Right panel display", available, horizontal=True, key="display_mode")
        if view not in available:
            view = "Overlay"

        scores, fov, truth, original = (result[k] for k in ("scores", "fov", "truth", "original"))
        mask = threshold_scores(scores, threshold, fov)
        readout = summarize(scores, threshold, truth, fov)
        # All views preserve pixel alignment and original aspect ratio.
        if view == "Overlay":
            panel = overlay_image(original, mask, opacity)
            note = "Mint marks predicted vessel pixels after thresholding."
        elif view == "Binary mask":
            panel = binary_image(mask)
            note = "White = predicted; black = background."
        elif view == "Score heatmap":
            panel = heatmap_image(scores)
            note = "Dark = 0; pale yellow = 1. Uncalibrated continuous model score, full image before FOV clipping."
        elif view == "Reference annotation":
            panel = binary_image(truth)
            note = "Supplied DRIVE first manual annotation, not a model result."
        else:
            panel = error_image(original, mask, truth, fov)
            note = "Prediction compared with the supplied first manual annotation inside the true DRIVE FOV."
        left, right = st.columns(2, gap="medium")
        with left:
            st.markdown("**01 — Original fundus**")
            st.image(original, width="stretch")
        with right:
            st.markdown(f"**02 — {view}**")
            st.image(panel, width="stretch")
        st.caption(note)
        if view == "Error map":
            legend()
        st.caption(
            "Field of view: supplied DRIVE region. Binary masks and comparisons exclude outside-FOV pixels."
            if fov is not None else
            "No supplied field-of-view annotation. Mask and pixel readout cover the entire image, including background."
        )

    with st.container(border=True):
        step("03 / QUANTIFY")
        st.subheader("Pixel-level readout")
        comparison = readout["comparison"]
        if comparison is not None:
            st.caption("Single checkpoint-selection development image. This is not an untouched test result.")
            x, y, z = st.columns(3)
            x.metric("Dice overlap", fmt(comparison["dice"]))
            y.metric("Sensitivity (recall)", fmt(comparison["sensitivity"]))
            z.metric("Precision", fmt(comparison["precision"]))
            st.write(
                f'Agreement {comparison["tp"]:,} px · Extra {comparison["fp"]:,} px · '
                f'Missed {comparison["fn"]:,} px · True background {comparison["tn"]:,} px'
            )
            with st.expander("Additional overlap metrics"):
                st.write(f'IoU: {fmt(comparison["iou"])} · Specificity: {fmt(comparison["specificity"])}')
        x, y, z = st.columns(3)
        x.metric("Predicted pixels", f'{readout["predicted_pixels"]:,}')
        y.metric("Region pixels", f'{readout["region_pixels"]:,}')
        z.metric("Predicted fraction", f'{readout["predicted_fraction"]:.2%}')
        st.caption("Fraction of thresholded pixels in the specified region; not anatomical vessel density, calibration, or diagnosis.")
        if comparison is None:
            st.info("No aligned annotation exists for this input. Accuracy, Dice, sensitivity and precision cannot be calculated.")
        st.markdown("**Export a reproducible run**")
        st.caption("ZIP contains native binary mask, 16-bit score map, overlay image and JSON settings/metrics. Paired development cases also include FOV, reference and error map. Overlays contain the source image.")
        export_key = (threshold, opacity)
        if st.button("Prepare analysis ZIP", key="prepare_export"):
            try:
                with st.spinner("Encoding native-resolution files…"):
                    st.session_state.prepared_export = (export_key, export_bundle(result, threshold=threshold, opacity=opacity))
            except Exception:
                LOGGER.exception("Retina workbench export failed")
                st.error("Could not prepare this export. Try using a smaller image.")
        prepared = st.session_state.get("prepared_export")
        if prepared is not None and prepared[0] == export_key:
            st.download_button("Download analysis ZIP", prepared[1], file_name="retina-workbench-run.zip",
                               mime="application/zip", type="primary", on_click="ignore")


def render_evidence(checkpoint: dict | None) -> None:
    with st.container(key="evidence"):
        step("04 / EVIDENCE")
        st.subheader("Model evidence & boundaries")
        st.write("A grayscale U-Net trained on DRIVE, with BCE + soft Dice loss. The original run selected epoch 20/20 by development validation loss (0.65, a loss — not accuracy or Dice).")
        report = json.loads((ROOT / "results" / "validation_metrics.json").read_text(encoding="utf-8"))
        st.warning("Only four DRIVE development images were used for checkpoint selection. The figures below are published development evidence from this repository, not an independent test benchmark. Test annotations and cross-camera validation are unavailable.")
        if checkpoint is not None and checkpoint["sha256"] != report["checkpoint_sha256"]:
            st.warning("Loaded checkpoint differs from the historical evaluation checkpoint. These historical numbers do not describe the loaded model.")
        modes = report.get("threshold_0_5", {})
        if modes:
            cols = st.columns(3)
            plain = modes["without_tta"]["aggregate"]["macro"]
            flipped = modes["with_flip_tta"]["aggregate"]["macro"]
            cols[0].metric("Macro Dice · single", fmt(plain["dice"], 4))
            cols[1].metric("Macro Dice · TTA", fmt(flipped["dice"], 4))
            cols[2].metric("Development Dice delta", f'{flipped["dice"]-plain["dice"]:+.4f}')
            st.caption("All three readouts: development split (n=4), supplied FOV, native resolution, threshold 0.50.")
            rows = []
            for label, run in [("Single pass", modes["without_tta"]), ("Flip TTA", modes["with_flip_tta"])]:
                for case in run["per_image"]:
                    rows.append({"Mode": label, "DRIVE ID": case["id"], "Dice": round(case["dice"],4), "IoU": round(case["iou"],4), "Sensitivity": round(case["sensitivity"],4), "Precision": round(case["precision"],4)})
            st.dataframe(rows, width="stretch", hide_index=True)
            st.caption("Per-image macro metrics are not pooled over pixels; each case has equal weight in macro averages.")
        st.markdown("**Reproducibility**")
        st.code("python -m scripts.evaluate --sweep\npython -m scripts.evaluate --tta --sweep", language="bash")
        st.caption("Threshold sweeps use the same development split. They are not test estimates.")
        st.write("Validation IDs: 23, 35, 39, 36 • split seed 42")
        expected = json.loads((ROOT / "results" / "checkpoint_manifest.json").read_text(encoding="utf-8"))
        st.code(checkpoint["sha256"] if checkpoint else expected["sha256"], language=None)
        st.caption("SHA-256 of loaded checkpoint" if checkpoint else "SHA-256 recorded in repository; weights unavailable in this session")
        if checkpoint is not None:
            st.caption("Matches repository manifest." if checkpoint["matches_manifest"] else "Does not match repository manifest; historical evidence may not apply.")
        st.markdown("**Research boundaries**")
        st.markdown("- DRIVE only: domain shift, lighting, camera and population differences are untested.\n"
                    "- Pixel scores are not calibrated probabilities and do not identify disease.\n"
                    "- TTA averages flipped views; it is not uncertainty estimation.\n"
                    "- Use the supplied DRIVE samples or de-identified research images only.\n"
                    "- [DRIVE dataset](https://drive.grand-challenge.org/) · [U-Net paper](https://arxiv.org/abs/1505.04597) · "
                    "[source and evaluation files](https://github.com/graenvao/retina-vessel-segmentation/tree/main/results)")


def main() -> None:
    st.set_page_config(page_title=TITLE, layout="wide", page_icon="🔬", initial_sidebar_state="collapsed")
    st.markdown(STYLE, unsafe_allow_html=True)
    st.markdown(
        '<div class="retina-hero"><div class="retina-kicker">BIOIMAGING / RESEARCH TOOL 01</div>'
        '<h1>Retinal vessel workbench</h1>'
        '<p>Map candidate retinal vessels with a trained U-Net. Inspect native-resolution predictions, '
        'adjust the threshold without re-inference, and audit annotation agreement on paired DRIVE development cases.</p></div>',
        unsafe_allow_html=True,
    )
    st.warning("Research and education only. Not for diagnosis or patient care. Do not upload identifiable medical images: uploads leave your device.")
    ckpt = None
    try:
        ckpt = cached_checkpoint(CHECKPOINT, CHECKPOINT.stat().st_mtime_ns)
    except (OSError, ValueError) as exc:
        st.error(f"Model unavailable: {exc}")
    if ckpt is not None and not ckpt["matches_manifest"]:
        st.warning("Checkpoint checksum differs from the repository manifest; run outputs will carry the actual checksum.")
    with st.container(key="workspace"):
        with st.container(border=True):
            step("01 / INPUT")
            st.subheader("Choose a fundus image")
            selection, controls = st.columns([1.25, 1], gap="large")
            with selection:
                source = st.radio("Image source", ["Built-in DRIVE case", "Upload de-identified image"],
                                  horizontal=True, on_change=clear_result, key="source")
                case = None
                if source == "Built-in DRIVE case":
                    sample = st.selectbox("Research sample", list(SAMPLE_LABELS), format_func=SAMPLE_LABELS.__getitem__,
                                          key="sample_id", on_change=clear_result)
                    try:
                        case = load_sample(sample)
                        st.caption("Paired samples belong to the checkpoint-selection development split; case 01 is unannotated here.")
                    except (OSError, ValueError):
                        LOGGER.exception("Could not load DRIVE sample")
                        st.error("Built-in case files are missing or invalid. Try another sample or upload.")
                else:
                    upload = st.file_uploader("Retinal image (TIFF or PNG, max 15 MB)",
                                              type=["tif", "tiff", "png"], on_change=clear_result)
                    if upload is not None:
                        try:
                            with Image.open(upload) as incoming:
                                validate_upload(upload.size, incoming)
                                if getattr(incoming, "n_frames", 1) != 1:
                                    raise ValueError("Choose a single-page image; multiple frames are not supported.")
                                original = incoming.convert("RGB")
                            case = {"original":original, "truth":None, "fov":None, "sample_id":None,
                                    "source":"User-uploaded image", "source_kind":"Unannotated user upload"}
                            st.caption("Filename and original uploaded file are not included in exports, but visualizations contain the source image.")
                        except ValueError as exc:
                            st.error(str(exc))
                        except (OSError, Image.DecompressionBombError):
                            st.error("This image could not be decoded. Choose a valid TIFF or PNG.")
            with controls:
                st.markdown("**Inference mode**")
                tta = st.toggle("Four-view flip TTA", value=False,
                                help="Four forward passes, inverse flipped and averaged. More computation; not uncertainty estimation.")
                st.caption("Default: single pass. Native score map is resized before thresholding.")
                run = st.button("Run segmentation", type="primary", disabled=case is None or ckpt is None)
                if case is not None and "segmentation" not in st.session_state:
                    st.image(case["original"], width=190, caption=f'{case["original"].width} × {case["original"].height} px')
            if run and case is not None and ckpt is not None:
                clear_result()
                try:
                    with st.spinner("Running U-Net…"):
                        device = "cuda" if torch.cuda.is_available() else "cpu"
                        model = cached_model(CHECKPOINT, CHECKPOINT.stat().st_mtime_ns, device)
                        start = time.perf_counter()
                        scores = predict_probability(case["original"], model, torch.device(device), tta=tta)
                        seconds = time.perf_counter() - start
                        st.session_state.segmentation = {
                            **case, "scores":validate_scores(scores,case["original"].size),
                            "tta":tta, "seconds":seconds, "device":device, "checkpoint":ckpt,
                        }
                        st.session_state.pop("display_mode", None)
                    st.rerun()
                except Exception:
                    LOGGER.exception("Retinal vessel inference failed")
                    st.error("Segmentation failed. Check the model weights and image, or retry in single-pass mode.")
        if "segmentation" in st.session_state:
            render_results(st.session_state.segmentation, tta)
        else:
            st.info("Run a built-in case to open the comparison and export workspace.")
    with st.expander("Model evidence, reproducibility & limitations", expanded=False):
        render_evidence(ckpt)


if __name__ == "__main__":
    main()
