"""Streamlit interface for the trained DRIVE U-Net."""

import logging
from pathlib import Path

import streamlit as st
import torch
from PIL import Image

from scripts.predict import load_model, make_overlay, predict_mask
from scripts.upload import validate_upload


TITLE = "Retinal Vessel Segmentation (U-Net)"
CHECKPOINT = Path(__file__).resolve().parent / "output" / "unet_best.pth"
LOGGER = logging.getLogger(__name__)


@st.cache_resource(show_spinner=False)
def cached_model(checkpoint: Path, modified_ns: int, device: torch.device):
    # The checkpoint timestamp refreshes the cache when training replaces the file.
    return load_model(checkpoint, device)


def clear_result() -> None:
    st.session_state.pop("segmentation", None)


def main() -> None:
    st.set_page_config(page_title=TITLE, layout="wide")
    st.markdown(
        """
        <style>
        .stMainBlockContainer { max-width: 70rem; padding-top: 3rem; }
        .st-key-intro {
            padding: 1.4rem clamp(1rem, 4vw, 2.4rem);
            border-radius: 1.1rem;
            background: linear-gradient(115deg, #122436, #174a51);
            border: 1px solid #31656c;
            margin-bottom: 1rem;
        }
        .st-key-intro h1 { color: #f3f9fc; line-height: 1.15; }
        .st-key-intro p { color: #d0e6eb; }
        .st-key-results [data-testid="stImage"] img { border-radius: 0.6rem; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    with st.container(key="intro"):
        st.title(TITLE)
        st.write("Upload a retinal fundus image to see the vessels predicted by the trained U-Net.")
        st.warning("Educational demo only, not for diagnosis. Do not upload identifiable medical images: "
                   "files are processed in this session, but you should treat any upload as leaving your device.")

    if not CHECKPOINT.is_file():
        st.error("Model weights are missing. Add `output/unet_best.pth` to the project to enable segmentation.")
        return

    with st.container(border=True):
        upload = st.file_uploader(
            "Retinal image (TIFF/PNG, max 15 MB)", type=["tif", "tiff", "png"], on_change=clear_result
        )
        segment = st.button("Segment Vessels", type="primary", disabled=upload is None)

    if segment and upload is not None:
        clear_result()
        try:
            with Image.open(upload) as source:
                validate_upload(upload.size, source)
                original = source.convert("RGB")
        except ValueError as exc:
            st.error(str(exc)); return
        except (OSError, Image.DecompressionBombError):
            st.error("This image could not be opened. Try another TIFF (.tif) or PNG file.")
            return

        try:
            with st.spinner("Segmenting vessels…"):
                device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
                model = cached_model(CHECKPOINT, CHECKPOINT.stat().st_mtime_ns, device)
                mask = predict_mask(original, model, device)
                st.session_state.segmentation = (original, make_overlay(original, mask))
        except FileNotFoundError:
            st.error("Model weights are missing. Add `output/unet_best.pth` and try again.")
            return
        except Exception:
            LOGGER.exception("Retinal vessel segmentation failed")
            st.error("Segmentation failed. Check the model checkpoint and try again.")
            return

    if "segmentation" in st.session_state:
        with st.container(key="results"):
            left, right = st.columns(2)
            original, overlay = st.session_state.segmentation
            with left.container(border=True):
                st.subheader("Original image")
                st.image(original, width="stretch")
            with right.container(border=True):
                st.subheader("Predicted vessels")
                st.image(overlay, width="stretch")
                st.caption("Red marks predicted vessels at 50% opacity.")


if __name__ == "__main__":
    main()
