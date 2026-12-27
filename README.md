**🌐 Language:** **English** | [中文](./README.zh-CN.md) | [Bahasa Indonesia](./README.id.md)

# 🩸 Retinal Vessel Segmentation with U-Net

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://retina-vessel-segmentation-graenvao.streamlit.app/)
![PyTorch](https://img.shields.io/badge/PyTorch-U--Net-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-DRIVE-blue)

A research-only retinal vessel workbench built around the repository's original
DRIVE-trained PyTorch U-Net. Start with a bundled DRIVE sample or a de-identified
TIFF/PNG upload; inspect native-resolution predictions beside the source image.
The app does not diagnose disease.

## Workbench

- Load four annotated **checkpoint-selection development** cases or one unannotated test image.
- Run single-pass inference or optional four-view flip test-time augmentation (TTA).
- Adjust vessel-score threshold and overlay opacity without another forward pass.
- Switch between overlay, native binary mask, score heatmap, supplied annotation, and a color-coded error map.
- Review FOV-masked pixel agreement (Dice, sensitivity, precision, IoU, specificity) **only** for paired development samples.
  Unannotated uploads/test samples report pixel counts, not accuracy.
- Export a ZIP with native-resolution PNG mask, uncalibrated score map encoded as 16-bit PNG, overlay, run JSON including checkpoint SHA-256, and paired annotation/error/FOV maps when available.
- Inspect historical checkpoint-selection evidence and reproduction commands. No unverified test or clinical claims.

---

## 📊 Results

| Metric | Value |
| --- | ---: |
| Best validation loss (BCE + soft Dice) | **0.65** |
| Best checkpoint | **Epoch 20 / 20** |

![Grayscale DRIVE test image with predicted retinal vessels overlaid in red](assets/vessel_overlay.png)

*Prediction on DRIVE test image `01_test.tif`. Historical visualization; the current workbench uses mint overlays and configurable opacity. Validation loss was measured on the checkpoint-selection development split.*

> ⚠️ **Honest note:** 0.65 is a validation *loss* (BCE + soft Dice) on 4 held-out DRIVE training images that were also used to select the checkpoint (epoch 20/20). It is not Dice, accuracy, or test performance. On the same 4 checkpoint-selection validation images, FOV-masked native-resolution macro Dice at threshold 0.5 is **0.6836** (IoU 0.5204, sensitivity 0.5856, specificity 0.9815, precision 0.8315, ROC-AUC 0.9419, AP 0.7962); flip TTA raises macro Dice to **0.7058** (+0.0221). Best validation threshold is 0.25 without TTA / 0.30 with TTA. These are development metrics on the checkpoint-selection split, not untouched test performance; DRIVE test performance has **not** been established (no test annotations in this repo). See `results/validation_metrics.md`. Run `python -m scripts.evaluate --sweep` for FOV-masked, native-resolution validation metrics (Dice/IoU/sensitivity/specificity/precision/AUC/AP, per-image macro + pooled); the threshold sweep is validation-only. Exact split IDs and seed: `results/split_manifest.json`; checkpoint provenance/checksum: `results/checkpoint_manifest.json`. Not a clinical tool.

---

## 🧠 How it works

1. **Input** — a retinal fundus image (TIFF/PNG) is loaded and preprocessed.
2. **Encoder** — the U-Net downsamples the image, extracting increasingly abstract features.
3. **Decoder** — upsamples back to full resolution, using skip connections to recover fine vessel detail.
4. **Output** — a per-pixel vessel score map, resized to native dimensions, thresholded and optionally blended onto the original as a mint overlay. Scores are not calibrated clinical probabilities.

Loss = **BCE + soft Dice**, which balances pixel-wise accuracy with overlap quality — important because vessels cover only a small fraction of each image.

---

## 🚀 Run locally

```bash
git lfs install
git lfs pull
git lfs checkout
pip install -r requirements.txt
streamlit run app.py
```

The app loads trained weights from `output/unet_best.pth`.

1. Open the Streamlit URL printed in your terminal.
2. Choose an annotated DRIVE development sample, the unannotated test image, or upload one de-identified research image.
3. Click **Run segmentation**.
4. Inspect a side-by-side view, adjust threshold, and review appropriate pixel readouts.
5. Prepare and download an analysis ZIP. No original upload filename is included; overlays contain the source image, so do not share sensitive outputs.

The original historical evaluation remains in `results/validation_metrics.json`. Reproduce the two modes without overwriting that record:

`python -m scripts.evaluate --sweep` and `python -m scripts.evaluate --tta --sweep` (output to `results/reproduced/`).

---

## Verification

Run the quick suite with `pip install -r requirements-dev.txt` and `python -m pytest -q`.
With the materialized model weights, exercise the real Streamlit entry point and actual inference via
`RUN_MODEL_INTEGRATION=1 python -m pytest -q tests/test_app_integration.py` (CPU may take several minutes).

## 📁 Project structure

```
.
├── app.py                  # Streamlit app
├── scripts/workbench.py    # Native visualization, metrics and export
├── tests/test_workbench.py # Native-coordinate/annotation/export regression checks
├── requirements.txt
├── output/
│   └── unet_best.pth       # trained weights
├── assets/
│   └── vessel_overlay.png  # example prediction
└── README.md
```

---

## 📌 Notes & limitations

- Trained **only on DRIVE** — performance may drop on other cameras, populations, or lighting conditions.
- Not validated for clinical use. **Do not use for diagnosis.**
- Single-model, single-dataset baseline — great for learning, not for deployment in a hospital.

---

## 🙏 Credits

- Dataset: [DRIVE](https://drive.grand-challenge.org/) (Digital Retinal Images for Vessel Extraction)
- Architecture: [U-Net](https://arxiv.org/abs/1505.04597) — Ronneberger et al., 2015
- Framework: [PyTorch](https://pytorch.org/) + [Streamlit](https://streamlit.io/)
