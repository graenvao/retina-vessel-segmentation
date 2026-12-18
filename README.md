**🌐 Language:** **English** | [中文](./README.zh-CN.md) | [Bahasa Indonesia](./README.id.md)

# 🩸 Retinal Vessel Segmentation with U-Net

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://retina-vessel-segmentation-graenvao.streamlit.app/)
![PyTorch](https://img.shields.io/badge/PyTorch-U--Net-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-DRIVE-blue)

> **Can a neural network learn to see the blood vessels in your eye?**
> This one can — and it does it in a few seconds.

A PyTorch U-Net trained on the **DRIVE** dataset to segment retinal blood vessels from fundus images. Upload a TIFF or PNG, hit **Segment Vessels**, and get the original image back with the predicted vessels painted in **red at 50% opacity**. No setup, no GPU, no drama.

---

## ✨ What it does

- 🖼️ Accepts **TIFF** and **PNG** retinal fundus uploads
- 🧠 Runs a trained **U-Net** (PyTorch) on the fly
- 🎨 Overlays predicted vessels in **red @ 50% opacity** on the original
- ⚡ Served through a lightweight **Streamlit** app

---

## 📊 Results

| Metric | Value |
| --- | ---: |
| Best validation loss (BCE + soft Dice) | **0.65** |
| Best checkpoint | **Epoch 20 / 20** |

![Grayscale DRIVE test image with predicted retinal vessels overlaid in red](assets/vessel_overlay.png)

*Prediction on DRIVE test image `01_test.tif`. Validation loss was measured on the held-out validation split.*

> ⚠️ **Honest note:** 0.65 is a validation *loss* (BCE + soft Dice) on 4 held-out DRIVE training images that were also used to select the checkpoint (epoch 20/20). It is not Dice, accuracy, or test performance. On the same 4 checkpoint-selection validation images, FOV-masked native-resolution macro Dice at threshold 0.5 is **0.6836** (IoU 0.5204, sensitivity 0.5856, specificity 0.9815, precision 0.8315, ROC-AUC 0.9419, AP 0.7962); flip TTA raises macro Dice to **0.7058** (+0.0221). Best validation threshold is 0.25 without TTA / 0.30 with TTA. These are development metrics on the checkpoint-selection split, not untouched test performance; DRIVE test performance has **not** been established (no test annotations in this repo). See `results/validation_metrics.md`. Run `python -m scripts.evaluate --sweep` for FOV-masked, native-resolution validation metrics (Dice/IoU/sensitivity/specificity/precision/AUC/AP, per-image macro + pooled); the threshold sweep is validation-only. Exact split IDs and seed: `results/split_manifest.json`; checkpoint provenance/checksum: `results/checkpoint_manifest.json`. Not a clinical tool.

---

## 🧠 How it works

1. **Input** — a retinal fundus image (TIFF/PNG) is loaded and preprocessed.
2. **Encoder** — the U-Net downsamples the image, extracting increasingly abstract features.
3. **Decoder** — upsamples back to full resolution, using skip connections to recover fine vessel detail.
4. **Output** — a per-pixel vessel probability map, thresholded and blended onto the original as a red overlay.

Loss = **BCE + soft Dice**, which balances pixel-wise accuracy with overlap quality — important because vessels cover only a small fraction of each image.

---

## 🚀 Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app loads trained weights from `output/unet_best.pth`.

1. Open the Streamlit URL printed in your terminal.
2. Upload a retinal image.
3. Click **Segment Vessels**.
4. Compare the original and the red overlay side by side.

---

## 📁 Project structure

```
.
├── app.py                  # Streamlit app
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
