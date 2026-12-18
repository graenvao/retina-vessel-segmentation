**🌐 Bahasa:** [English](./README.md) | [中文](./README.zh-CN.md) | **Bahasa Indonesia**

# 🩸 Segmentasi Pembuluh Darah Retina dengan U-Net

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://retina-vessel-segmentation-graenvao.streamlit.app/)
![PyTorch](https://img.shields.io/badge/PyTorch-U--Net-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-DRIVE-blue)

> **Bisakah jaringan saraf belajar melihat pembuluh darah di matamu?**
> Yang ini bisa — dan hanya butuh beberapa detik.

Sebuah U-Net berbasis PyTorch yang dilatih pada dataset **DRIVE** untuk mensegmentasi pembuluh darah retina dari citra fundus. Unggah file TIFF atau PNG, klik **Segment Vessels**, dan kamu akan mendapatkan kembali citra aslinya dengan pembuluh darah hasil prediksi yang ditampilkan dalam **warna merah dengan opasitas 50%**. Tanpa setup, tanpa GPU, tanpa ribet.

---

## ✨ Fitur

- 🖼️ Menerima unggahan fundus retina berformat **TIFF** dan **PNG**
- 🧠 Menjalankan **U-Net** (PyTorch) yang sudah dilatih secara langsung
- 🎨 Menampilkan pembuluh darah hasil prediksi dalam **warna merah dengan opasitas 50%** di atas citra asli
- ⚡ Disajikan melalui aplikasi **Streamlit** yang ringan

---

## 📊 Hasil

| Metrik | Nilai |
| --- | ---: |
| Loss validasi terbaik (BCE + soft Dice) | **0.65** |
| Checkpoint terbaik | **Epoch 20 / 20** |

![Citra uji DRIVE grayscale dengan pembuluh darah retina hasil prediksi yang ditampilkan dalam warna merah](assets/vessel_overlay.png)

*Prediksi pada citra uji DRIVE `01_test.tif`. Loss validasi diukur pada split validasi yang disisihkan.*

> ⚠️ **Catatan jujur:** 0.65 adalah *loss* validasi (BCE + soft Dice) pada 4 citra training DRIVE yang disisihkan dan juga dipakai memilih checkpoint (epoch 20/20). Ini bukan Dice, akurasi, atau performa test. Pada 4 citra validasi yang sama (dipakai memilih checkpoint), macro Dice FOV-masked resolusi asli pada threshold 0,5 adalah **0,6836** (IoU 0,5204, sensitivitas 0,5856, spesifisitas 0,9815, presisi 0,8315, ROC-AUC 0,9419, AP 0,7962); flip TTA menaikkannya ke **0,7058** (+0,0221). Threshold validasi terbaik 0,25 tanpa TTA / 0,30 dengan TTA. Ini metrik development pada split pemilihan checkpoint, bukan performa test yang belum tersentuh; performa test DRIVE **belum** terbukti. Lihat `results/validation_metrics.md`. Jalankan `python -m scripts.evaluate --sweep` untuk metrik validasi FOV-masked resolusi asli; sweep threshold hanya untuk validasi. ID split dan seed: `results/split_manifest.json`; provenance/checksum checkpoint: `results/checkpoint_manifest.json`. Bukan alat klinis.

---

## 🧠 Cara kerja

1. **Input** — citra fundus retina (TIFF/PNG) dimuat dan dipraproses.
2. **Encoder** — U-Net melakukan downsampling pada citra, mengekstrak fitur yang semakin abstrak.
3. **Decoder** — melakukan upsampling kembali ke resolusi penuh, menggunakan skip connection untuk memulihkan detail pembuluh darah yang halus.
4. **Output** — peta probabilitas pembuluh darah per piksel, yang kemudian di-threshold dan digabungkan ke citra asli sebagai overlay merah.

Loss = **BCE + soft Dice**, yang menyeimbangkan akurasi per piksel dengan kualitas overlap — hal ini penting karena pembuluh darah hanya menutupi sebagian kecil dari setiap citra.

---

## 🚀 Menjalankan secara lokal

```bash
pip install -r requirements.txt
streamlit run app.py
```

Aplikasi memuat bobot terlatih dari `output/unet_best.pth`.

1. Buka URL Streamlit yang tercetak di terminal.
2. Unggah citra retina.
3. Klik **Segment Vessels**.
4. Bandingkan citra asli dan overlay merah secara berdampingan.

---

## 📁 Struktur proyek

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

## 📌 Catatan & keterbatasan

- Hanya dilatih pada **DRIVE** — performa dapat menurun pada kamera, populasi, atau kondisi pencahayaan lain.
- Belum divalidasi untuk penggunaan klinis. **Jangan gunakan untuk diagnosis.**
- Baseline satu model dan satu dataset — bagus untuk belajar, bukan untuk diterapkan di rumah sakit.

---

## 🙏 Kredit

- Dataset: [DRIVE](https://drive.grand-challenge.org/) (Digital Retinal Images for Vessel Extraction)
- Arsitektur: [U-Net](https://arxiv.org/abs/1505.04597) — Ronneberger et al., 2015
- Framework: [PyTorch](https://pytorch.org/) + [Streamlit](https://streamlit.io/)
