**🌐 语言：** [English](./README.md) | **中文** | [Bahasa Indonesia](./README.id.md)

# 🩸 基于 U-Net 的视网膜血管分割

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://retina-vessel-segmentation-graenvao.streamlit.app/)
![PyTorch](https://img.shields.io/badge/PyTorch-U--Net-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-DRIVE-blue)

> **神经网络能学会“看见”你眼底的血管吗？**
> 这个可以——而且只需几秒钟。

这是一个基于 PyTorch 的 U-Net 模型，在 **DRIVE** 数据集上训练，用于从眼底图像中分割视网膜血管。上传一张 TIFF 或 PNG 图片，点击 **Segment Vessels**，即可得到原图，预测出的血管以**红色、50% 不透明度**叠加显示。无需配置，无需 GPU，轻松上手。

---

## ✨ 功能

- 🖼️ 支持上传 **TIFF** 和 **PNG** 格式的眼底图像
- 🧠 实时运行训练好的 **U-Net**（PyTorch）
- 🎨 将预测出的血管以**红色、50% 不透明度**叠加在原图上
- ⚡ 通过轻量级 **Streamlit** 应用提供服务

---

## 📊 结果

| 指标 | 数值 |
| --- | ---: |
| 最佳验证损失（BCE + soft Dice） | **0.65** |
| 最佳检查点 | **Epoch 20 / 20** |

![灰度 DRIVE 测试图像，预测出的视网膜血管以红色叠加显示](assets/vessel_overlay.png)

*在 DRIVE 测试图像 `01_test.tif` 上的预测结果。验证损失在留出的验证集上测得。*

> ⚠️ **如实说明：** 0.65 是在 4 张留出的 DRIVE 训练图像上的验证*损失*（BCE + soft Dice），这些图像同时用于选择检查点（第 20/20 epoch）。它不是 Dice、准确率或测试性能。在同样的 4 张检查点选择验证图像上，阈值 0.5 时 FOV 掩码、原生分辨率 macro Dice 为 **0.6836**（IoU 0.5204、灵敏度 0.5856、特异度 0.9815、精确率 0.8315、ROC-AUC 0.9419、AP 0.7962）；翻转 TTA 将 macro Dice 提升至 **0.7058**（+0.0221）。最佳验证阈值为无 TTA 时 0.25 / 有 TTA 时 0.30。这些是检查点选择划分上的开发指标，不是未触碰的测试性能；DRIVE 测试性能**尚未**确立。见 `results/validation_metrics.md`。运行 `python -m scripts.evaluate --sweep` 可得到 FOV 掩码、原生分辨率的验证指标；阈值扫描仅用于验证。确切划分 ID 与种子见 `results/split_manifest.json`；检查点来源/校验和见 `results/checkpoint_manifest.json`。这不是临床工具。

---

## 🧠 工作原理

1. **输入**——加载并预处理一张眼底图像（TIFF/PNG）。
2. **编码器**——U-Net 对图像进行下采样，提取越来越抽象的特征。
3. **解码器**——通过上采样恢复到原始分辨率，并利用跳跃连接恢复精细的血管细节。
4. **输出**——逐像素的血管概率图，经过阈值处理后以红色叠加的形式融合到原图上。

损失函数 = **BCE + soft Dice**，它在逐像素准确率与重叠质量之间取得平衡——这一点很重要，因为血管只占每张图像的一小部分。

---

## 🚀 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

应用会从 `output/unet_best.pth` 加载训练好的权重。

1. 打开终端中打印的 Streamlit 网址。
2. 上传一张眼底图像。
3. 点击 **Segment Vessels**。
4. 并排比较原图和红色叠加图。

---

## 📁 项目结构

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

## 📌 注意事项与局限性

- 仅在 **DRIVE** 上训练——在其他相机、人群或光照条件下，性能可能会下降。
- 未经过临床使用验证。**请勿用于诊断。**
- 单模型、单数据集基线——适合学习，不适合部署在医院中使用。

---

## 🙏 致谢

- 数据集：[DRIVE](https://drive.grand-challenge.org/)（Digital Retinal Images for Vessel Extraction）
- 架构：[U-Net](https://arxiv.org/abs/1505.04597)——Ronneberger 等，2015 年
- 框架：[PyTorch](https://pytorch.org/) + [Streamlit](https://streamlit.io/)
