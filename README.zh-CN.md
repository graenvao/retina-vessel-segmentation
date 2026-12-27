**🌐 语言：** [English](./README.md) | **中文** | [Bahasa Indonesia](./README.id.md)

# 🩸 基于 U-Net 的视网膜血管分割

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://retina-vessel-segmentation-graenvao.streamlit.app/)
![PyTorch](https://img.shields.io/badge/PyTorch-U--Net-EE4C2C?logo=pytorch&logoColor=white)
![Dataset](https://img.shields.io/badge/Dataset-DRIVE-blue)

基于原始 DRIVE 训练 PyTorch U-Net 的研究和教学用视网膜血管工作台。可选择内置 DRIVE 样本或上传去标识化的研究 TIFF/PNG 图像。不能用于诊断。

## 功能

- 四张带标注和视野（FOV）的开发样本，以及一张不带标注的测试图像。
- 支持单次推理和可选的四方向翻转测试时增强（TTA）。
- 无需重新推理即可调整阈值和叠加不透明度。
- 检查叠加图、原生二值掩码、分数热图、人工标注及配对样本误差图。
- Dice、灵敏度、精确率、IoU、特异度仅用于配对开发样本的真实 FOV；无标注样本不提供准确率。
- 导出 ZIP：原生掩码、16 位 PNG 分数图、叠加图、包含模型 SHA-256 的 JSON 设置与指标，以及可用的标注/FOV/误差图。
- 提供历史开发结果及局限说明。尚未建立独立测试性能。

---

## 📊 结果

| 指标 | 数值 |
| --- | ---: |
| 最佳验证损失（BCE + soft Dice） | **0.65** |
| 最佳检查点 | **Epoch 20 / 20** |

![灰度 DRIVE 测试图像，预测出的视网膜血管以红色叠加显示](assets/vessel_overlay.png)

*在 DRIVE 测试图像 `01_test.tif` 上的预测结果。历史可视化；当前工作台使用可调节的薄荷色叠加。验证损失在检查点选择开发集上测得。*

> ⚠️ **如实说明：** 0.65 是在 4 张留出的 DRIVE 训练图像上的验证*损失*（BCE + soft Dice），这些图像同时用于选择检查点（第 20/20 epoch）。它不是 Dice、准确率或测试性能。在同样的 4 张检查点选择验证图像上，阈值 0.5 时 FOV 掩码、原生分辨率 macro Dice 为 **0.6836**（IoU 0.5204、灵敏度 0.5856、特异度 0.9815、精确率 0.8315、ROC-AUC 0.9419、AP 0.7962）；翻转 TTA 将 macro Dice 提升至 **0.7058**（+0.0221）。最佳验证阈值为无 TTA 时 0.25 / 有 TTA 时 0.30。这些是检查点选择划分上的开发指标，不是未触碰的测试性能；DRIVE 测试性能**尚未**确立。见 `results/validation_metrics.md`。运行 `python -m scripts.evaluate --sweep` 可得到 FOV 掩码、原生分辨率的验证指标；阈值扫描仅用于验证。确切划分 ID 与种子见 `results/split_manifest.json`；检查点来源/校验和见 `results/checkpoint_manifest.json`。这不是临床工具。

---

## 🧠 工作原理

1. **输入**——加载并预处理一张眼底图像（TIFF/PNG）。
2. **编码器**——U-Net 对图像进行下采样，提取越来越抽象的特征。
3. **解码器**——通过上采样恢复到原始分辨率，并利用跳跃连接恢复精细的血管细节。
4. **输出**——逐像素血管分数图，调整为原生分辨率后进行阈值处理并以薄荷色叠加到原图。分数不是经过校准的临床概率。

损失函数 = **BCE + soft Dice**，它在逐像素准确率与重叠质量之间取得平衡——这一点很重要，因为血管只占每张图像的一小部分。

---

## 🚀 本地运行

```bash
git lfs install
git lfs pull
git lfs checkout
pip install -r requirements.txt
streamlit run app.py
```

应用会从 `output/unet_best.pth` 加载训练好的权重。

1. 打开终端中打印的 Streamlit 网址。
2. 选择 DRIVE 样本或上传去标识化的研究图像。
3. 点击 **Run segmentation**。
4. 并排检查结果，调整阈值并查看适当的指标。
5. 准备并下载分析 ZIP。可视化包含原始图像，请勿共享敏感内容。

使用 `python -m scripts.evaluate --sweep` 和 `python -m scripts.evaluate --tta --sweep` 复现开发指标；输出位于 `results/reproduced/`，不会覆盖历史报告。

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
