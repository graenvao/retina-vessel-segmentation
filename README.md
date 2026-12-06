# Retinal Vessel Segmentation (U-Net)

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://retina-vessel-segmentation-graenvao.streamlit.app/)

A PyTorch U-Net trained on the DRIVE dataset segments blood vessels in retinal fundus images. The Streamlit app accepts TIFF and PNG uploads and displays the original image alongside the predicted vessels in red at 50% opacity.

## Results

| Metric | Value |
| --- | ---: |
| Best validation loss (BCE + soft Dice) | **0.65** |
| Best checkpoint | Epoch 20 of 20 |

![Grayscale DRIVE test image with predicted retinal vessels overlaid in red](assets/vessel_overlay.png)

*Example prediction on DRIVE test image `01_test.tif`. The validation loss was measured on the held-out validation split.*

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app loads the trained weights from `output/unet_best.pth`. Upload a retinal image and select **Segment Vessels** to generate the overlay.
