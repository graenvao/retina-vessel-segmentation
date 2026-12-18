# Validation metrics (FOV-masked, native resolution)

Validation IDs 23, 35, 39, 36 (n=4). These images were used for checkpoint selection, so these are development metrics, not an untouched test estimate. Threshold 0.5 unless noted.

## Per image (no TTA / flip TTA)

| id | Dice | IoU | Sensitivity | Specificity | Precision | ROC-AUC | AP |
|---|---|---|---|---|---|---|---|
| 23 | 0.6612/0.6685 | 0.4938/0.5021 | 0.5245/0.5250 | 0.9935/0.9952 | 0.8940/0.9202 | 0.9456/0.9508 | 0.7925/0.8074 |
| 35 | 0.7328/0.7601 | 0.5782/0.6130 | 0.6820/0.7045 | 0.9742/0.9786 | 0.7918/0.8253 | 0.9487/0.9546 | 0.8180/0.8446 |
| 39 | 0.6411/0.6701 | 0.4718/0.5039 | 0.5264/0.5477 | 0.9835/0.9876 | 0.8199/0.8631 | 0.9400/0.9482 | 0.7687/0.8010 |
| 36 | 0.6995/0.7243 | 0.5379/0.5678 | 0.6097/0.6316 | 0.9750/0.9789 | 0.8203/0.8489 | 0.9332/0.9399 | 0.8056/0.8277 |

## Macro (no TTA / flip TTA)

| metric | macro | pooled |
|---|---|---|
| dice | 0.6836/0.7058 | 0.6880/0.7115 |
| iou | 0.5204/0.5467 | 0.5244/0.5522 |
| sensitivity | 0.5856/0.6022 | 0.5910/0.6088 |
| specificity | 0.9815/0.9851 | 0.9817/0.9852 |
| precision | 0.8315/0.8644 | 0.8231/0.8558 |
| roc_auc | 0.9419/0.9484 | n/a |
| average_precision | 0.7962/0.8202 | n/a |

Flip TTA macro Dice delta at threshold 0.5: +0.0221.
Best validation threshold by macro Dice: 0.25 without TTA (macro Dice 0.7172), 0.3 with flip TTA (macro Dice 0.7284). Threshold selection on these 4 images is development tuning, not test performance.
