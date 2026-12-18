# Astra review summary — 2026-12-19

Conversation: https://chatgpt.com/c/6b259ccd-2030-83e8-91d6-243630a1e8bf
(The conversation text could not be fetched from this environment; this summary records the P0 actions handed over for implementation, not a verbatim transcript.)

## Findings addressed
- No segmentation metrics existed: only validation loss 0.65, on 4 images also used for checkpoint selection. Test performance was not established and must not be implied.
- Evaluation must be FOV-masked at native resolution: Dice/IoU/sensitivity/specificity/precision/ROC-AUC/average-precision, per-image macro and pooled.
- Continuous scores must be resized bilinearly to native size before thresholding (previously thresholded at 512x512, then nearest-neighbour resized).
- Threshold selection is validation-only; never tune on test. Flip TTA available as an option.
- Dataset must load FOV masks; training loss must ignore outside-FOV pixels.
- Split must be reproducible: exact IDs + seed in `results/split_manifest.json` (validation 23, 35, 39, 36).
- Checkpoint provenance/checksum in `results/checkpoint_manifest.json`.
- App needs upload size/dimension/aspect checks and a medical-privacy notice.
- README wording in EN/ID/ZH must state val loss 0.65, checkpoint-selection reuse, and unestablished test performance.
- Synthetic tests for metrics/FOV/threshold/upload.

## Remaining
- Validation metrics from the existing checkpoint still need a run with the real weights (see validation_metrics files once generated); they remain checkpoint-selection-split estimates, not untouched test results.
- DRIVE data is tracked in the repo; redistribution terms should be rechecked before any wider release.
