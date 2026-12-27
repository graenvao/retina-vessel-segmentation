"""FOV-masked native-resolution evaluation. Threshold sweep is validation-only."""
import argparse, json
from pathlib import Path
import numpy as np
import torch
from PIL import Image
if __package__:
    from .metrics import aggregate, image_metrics, threshold_sweep
    from .predict import load_model, predict_probability
else:
    from metrics import aggregate, image_metrics, threshold_sweep
    from predict import load_model, predict_probability

ROOT=Path(__file__).resolve().parents[1]

def load_cases(split):
    drive=ROOT/"data"/"DRIVE"
    if split=="validation":
        manifest=json.loads((ROOT/"results"/"split_manifest.json").read_text())
        ids=manifest["validation_ids"]
        paths=[(i,drive/"images"/f"{i}_training.tif",drive/"1st_manual"/f"{i}_manual1.gif",
                drive/"1st_manual"/"mask"/f"{i}_training_mask.gif") for i in ids]
    else:
        raise ValueError("Only validation is supported: DRIVE test annotations are not in this repo, "
                         "and thresholds must never be tuned on test.")
    cases=[]
    for i,img,gt,fov in paths:
        for p in (img,gt,fov):
            if not p.is_file(): raise FileNotFoundError(p)
        cases.append((i,img,gt,fov))
    return cases

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--split",default="validation",choices=["validation"])
    ap.add_argument("--checkpoint",default=str(ROOT/"output"/"unet_best.pth"))
    ap.add_argument("--tta",action="store_true",help="flip test-time augmentation")
    ap.add_argument("--sweep",action="store_true",help="validation-only threshold sweep")
    ap.add_argument("--output-dir", type=Path, default=ROOT/"results"/"reproduced",
                    help="write regenerated metrics here; bundled historical report remains unchanged")
    args=ap.parse_args()
    ckpt=Path(args.checkpoint)
    with ckpt.open("rb") as handle:
        header = handle.read(40)
    if header.startswith(b"version https://git-lfs"):
        raise SystemExit("Checkpoint is a Git LFS pointer, not weights. Run `git lfs pull` first.")
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model=load_model(ckpt,device)
    raw=[]
    for i,img_p,gt_p,fov_p in load_cases(args.split):
        with Image.open(img_p) as s: img=s.convert("L")
        with Image.open(gt_p) as s: gt=(np.asarray(s.convert("L"))>0)
        with Image.open(fov_p) as s: fov=(np.asarray(s.convert("L"))>0)
        prob=predict_probability(img,model,device,tta=args.tta)
        assert prob.shape==gt.shape==fov.shape,(prob.shape,gt.shape,fov.shape)
        raw.append((i,prob,gt,fov))
    per=[{"id":i,**image_metrics(p,g,f,0.5)} for i,p,g,f in raw]
    result={"split":args.split,"n":len(raw),"threshold":0.5,"tta":args.tta,
            "per_image":per,"aggregate":aggregate(per),
            "note":"FOV-masked, native resolution, continuous scores resized bilinearly then thresholded. "
                   "Validation images were used for checkpoint selection; not an untouched test estimate."}
    if args.sweep:
        rows,best=threshold_sweep([(p,g,f) for _,p,g,f in raw],
                                  [round(0.1+0.05*k,2) for k in range(17)])
        result["threshold_sweep_validation_only"]=rows
        result["best_validation_threshold"]=best["threshold"]
    out=args.output_dir; out.mkdir(parents=True, exist_ok=True)
    (out/("validation_metrics_tta.json" if args.tta else "validation_metrics_single.json")).write_text(json.dumps(result,indent=2)+"\n")
    agg=result["aggregate"]
    lines=["# Validation metrics (FOV-masked, native resolution)","",
      f"n={len(raw)} validation images (checkpoint-selection split, not untouched test). Threshold 0.5, TTA={args.tta}.","",
      "| metric | macro | pooled |","|---|---:|---:|"]
    for k in ["dice","iou","sensitivity","specificity","precision"]:
        lines.append(f"| {k} | {agg['macro'][k]:.4f} | {agg['pooled'][k]:.4f} |")
    lines += [f"| roc_auc | {agg['macro']['roc_auc']:.4f} | n/a |",
              f"| average_precision | {agg['macro']['average_precision']:.4f} | n/a |",""]
    if args.sweep: lines.append(f"Best validation threshold by macro Dice: {result['best_validation_threshold']}")
    (out/("validation_metrics_tta.md" if args.tta else "validation_metrics_single.md")).write_text("\n".join(lines)+"\n")
    print(json.dumps(result["aggregate"],indent=2))

if __name__=="__main__": main()
