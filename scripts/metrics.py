"""FOV-masked binary segmentation metrics (pure Python, tie-aware)."""
from __future__ import annotations
import math
from collections.abc import Sequence

def _flat(x):
    if hasattr(x, "ravel"): return x.ravel().tolist()
    return [v for row in x for v in row] if x and isinstance(x[0], (list, tuple)) else list(x)

def confusion(scores, truth, fov, threshold=0.5):
    if not 0.0 <= threshold <= 1.0: raise ValueError("threshold must be in [0, 1]")
    s,t,f=_flat(scores),_flat(truth),_flat(fov)
    if not (len(s)==len(t)==len(f)): raise ValueError("shape mismatch")
    tp=fp=fn=tn=0
    for a,b,c in zip(s,t,f):
        if not c: continue
        if not math.isfinite(float(a)): raise ValueError("non-finite score")
        p=float(a)>=threshold; y=bool(b)
        tp+=p and y; fp+=p and not y; fn+=(not p) and y; tn+=(not p) and not y
    return tp,fp,fn,tn

def _div(a,b): return a/b if b else None

def metrics_from_counts(tp,fp,fn,tn):
    return {"tp":tp,"fp":fp,"fn":fn,"tn":tn,
      "dice":_div(2*tp,2*tp+fp+fn),"iou":_div(tp,tp+fp+fn),
      "sensitivity":_div(tp,tp+fn),"specificity":_div(tn,tn+fp),
      "precision":_div(tp,tp+fp)}

def roc_auc(scores, truth, fov):
    pairs=sorted((float(s),bool(t)) for s,t,f in zip(_flat(scores),_flat(truth),_flat(fov)) if f)
    pos=sum(t for _,t in pairs); neg=len(pairs)-pos
    if not pos or not neg: return None
    rank_sum=0.0; i=0
    while i<len(pairs):
        j=i
        while j<len(pairs) and pairs[j][0]==pairs[i][0]: j+=1
        avg_rank=(i+1+j)/2  # ranks i+1..j
        rank_sum+=avg_rank*sum(t for _,t in pairs[i:j]); i=j
    return (rank_sum-pos*(pos+1)/2)/(pos*neg)

def average_precision(scores, truth, fov):
    pairs=sorted(((float(s),bool(t)) for s,t,f in zip(_flat(scores),_flat(truth),_flat(fov)) if f), reverse=True)
    pos=sum(t for _,t in pairs)
    if not pos: return None
    tp=fp=0; prev_recall=0.0; ap=0.0; i=0
    while i<len(pairs):
        j=i
        while j<len(pairs) and pairs[j][0]==pairs[i][0]: j+=1
        tp+=sum(t for _,t in pairs[i:j]); fp+=sum(not t for _,t in pairs[i:j])
        recall=tp/pos; ap+=(recall-prev_recall)*(tp/(tp+fp)); prev_recall=recall; i=j
    return ap

def image_metrics(scores, truth, fov, threshold=0.5):
    m=metrics_from_counts(*confusion(scores,truth,fov,threshold))
    m["roc_auc"]=roc_auc(scores,truth,fov); m["average_precision"]=average_precision(scores,truth,fov)
    return m

def aggregate(per_image):
    keys=["dice","iou","sensitivity","specificity","precision","roc_auc","average_precision"]
    macro={k:_div(sum(m[k] for m in per_image if m[k] is not None),
                   sum(m[k] is not None for m in per_image)) for k in keys}
    pooled=metrics_from_counts(*(sum(m[k] for m in per_image) for k in ("tp","fp","fn","tn")))
    return {"macro":macro,"pooled":pooled}

def threshold_sweep(cases, thresholds: Sequence[float]):
    """cases: iterable of (scores, truth, fov). Selection metric: macro Dice."""
    cases=list(cases); rows=[]
    for th in thresholds:
        agg=aggregate([{**metrics_from_counts(*confusion(s,t,f,th)),
                        "roc_auc":None,"average_precision":None} for s,t,f in cases])
        rows.append({"threshold":th,**agg})
    best=max(rows,key=lambda r:(r["macro"]["dice"] is not None,r["macro"]["dice"] or -1))
    return rows,best
