import sys
from pathlib import Path
import pytest
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from scripts.metrics import aggregate, average_precision, image_metrics, roc_auc, threshold_sweep
from scripts.upload import validate_upload

def test_fov_excludes_outside():
    m=image_metrics([[.9,.9],[.1,.9]],[[1,0],[0,1]],[[1,1],[1,0]],.5)
    assert (m["tp"],m["fp"],m["fn"],m["tn"])==(1,1,0,1)
    assert m["dice"]==pytest.approx(2/3)

def test_numpy_array_inputs():
    np=pytest.importorskip("numpy")
    m=image_metrics(np.array([[.9,.1]]),np.array([[1,0]]),np.array([[1,1]]),.5)
    assert m["dice"]==1.0 and m["roc_auc"]==1.0

def test_auc_ap_ties():
    s=[.5,.5,.5,.5]; t=[1,0,1,0]; f=[1]*4
    assert roc_auc(s,t,f)==0.5
    assert average_precision(s,t,f)==0.5

def test_threshold_sweep_validation_cases():
    rows,best=threshold_sweep([([.9,.4,.1],[1,1,0],[1,1,1])],[.3,.5,.95])
    assert best["threshold"]==.3 and len(rows)==3

def test_aggregate_macro_pooled():
    a=aggregate([image_metrics([.9],[1],[1]),image_metrics([.9],[0],[1])])
    assert a["pooled"]["precision"]==0.5

def test_upload_checks():
    img=Image.new("RGB",(565,584)); img.format="TIFF"
    validate_upload(1000,img)
    with pytest.raises(ValueError): validate_upload(16*1024*1024,img)
    bad=Image.new("RGB",(100,1000)); bad.format="PNG"
    with pytest.raises(ValueError): validate_upload(1000,bad)
    jpg=Image.new("RGB",(565,584)); jpg.format="JPEG"
    with pytest.raises(ValueError): validate_upload(1000,jpg)

def test_masked_loss_ignores_outside_fov():
    torch=pytest.importorskip("torch")
    from scripts.train import segmentation_loss
    pred=torch.tensor([[[[0.9,0.9]]]]); gt=torch.tensor([[[[1.,0.]]]])
    fov=torch.tensor([[[[1.,0.]]]])
    assert segmentation_loss(pred,gt,fov) < segmentation_loss(pred,gt)

def test_probability_native_and_tta():
    torch=pytest.importorskip("torch")
    from scripts.predict import predict_probability
    class M(torch.nn.Module):
        def forward(self,x): return torch.full_like(x,0.7)
    p=predict_probability(Image.new("L",(565,584)),M(),torch.device("cpu"),tta=True)
    assert p.shape==(584,565) and abs(float(p.mean())-0.7)<1e-6
