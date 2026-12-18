"""Predict retinal vessels on one DRIVE test image and save the visualization."""

from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import v2

if __package__:
    from .model import UNet
else:
    from model import UNet


def load_model(checkpoint: Path, device: torch.device) -> UNet:
    model = UNet().to(device)
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True)
    )
    return model.eval()


def predict_probability(retina, model, device, *, tta=False):
    """Continuous vessel scores at native resolution (bilinear resize, no threshold)."""
    preprocess = v2.Compose([v2.ToImage(), v2.Resize((512, 512), antialias=True),
                             v2.ToDtype(torch.float32, scale=True)])
    image = preprocess(retina.convert("L")).unsqueeze(0).to(device)
    flips = [(False, False), (True, False), (False, True), (True, True)] if tta else [(False, False)]
    total = None
    with torch.inference_mode():
        for fh, fv in flips:
            x = torch.flip(image, dims=[3]) if fh else image
            x = torch.flip(x, dims=[2]) if fv else x
            y = model(x)
            y = torch.flip(y, dims=[3]) if fh else y
            y = torch.flip(y, dims=[2]) if fv else y
            total = y if total is None else total + y
    prob = (total / len(flips))[0, 0].cpu()
    prob = torch.nn.functional.interpolate(
        prob[None, None], size=(retina.height, retina.width),
        mode="bilinear", align_corners=False)[0, 0]
    return prob.clamp(0, 1).numpy()

def predict_mask(retina, model, device, *, threshold=0.5, tta=False):
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    prob = predict_probability(retina, model, device, tta=tta)
    return Image.fromarray(((prob >= threshold) * 255).astype("uint8"))


def make_overlay(retina: Image.Image, mask: Image.Image) -> Image.Image:
    base = retina.convert("RGB")
    red = Image.new("RGB", retina.size, (255, 0, 0))
    return Image.composite(Image.blend(base, red, 0.5), base, mask)


def main() -> None:
    from matplotlib.figure import Figure

    root = Path(__file__).resolve().parents[1]
    test_dir = root / "data" / "DRIVE" / "test" / "images"
    image_path = next(iter(sorted(test_dir.glob("*_test.tif"))), None)
    if image_path is None:
        raise FileNotFoundError(f"No DRIVE test images found in {test_dir}")

    output_dir = root / "output"
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(output_dir / "unet_best.pth", device)
    with Image.open(image_path) as source:
        retina = source.convert("L")
    mask = predict_mask(retina, model, device)
    overlay = make_overlay(retina, mask)
    overlay_path = output_dir / "vessel_overlay.png"
    overlay.save(overlay_path)

    figure = Figure(figsize=(12, 4.8), facecolor="#101820", layout="constrained")
    figure.suptitle(
        f"Retinal vessel segmentation · DRIVE {image_path.stem.split('_')[0]}",
        fontsize=19, color="white", fontweight="bold",
    )
    panels = (
        ("Grayscale retina", retina),
        ("Predicted binary mask", mask),
        ("Vessel overlay · 50% opacity", overlay),
    )
    for axis, (title, panel) in zip(figure.subplots(1, 3), panels):
        axis.imshow(panel, cmap="gray", vmin=0, vmax=255, interpolation="nearest")
        axis.set_title(title, fontsize=12, color="#dbe6ee", pad=10)
        axis.set_axis_off()
    comparison_path = output_dir / "vessel_comparison.png"
    figure.savefig(comparison_path, dpi=160)

    print(f"Predicted {image_path.name} on {device} at a 0.5 threshold.")
    print(f"Saved {overlay_path}")
    print(f"Saved {comparison_path}")


if __name__ == "__main__":
    main()
