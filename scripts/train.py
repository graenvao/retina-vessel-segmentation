"""Train the grayscale DRIVE U-Net and save its best validation weights."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Subset

if __package__:
    from .dataset import DRIVEDataset
    from .model import UNet
else:
    from dataset import DRIVEDataset
    from model import UNet


def segmentation_loss(predictions, masks, fovs=None):
    """BCE + soft Dice computed inside the FOV mask only."""
    if fovs is None: fovs = torch.ones_like(masks)
    bce_map = F.binary_cross_entropy(predictions, masks, reduction="none")
    bce = (bce_map * fovs).sum() / fovs.sum().clamp(min=1)
    dims = (1, 2, 3)
    overlap = (predictions * masks * fovs).sum(dim=dims)
    total = (predictions * fovs).sum(dim=dims) + (masks * fovs).sum(dim=dims)
    dice = (2 * overlap + 1e-6) / (total + 1e-6)
    return bce + (1 - dice).mean()


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    with torch.set_grad_enabled(training):
        for images, masks, fovs in loader:
            images, masks, fovs = images.to(device), masks.to(device), fovs.to(device)
            if training:
                optimizer.zero_grad(set_to_none=True)
            loss = segmentation_loss(model(images), masks, fovs)
            if training:
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(images)
    return total_loss / len(loader.dataset)


def train(epochs=20):
    torch.manual_seed(42)
    dataset = DRIVEDataset()
    if len(dataset) < 2:
        raise ValueError("Training and validation require at least two DRIVE pairs.")
    indices = torch.randperm(len(dataset)).tolist()
    val_size = max(1, len(indices) // 5)
    ids = [p.stem.removesuffix("_training") for p, _, _ in dataset.samples]
    root = Path(__file__).resolve().parents[1]
    (root / "results").mkdir(exist_ok=True)
    (root / "results" / "split_manifest.json").write_text(json.dumps({
        "seed": 42, "method": "torch.randperm(20) after torch.manual_seed(42); first 4 = validation",
        "validation_ids": [ids[i] for i in indices[:val_size]],
        "train_ids": [ids[i] for i in indices[val_size:]]}, indent=2) + "\n")
    train_set = Subset(dataset, indices[val_size:])
    val_set = Subset(DRIVEDataset(augment=False), indices[:val_size])
    train_loader = DataLoader(train_set, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=4)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = UNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    checkpoint = Path(__file__).resolve().parents[1] / "output" / "unet_best.pth"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    best_loss = float("inf")
    print(f"Training on {device} with {len(train_set)} training and {len(val_set)} validation images.", flush=True)
    for epoch in range(1, epochs + 1):
        train_loss = run_epoch(model, train_loader, device, optimizer)
        val_loss = run_epoch(model, val_loader, device)
        print(f"Epoch {epoch}/{epochs} | train loss {train_loss:.6f} | validation loss {val_loss:.6f}", flush=True)
        if val_loss < best_loss:
            # Finish writing before replacing the previous best weights.
            with NamedTemporaryFile(dir=checkpoint.parent, delete=False) as temp:
                temp_path = Path(temp.name)
            try:
                torch.save(model.state_dict(), temp_path)
                temp_path.replace(checkpoint)
            finally:
                temp_path.unlink(missing_ok=True)
            best_loss = val_loss
            digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            (root / "results" / "checkpoint_manifest.json").write_text(json.dumps({
                "checkpoint": "output/unet_best.pth", "sha256": digest,
                "bytes": checkpoint.stat().st_size, "best_epoch": epoch,
                "best_validation_loss": best_loss, "seed": 42,
                "split": "results/split_manifest.json", "threshold_default": 0.5,
                "selection": "lowest FOV-masked validation loss"}, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=20)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    train(args.epochs)
