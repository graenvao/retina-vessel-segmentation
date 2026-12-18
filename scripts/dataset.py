"""Load DRIVE training images and their first manual vessel annotations."""

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import tv_tensors
from torchvision.transforms import InterpolationMode, v2


class DRIVEDataset(Dataset):
    """Return (image, vessel mask, FOV mask), each (1, 512, 512) float32."""

    def __init__(self, root: str | Path | None = None, *, augment: bool = True):
        drive_root = (
            Path(root) if root is not None
            else Path(__file__).resolve().parents[1] / "data" / "DRIVE"
        )
        training_root = drive_root / "training"
        if not (training_root / "images").is_dir() and (drive_root / "images").is_dir():
            training_root = drive_root

        image_dir = training_root / "images"
        mask_dir = training_root / "1st_manual"
        for directory in (image_dir, mask_dir):
            if not directory.is_dir():
                raise FileNotFoundError(f"DRIVE directory not found: {directory}")

        fov_dirs = [training_root / "mask", mask_dir / "mask"]
        self.samples = []
        for image_path in sorted(image_dir.glob("*_training.tif")):
            image_id = image_path.stem.removesuffix("_training")
            mask_path = mask_dir / f"{image_id}_manual1.gif"
            fov_path = next((d / f"{image_id}_training_mask.gif" for d in fov_dirs
                             if (d / f"{image_id}_training_mask.gif").is_file()), None)
            if not mask_path.is_file():
                raise FileNotFoundError(f"Missing vessel annotation for {image_path.name}: {mask_path}")
            if fov_path is None:
                raise FileNotFoundError(f"Missing FOV mask for {image_path.name} in {fov_dirs}")
            self.samples.append((image_path, mask_path, fov_path))
        if not self.samples:
            raise FileNotFoundError(f"No DRIVE *_training.tif images found in {image_dir}")

        transforms = [v2.Resize((512, 512), antialias=True)]
        if augment:
            transforms.extend([
                v2.RandomHorizontalFlip(p=0.5),
                v2.RandomRotation(degrees=15, interpolation=InterpolationMode.BILINEAR),
            ])
        self.transform = v2.Compose(transforms)
        self.to_image = v2.ToImage()
        self.to_float = v2.ToDtype(torch.float32, scale=True)

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        image_path, mask_path, fov_path = self.samples[index]
        with Image.open(image_path) as source:
            image = self.to_image(source.convert("L"))
        with Image.open(mask_path) as source:
            mask = tv_tensors.Mask(self.to_image(source.convert("L")))
        with Image.open(fov_path) as source:
            fov = tv_tensors.Mask(self.to_image(source.convert("L")))

        # Pairwise v2 transforms share random parameters and use nearest-neighbor for masks.
        image, mask, fov = self.transform(image, mask, fov)
        return (self.to_float(image).as_subclass(torch.Tensor),
                (mask > 0).float(), (fov > 0).float())


def smoke_test() -> None:
    dataset = DRIVEDataset()
    batch_size = min(2, len(dataset))
    images, masks, fovs = next(iter(DataLoader(dataset, batch_size=batch_size)))

    assert images.shape == masks.shape == fovs.shape == (batch_size, 1, 512, 512)
    assert images.dtype == masks.dtype == torch.float32
    assert torch.all((images >= 0) & (images <= 1))
    assert torch.equal(torch.unique(masks), torch.tensor([0.0, 1.0]))
    print(f"Loaded {len(dataset)} DRIVE pairs. Images and masks: {tuple(images.shape)}.")
    print("Images are float32 in [0, 1]. Mask values are 0 and 1.")


if __name__ == "__main__":
    smoke_test()
