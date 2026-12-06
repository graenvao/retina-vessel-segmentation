"""U-Net for binary segmentation of grayscale retinal images."""

import torch
from torch import nn


def double_conv(in_channels: int, out_channels: int) -> nn.Sequential:
    """Apply two convolutions while preserving spatial dimensions."""
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.ReLU(inplace=True),
    )


class UNet(nn.Module):
    """Map grayscale images to one vessel probability per pixel."""

    def __init__(self):
        super().__init__()
        widths = (64, 128, 256, 512)
        self.encoder = nn.ModuleList()
        channels = 1
        for width in widths:
            self.encoder.append(double_conv(channels, width))
            channels = width
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = double_conv(channels, channels * 2)

        self.upsamplers = nn.ModuleList()
        self.decoder = nn.ModuleList()
        for width in reversed(widths):
            self.upsamplers.append(nn.ConvTranspose2d(2 * width, width, 2, stride=2))
            self.decoder.append(double_conv(2 * width, width))
        self.output = nn.Sequential(nn.Conv2d(widths[0], 1, 1), nn.Sigmoid())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        for block in self.encoder:
            x = block(x)
            skips.append(x)
            x = self.pool(x)

        x = self.bottleneck(x)
        for upsample, block, skip in zip(self.upsamplers, self.decoder, reversed(skips)):
            x = upsample(x, output_size=skip.shape)
            x = block(torch.cat((skip, x), dim=1))
        return self.output(x)


if __name__ == "__main__":
    model = UNet().eval()
    with torch.inference_mode():
        image = torch.randn(1, 1, 512, 512)
        prediction = model(image)
    assert prediction.shape == (1, 1, 512, 512)
    assert torch.all((prediction >= 0) & (prediction <= 1))
    print(f"Input {tuple(image.shape)} -> output {tuple(prediction.shape)}")
