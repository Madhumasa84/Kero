"""Compact depthwise-separable U-Net (training-time definition, PyTorch).

Importing this module requires PyTorch, which is an optional training
dependency. Runtime inference uses the exported ONNX file through OpenCV's DNN
module (see ``segmentation.py``) and does not import torch.

Outputs two logits per pixel: channel 0 is the ring-centreline heatmap and
channel 1 the region covered by a visible ring pattern.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

CHANNELS = (16, 32, 48, 64)
INPUT_CHANNELS = 2
OUTPUT_CHANNELS = 2
STRIDE = 8  # input height and width must be multiples of this


class SeparableConv(nn.Sequential):
    def __init__(self, inputs: int, outputs: int, dilation: int = 1):
        super().__init__(
            nn.Conv2d(
                inputs,
                inputs,
                3,
                padding=dilation,
                dilation=dilation,
                groups=inputs,
                bias=False,
            ),
            nn.BatchNorm2d(inputs),
            nn.ReLU(inplace=True),
            nn.Conv2d(inputs, outputs, 1, bias=False),
            nn.BatchNorm2d(outputs),
            nn.ReLU(inplace=True),
        )


class CompactRingUNet(nn.Module):
    def __init__(self, channels: tuple[int, ...] = CHANNELS):
        super().__init__()
        c1, c2, c3, c4 = channels
        self.stem = nn.Sequential(
            nn.Conv2d(INPUT_CHANNELS, c1, 3, padding=1, bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
        )
        self.enc1 = nn.Sequential(SeparableConv(c1, c1), SeparableConv(c1, c1))
        self.enc2 = nn.Sequential(SeparableConv(c1, c2), SeparableConv(c2, c2))
        self.enc3 = nn.Sequential(SeparableConv(c2, c3), SeparableConv(c3, c3))
        self.bottleneck = nn.Sequential(
            SeparableConv(c3, c4), SeparableConv(c4, c4, dilation=2)
        )
        self.dec3 = SeparableConv(c4 + c3, c3)
        self.dec2 = SeparableConv(c3 + c2, c2)
        self.dec1 = nn.Sequential(SeparableConv(c2 + c1, c1), SeparableConv(c1, c1))
        self.head = nn.Conv2d(c1, OUTPUT_CHANNELS, 1)

    @staticmethod
    def _up(x: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
        return F.interpolate(
            x, size=like.shape[-2:], mode="bilinear", align_corners=False
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(self.stem(x))
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        b = self.bottleneck(F.max_pool2d(e3, 2))
        d3 = self.dec3(torch.cat([self._up(b, e3), e3], 1))
        d2 = self.dec2(torch.cat([self._up(d3, e2), e2], 1))
        d1 = self.dec1(torch.cat([self._up(d2, e1), e1], 1))
        return self.head(d1)


def parameter_count(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
