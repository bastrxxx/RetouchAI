"""Image-Adaptive 3D LUT (TPAMI 2020) - inference-only, pure PyTorch.

Adapted from https://github.com/HuiZeng/Image-Adaptive-3DLUT (models.py: Classifier, demo_eval.py),
Copyright (c) Hui Zeng et al., Apache License 2.0 (see LICENSE in this folder).
Changes: removed training code and the CUDA trilinear extension; the three basis LUTs are stored in one
tensor and the image-adaptive LUT is returned as a plain array (applied elsewhere with grid_sample).
"""
from __future__ import annotations

import torch
import torch.nn as nn


def _block(i, o, norm):
    layers = [nn.Conv2d(i, o, 3, stride=2, padding=1), nn.LeakyReLU(0.2)]
    if norm:
        layers.append(nn.InstanceNorm2d(o, affine=True))
    return layers


class Classifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Upsample(size=(256, 256), mode="bilinear"),
            nn.Conv2d(3, 16, 3, stride=2, padding=1), nn.LeakyReLU(0.2), nn.InstanceNorm2d(16, affine=True),
            *_block(16, 32, True), *_block(32, 64, True), *_block(64, 128, True), *_block(128, 128, False),
            nn.Dropout(p=0.5),
            nn.Conv2d(128, 3, 8, padding=0),
        )

    def forward(self, x):
        return self.model(x)


class AdaptiveLUT(nn.Module):
    def __init__(self, n_luts: int = 3, dim: int = 33):
        super().__init__()
        self.classifier = Classifier()
        self.luts = nn.Parameter(torch.zeros(n_luts, 3, dim, dim, dim), requires_grad=False)  # [k, c, b, g, r]

    @torch.no_grad()
    def predict(self, imgs):
        """imgs (1, 3, h, w) sRGB 0..1 -> LUT (dim, dim, dim, 3) indexed [r, g, b, c]."""
        w = self.classifier(imgs).view(-1)
        lut = (w.view(-1, 1, 1, 1, 1) * self.luts).sum(0)
        return lut.permute(3, 2, 1, 0).contiguous()
