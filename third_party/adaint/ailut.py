"""AiLUT (AdaInt, CVPR 2022) - inference-only, pure PyTorch.

Adapted from https://github.com/ImCharlesY/AdaInt (commit 5678851, adaint/model.py and
adaint/ailut_transform/ailut/csrc/ailut_transform_cpu.cpp), Copyright (c) Canqian Yang et al.,
Apache License 2.0 (see LICENSE in this folder).

Changes from the original:
- removed mmedit/mmcv dependencies, training code and losses;
- the CUDA/C++ `ailut_transform` extension is replaced by `bake_uniform_lut`, which evaluates the
  adaptive-interval trilinear lookup on a uniform grid (pure torch), so the image-adaptive LUT can be
  applied to any resolution with an ordinary uniform 3D LUT;
- ResNet-18 is built without downloading ImageNet weights (they come from the checkpoint).
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision


class Res18Backbone(nn.Module):
    def __init__(self, input_resolution: int = 224):
        super().__init__()
        net = torchvision.models.resnet18(weights=None)
        net.fc = nn.Identity()
        self.net = net
        self.input_resolution = input_resolution
        self.out_channels = 512

    def forward(self, imgs):
        imgs = F.interpolate(imgs, size=(self.input_resolution,) * 2, mode="bilinear", align_corners=False)
        return self.net(imgs).view(imgs.shape[0], -1)


class LUTGenerator(nn.Module):
    def __init__(self, n_colors: int, n_vertices: int, n_feats: int, n_ranks: int):
        super().__init__()
        self.weights_generator = nn.Linear(n_feats, n_ranks)
        self.basis_luts_bank = nn.Linear(n_ranks, n_colors * (n_vertices ** n_colors), bias=False)
        self.n_colors, self.n_vertices = n_colors, n_vertices

    def forward(self, x):
        weights = self.weights_generator(x)
        luts = self.basis_luts_bank(weights)
        # (b, c, d_b, d_g, d_r): the red index varies fastest, as in the original CUDA kernel
        return weights, luts.view(x.shape[0], -1, *((self.n_vertices,) * self.n_colors))


class AdaInt(nn.Module):
    def __init__(self, n_colors: int, n_vertices: int, n_feats: int):
        super().__init__()
        self.intervals_generator = nn.Linear(n_feats, (n_vertices - 1) * n_colors)
        self.n_vertices = n_vertices

    def forward(self, x):
        intervals = self.intervals_generator(x.view(x.shape[0], -1)).view(x.shape[0], -1, self.n_vertices - 1)
        intervals = intervals.softmax(-1)
        return F.pad(intervals.cumsum(-1), (1, 0), "constant", 0)  # (b, 3, d) sampling coordinates


class AiLUT(nn.Module):
    """Res18 backbone + 5 basis LUTs (33^3) + adaptive intervals (PPR10K configuration)."""

    def __init__(self, n_ranks: int = 5, n_vertices: int = 33, n_colors: int = 3):
        super().__init__()
        self.backbone = Res18Backbone()
        self.lut_generator = LUTGenerator(n_colors, n_vertices, self.backbone.out_channels, n_ranks)
        self.adaint = AdaInt(n_colors, n_vertices, self.backbone.out_channels)

    @torch.no_grad()
    def predict(self, imgs):
        """imgs: (b, 3, h, w) sRGB 0..1 (no mean/std normalisation, as in training).
        Returns luts (b, 3, d, d, d) indexed [c, b, g, r] and vertices (b, 3, d)."""
        codes = self.backbone(imgs)
        _, luts = self.lut_generator(codes)
        return luts, self.adaint(codes)


def _axis(vert: torch.Tensor, u: torch.Tensor):
    """Lower vertex index and fractional weight of samples u on a monotone vertex list (CPU kernel semantics)."""
    d = vert.shape[0]
    idx = torch.searchsorted(vert.contiguous(), u.contiguous(), right=False) - 1
    idx = idx.clamp(0, d - 2)
    v0, v1 = vert[idx], vert[idx + 1]
    return idx, (u - v0) / (v1 - v0 + 1e-10)


@torch.no_grad()
def bake_uniform_lut(lut: torch.Tensor, vert: torch.Tensor, size: int = 33) -> torch.Tensor:
    """Evaluate the AiLUT transform on a uniform size^3 grid.

    lut: (3, d, d, d) indexed [c, b, g, r]; vert: (3, d) for r, g, b.
    Returns (size, size, size, 3) indexed [r, g, b, c], float32 on the same device.
    """
    u = torch.linspace(0, 1, size, device=lut.device, dtype=lut.dtype)
    ri, rd = _axis(vert[0], u)
    gi, gd = _axis(vert[1], u)
    bi, bd = _axis(vert[2], u)
    rI, gI, bI = torch.meshgrid(ri, gi, bi, indexing="ij")
    rD, gD, bD = torch.meshgrid(rd, gd, bd, indexing="ij")
    out = torch.zeros(3, size, size, size, device=lut.device, dtype=lut.dtype)
    for db in (0, 1):
        wb = bD if db else 1 - bD
        for dg in (0, 1):
            wg = gD if dg else 1 - gD
            for dr in (0, 1):
                wr = rD if dr else 1 - rD
                out += (wr * wg * wb)[None] * lut[:, bI + db, gI + dg, rI + dr]
    return out.permute(1, 2, 3, 0).contiguous()
