# Copyright 2022 Google LLC.  Licensed under the Apache License, Version 2.0 (see LICENSE).
#
# PyTorch port of the MAXIM model from https://github.com/google-research/maxim
# (maxim/models/maxim.py, Flax).  Written for RetouchAI: module and parameter names mirror the Flax
# auto-generated names exactly, so the official checkpoint.npz files convert 1:1 (see convert_npz()).
# Tensors are kept channels-last (N, H, W, C) like the original; convolutions permute internally.
"""MAXIM: Multi-Axis MLP for Image Processing (CVPR 2022) - PyTorch inference port."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

_EPS = 1e-6  # flax LayerNorm epsilon


def _gelu(x):
    return F.gelu(x, approximate="tanh")  # flax nn.gelu default (approximate=True)


def _ln(c):
    return nn.LayerNorm(c, eps=_EPS)


class Conv(nn.Module):
    """flax nn.Conv with padding='SAME' on NHWC tensors."""

    def __init__(self, cin, cout, k=3, stride=1):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(cout, cin, k, k))
        self.bias = nn.Parameter(torch.zeros(cout))
        self.stride, self.k = stride, k

    def forward(self, x):
        x = x.permute(0, 3, 1, 2)
        if self.k == 4:  # 4x4 stride 2 SAME on even sizes: pad 1 each side
            x = F.conv2d(x, self.weight, self.bias, 2, 1)
        else:
            x = F.conv2d(x, self.weight, self.bias, self.stride, self.k // 2)
        return x.permute(0, 2, 3, 1)


class ConvT(nn.Module):
    """flax nn.ConvTranspose(kernel 2, stride 2, SAME). Weight stored torch-style (in, out, 2, 2), already
    flipped at conversion (lax.conv_transpose does not flip the kernel)."""

    def __init__(self, cin, cout):
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(cin, cout, 2, 2))
        self.bias = nn.Parameter(torch.zeros(cout))

    def forward(self, x):
        x = F.conv_transpose2d(x.permute(0, 3, 1, 2), self.weight, self.bias, stride=2)
        return x.permute(0, 2, 3, 1)


def block_images(x, fh, fw):
    n, h, w, c = x.shape
    gh, gw = h // fh, w // fw
    x = x.reshape(n, gh, fh, gw, fw, c).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(n, gh * gw, fh * fw, c)


def unblock_images(x, gh, gw, fh, fw):
    n, _, _, c = x.shape
    x = x.reshape(n, gh, gw, fh, fw, c).permute(0, 1, 3, 2, 4, 5)
    return x.reshape(n, gh * fh, gw * fw, c)


def _mix_grid(dense, v):
    """Dense over the grid axis (-3) of (N, G, P, C) == swapaxes(-1,-3) -> Dense -> swapaxes, as one matmul."""
    n, g, p, c = v.shape
    y = torch.matmul(dense.weight, v.reshape(n, g, p * c)) + dense.bias[:, None]
    return y.reshape(n, g, p, c)


def _mix_block(dense, v):
    """Dense over the block axis (-2) of (N, G, P, C), as one matmul."""
    return torch.matmul(dense.weight, v) + dense.bias[:, None]


class MlpBlock(nn.Module):
    def __init__(self, d, mlp_dim):
        super().__init__()
        self.Dense_0 = nn.Linear(d, mlp_dim)
        self.Dense_1 = nn.Linear(mlp_dim, d)

    def forward(self, x):
        return self.Dense_1(_gelu(self.Dense_0(x)))


class UpSampleRatio(nn.Module):
    def __init__(self, cin, features, ratio):
        super().__init__()
        self.ratio = ratio
        self.Conv_0 = Conv(cin, features, 1)

    def forward(self, x):
        if self.ratio != 1:
            n, h, w, c = x.shape
            size = (int(h * self.ratio), int(w * self.ratio))
            x = F.interpolate(x.permute(0, 3, 1, 2), size=size, mode="bilinear", align_corners=False,
                              antialias=self.ratio < 1).permute(0, 2, 3, 1)
        return self.Conv_0(x)


class CALayer(nn.Module):
    def __init__(self, features, reduction=4):
        super().__init__()
        self.Conv_0 = Conv(features, features // reduction, 1)
        self.Conv_1 = Conv(features // reduction, features, 1)

    def forward(self, x):
        y = x.mean(dim=(1, 2), keepdim=True)
        y = torch.sigmoid(self.Conv_1(F.relu(self.Conv_0(y))))
        return x * y


class RCAB(nn.Module):
    def __init__(self, features, reduction=4, slope=0.2):
        super().__init__()
        self.LayerNorm = _ln(features)
        self.conv1 = Conv(features, features, 3)
        self.conv2 = Conv(features, features, 3)
        self.channel_attention = CALayer(features, reduction)
        self.slope = slope

    def forward(self, x):
        y = self.LayerNorm(x)
        y = F.leaky_relu(self.conv1(y), self.slope)
        y = self.channel_attention(self.conv2(y))
        return x + y


class GridGatingUnit(nn.Module):
    def __init__(self, c, n):
        super().__init__()
        self.intermediate_layernorm = _ln(c // 2)
        self.Dense_0 = nn.Linear(n, n)

    def forward(self, x):  # x: (N, G, P, C), spatial dim = -3
        u, v = x.chunk(2, dim=-1)
        v = self.intermediate_layernorm(v)
        v = _mix_grid(self.Dense_0, v)
        return u * (v + 1.0)


class BlockGatingUnit(nn.Module):
    def __init__(self, c, n):
        super().__init__()
        self.intermediate_layernorm = _ln(c // 2)
        self.Dense_0 = nn.Linear(n, n)

    def forward(self, x):  # spatial dim = -2
        u, v = x.chunk(2, dim=-1)
        v = self.intermediate_layernorm(v)
        v = _mix_block(self.Dense_0, v)
        return u * (v + 1.0)


class GridGmlpLayer(nn.Module):
    def __init__(self, c, grid_size, factor=2):
        super().__init__()
        self.gh, self.gw = grid_size
        self.LayerNorm = _ln(c)
        self.in_project = nn.Linear(c, c * factor)
        self.GridGatingUnit = GridGatingUnit(c * factor, self.gh * self.gw)
        self.out_project = nn.Linear(c * factor // 2, c)

    def forward(self, x):
        n, h, w, c = x.shape
        fh, fw = h // self.gh, w // self.gw
        x = block_images(x, fh, fw)
        y = _gelu(self.in_project(self.LayerNorm(x)))
        y = self.out_project(self.GridGatingUnit(y))
        return unblock_images(x + y, self.gh, self.gw, fh, fw)


class BlockGmlpLayer(nn.Module):
    def __init__(self, c, block_size, factor=2):
        super().__init__()
        self.fh, self.fw = block_size
        self.LayerNorm = _ln(c)
        self.in_project = nn.Linear(c, c * factor)
        self.BlockGatingUnit = BlockGatingUnit(c * factor, self.fh * self.fw)
        self.out_project = nn.Linear(c * factor // 2, c)

    def forward(self, x):
        n, h, w, c = x.shape
        gh, gw = h // self.fh, w // self.fw
        x = block_images(x, self.fh, self.fw)
        y = _gelu(self.in_project(self.LayerNorm(x)))
        y = self.out_project(self.BlockGatingUnit(y))
        return unblock_images(x + y, gh, gw, self.fh, self.fw)


class ResidualSplitHeadMultiAxisGmlpLayer(nn.Module):
    def __init__(self, c, block_size, grid_size, input_proj_factor=2, block_gmlp_factor=2, grid_gmlp_factor=2):
        super().__init__()
        self.LayerNorm_in = _ln(c)
        self.in_project = nn.Linear(c, c * input_proj_factor)
        h = c * input_proj_factor // 2
        self.GridGmlpLayer = GridGmlpLayer(h, grid_size, grid_gmlp_factor)
        self.BlockGmlpLayer = BlockGmlpLayer(h, block_size, block_gmlp_factor)
        self.out_project = nn.Linear(c * input_proj_factor, c)

    def forward(self, x):
        y = _gelu(self.in_project(self.LayerNorm_in(x)))
        u, v = y.chunk(2, dim=-1)
        y = torch.cat([self.GridGmlpLayer(u), self.BlockGmlpLayer(v)], dim=-1)
        return x + self.out_project(y)


class RDCAB(nn.Module):
    def __init__(self, features, reduction=4):
        super().__init__()
        self.LayerNorm = _ln(features)
        self.channel_mixing = MlpBlock(features, features)
        self.channel_attention = CALayer(features, reduction)

    def forward(self, x):
        return x + self.channel_attention(self.channel_mixing(self.LayerNorm(x)))


class BottleneckBlock(nn.Module):
    def __init__(self, cin, features, block_size, grid_size, num_groups, reduction=4):
        super().__init__()
        self.num_groups = num_groups
        self.input_proj = Conv(cin, features, 1)
        for i in range(num_groups):
            setattr(self, f"SplitHeadMultiAxisGmlpLayer_{i}",
                    ResidualSplitHeadMultiAxisGmlpLayer(features, block_size, grid_size))
            setattr(self, f"channel_attention_block_1_{i}", RDCAB(features, reduction))

    def forward(self, x):
        x = self.input_proj(x)
        s = x
        for i in range(self.num_groups):
            x = getattr(self, f"SplitHeadMultiAxisGmlpLayer_{i}")(x)
            x = getattr(self, f"channel_attention_block_1_{i}")(x)
        return x + s


class GetSpatialGatingWeights(nn.Module):
    def __init__(self, c, block_size, grid_size, input_proj_factor=2):
        super().__init__()
        self.gh, self.gw = grid_size
        self.fh, self.fw = block_size
        self.LayerNorm_in = _ln(c)
        self.in_project = nn.Linear(c, c * input_proj_factor)
        self.Dense_0 = nn.Linear(self.gh * self.gw, self.gh * self.gw)
        self.Dense_1 = nn.Linear(self.fh * self.fw, self.fh * self.fw)
        self.out_project = nn.Linear(c * input_proj_factor, c)

    def forward(self, x):
        n, h, w, c = x.shape
        x = _gelu(self.in_project(self.LayerNorm_in(x)))
        u, v = x.chunk(2, dim=-1)
        fh, fw = h // self.gh, w // self.gw
        u = block_images(u, fh, fw)
        u = _mix_grid(self.Dense_0, u)
        u = unblock_images(u, self.gh, self.gw, fh, fw)
        gh, gw = h // self.fh, w // self.fw
        v = block_images(v, self.fh, self.fw)
        v = _mix_block(self.Dense_1, v)
        v = unblock_images(v, gh, gw, self.fh, self.fw)
        return self.out_project(torch.cat([u, v], dim=-1))


class CrossGatingBlock(nn.Module):
    def __init__(self, cx, cy, features, block_size, grid_size, upsample_y=True):
        super().__init__()
        self.upsample_y = upsample_y
        if upsample_y:
            self.ConvTranspose_0 = ConvT(cy, features)
            cy = features
        self.Conv_0 = Conv(cx, features, 1)
        self.Conv_1 = Conv(cy, features, 1)
        c = features
        self.LayerNorm_x = _ln(c)
        self.in_project_x = nn.Linear(c, c)
        self.SplitHeadMultiAxisGating_x = GetSpatialGatingWeights(c, block_size, grid_size)
        self.LayerNorm_y = _ln(c)
        self.in_project_y = nn.Linear(c, c)
        self.SplitHeadMultiAxisGating_y = GetSpatialGatingWeights(c, block_size, grid_size)
        self.out_project_y = nn.Linear(c, c)
        self.out_project_x = nn.Linear(c, c)

    def forward(self, x, y):
        if self.upsample_y:
            y = self.ConvTranspose_0(y)
        x = self.Conv_0(x)
        y = self.Conv_1(y)
        sx, sy = x, y
        x = _gelu(self.in_project_x(self.LayerNorm_x(x)))
        gx = self.SplitHeadMultiAxisGating_x(x)
        y = _gelu(self.in_project_y(self.LayerNorm_y(y)))
        gy = self.SplitHeadMultiAxisGating_y(y)
        y = self.out_project_y(y * gx) + sy
        x = self.out_project_x(x * gy) + y + sx
        return x, y


class UNetEncoderBlock(nn.Module):
    def __init__(self, cin, features, block_size, grid_size, num_groups, downsample=True, use_cross_gating=False):
        super().__init__()
        self.num_groups, self.downsample = num_groups, downsample
        self.Conv_0 = Conv(cin, features, 1)
        for i in range(num_groups):
            setattr(self, f"SplitHeadMultiAxisGmlpLayer_{i}",
                    ResidualSplitHeadMultiAxisGmlpLayer(features, block_size, grid_size))
            setattr(self, f"channel_attention_block_1{i}", RCAB(features))
        if use_cross_gating:
            self.cross_gating_block = CrossGatingBlock(features, features, features, block_size, grid_size,
                                                       upsample_y=False)
        if downsample:
            self.Conv_1 = Conv(features, features, 4, 2)

    def forward(self, x, skip=None, enc=None, dec=None):
        if skip is not None:
            x = torch.cat([x, skip], dim=-1)
        x = self.Conv_0(x)
        s = x
        for i in range(self.num_groups):
            x = getattr(self, f"SplitHeadMultiAxisGmlpLayer_{i}")(x)
            x = getattr(self, f"channel_attention_block_1{i}")(x)
        x = x + s
        if enc is not None and dec is not None:
            x, _ = self.cross_gating_block(x, enc + dec)
        if self.downsample:
            return self.Conv_1(x), x
        return x


class UNetDecoderBlock(nn.Module):
    def __init__(self, cin, cbridge, features, block_size, grid_size, num_groups):
        super().__init__()
        self.ConvTranspose_0 = ConvT(cin, features)
        self.UNetEncoderBlock_0 = UNetEncoderBlock(features + cbridge, features, block_size, grid_size,
                                                   num_groups, downsample=False)

    def forward(self, x, bridge):
        return self.UNetEncoderBlock_0(self.ConvTranspose_0(x), skip=bridge)


class SAM(nn.Module):
    def __init__(self, features, out_ch=3):
        super().__init__()
        self.Conv_0 = Conv(features, features, 3)
        self.Conv_1 = Conv(features, out_ch, 3)
        self.Conv_2 = Conv(out_ch, features, 3)

    def forward(self, x, x_image):
        x1 = self.Conv_0(x)
        image = self.Conv_1(x) + x_image
        x2 = torch.sigmoid(self.Conv_2(image))
        return x1 * x2 + x, image


class MAXIM(nn.Module):
    """Defaults = 'S' variants used by the official checkpoints (features 32, depth 3, num_groups 2,
    2 bottleneck blocks, 3 supervision scales). num_stages: 3 (Denoising/Deblurring) or 2 (others)."""

    def __init__(self, num_stages=3, features=32, depth=3, num_groups=2, num_bottleneck_blocks=2,
                 num_supervision_scales=3, high_res_stages=2, block_size_hr=(16, 16), block_size_lr=(8, 8),
                 grid_size_hr=(16, 16), num_outputs=3):
        super().__init__()
        self.num_stages, self.depth, self.nss = num_stages, depth, num_supervision_scales
        self.num_bottleneck_blocks = num_bottleneck_blocks
        f = features
        up_idx = 0
        for s in range(num_stages):
            for i in range(num_supervision_scales):
                setattr(self, f"stage_{s}_input_conv_{i}", Conv(3, (2 ** i) * f, 3))
                if s > 0:
                    bs = block_size_hr if i < high_res_stages else block_size_lr
                    gs = grid_size_hr if i < high_res_stages else block_size_lr
                    setattr(self, f"stage_{s}_input_fuse_sam_{i}",
                            CrossGatingBlock((2 ** i) * f, (2 ** i) * f, (2 ** i) * f, bs, gs, upsample_y=False))
            for i in range(depth):
                bs = block_size_hr if i < high_res_stages else block_size_lr
                gs = grid_size_hr if i < high_res_stages else block_size_lr
                cin = (2 ** (i - 1)) * f if i > 0 else f
                if i < num_supervision_scales:
                    cin += (2 ** i) * f
                setattr(self, f"stage_{s}_encoder_block_{i}",
                        UNetEncoderBlock(cin, (2 ** i) * f, bs, gs, num_groups, True, use_cross_gating=s > 0))
            cb = (2 ** (depth - 1)) * f
            for i in range(num_bottleneck_blocks):
                setattr(self, f"stage_{s}_global_block_{i}",
                        BottleneckBlock(cb, cb, block_size_lr, block_size_lr, num_groups))
            gcur = cb
            for i in reversed(range(depth)):
                bs = block_size_hr if i < high_res_stages else block_size_lr
                gs = grid_size_hr if i < high_res_stages else block_size_lr
                for j in range(depth):
                    setattr(self, f"UpSampleRatio_{up_idx}", UpSampleRatio((2 ** j) * f, (2 ** i) * f, 2 ** (j - i)))
                    up_idx += 1
                setattr(self, f"stage_{s}_cross_gating_block_{i}",
                        CrossGatingBlock(depth * (2 ** i) * f, gcur, (2 ** i) * f, bs, gs, upsample_y=True))
                gcur = (2 ** i) * f
            for i in reversed(range(depth)):
                bs = block_size_hr if i < high_res_stages else block_size_lr
                gs = grid_size_hr if i < high_res_stages else block_size_lr
                for j in range(depth):  # skip_features[j] has (2**(depth-1-j))*f channels
                    setattr(self, f"UpSampleRatio_{up_idx}",
                            UpSampleRatio((2 ** (depth - 1 - j)) * f, (2 ** i) * f, 2 ** (depth - j - 1 - i)))
                    up_idx += 1
                cprev = cb if i == depth - 1 else (2 ** (i + 1)) * f
                setattr(self, f"stage_{s}_decoder_block_{i}",
                        UNetDecoderBlock(cprev, depth * (2 ** i) * f, (2 ** i) * f, bs, gs, num_groups))
                if i < num_supervision_scales:
                    if s < num_stages - 1:
                        setattr(self, f"stage_{s}_supervised_attention_module_{i}", SAM((2 ** i) * f, num_outputs))
                    else:
                        setattr(self, f"stage_{s}_output_conv_{i}", Conv((2 ** i) * f, num_outputs, 3))

    def forward(self, x):
        """x: (N, H, W, 3) float in [0,1], H and W multiples of 64. Returns final-stage full-res (N, H, W, 3)."""
        n, h, w, c = x.shape
        shortcuts = [x]
        for i in range(1, self.nss):
            shortcuts.append(F.interpolate(x.permute(0, 3, 1, 2), size=(h // 2 ** i, w // 2 ** i),
                                           mode="nearest-exact").permute(0, 2, 3, 1))
        sam_features, encs_prev, decs_prev = [], [], []
        up_idx = 0
        out = None
        for s in range(self.num_stages):
            x_scales = []
            for i in range(self.nss):
                xs = getattr(self, f"stage_{s}_input_conv_{i}")(shortcuts[i])
                if s > 0:
                    xs, _ = getattr(self, f"stage_{s}_input_fuse_sam_{i}")(xs, sam_features.pop())
                x_scales.append(xs)
            encs = []
            x = x_scales[0]
            for i in range(self.depth):
                x_scale = x_scales[i] if i < self.nss else None
                enc_prev = encs_prev.pop() if s > 0 else None
                dec_prev = decs_prev.pop() if s > 0 else None
                x, bridge = getattr(self, f"stage_{s}_encoder_block_{i}")(x, skip=x_scale, enc=enc_prev,
                                                                          dec=dec_prev)
                encs.append(bridge)
            for i in range(self.num_bottleneck_blocks):
                x = getattr(self, f"stage_{s}_global_block_{i}")(x)
            g = x
            skip_features = []
            for i in reversed(range(self.depth)):
                sig = []
                for j, enc in enumerate(encs):
                    sig.append(getattr(self, f"UpSampleRatio_{up_idx}")(enc))
                    up_idx += 1
                skips, g = getattr(self, f"stage_{s}_cross_gating_block_{i}")(torch.cat(sig, dim=-1), g)
                skip_features.append(skips)
            outputs, decs, sam_features = [], [], []
            for i in reversed(range(self.depth)):
                sig = []
                for j, sk in enumerate(skip_features):
                    sig.append(getattr(self, f"UpSampleRatio_{up_idx}")(sk))
                    up_idx += 1
                x = getattr(self, f"stage_{s}_decoder_block_{i}")(x, torch.cat(sig, dim=-1))
                decs.append(x)
                if i < self.nss:
                    if s < self.num_stages - 1:
                        sam, o = getattr(self, f"stage_{s}_supervised_attention_module_{i}")(x, shortcuts[i])
                        outputs.append(o)
                        sam_features.append(sam)
                    elif i == 0:  # only the full-resolution output of the last stage is needed
                        out = getattr(self, f"stage_{s}_output_conv_{i}")(x) + shortcuts[i]
            encs_prev = encs[::-1]
            decs_prev = decs
        return out


def convert_npz(npz_path) -> dict:
    """Official Flax checkpoint.npz -> PyTorch state dict for MAXIM above (float32 tensors)."""
    import numpy as np
    d = np.load(npz_path)
    sd = {}
    for k in d.files:
        if not k.startswith("opt/target/"):
            continue
        parts = k[len("opt/target/"):].split("/")
        v = torch.from_numpy(np.asarray(d[k], dtype=np.float32))
        leaf, mods = parts[-1], parts[:-1]
        if leaf == "kernel":
            if v.ndim == 4:
                if mods[-1].startswith("ConvTranspose"):
                    v = v.permute(2, 3, 0, 1).flip(2, 3)  # (kh,kw,in,out) -> (in,out,kh,kw), flipped
                else:
                    v = v.permute(3, 2, 0, 1)  # (kh,kw,in,out) -> (out,in,kh,kw)
            else:
                v = v.t()  # Dense (in,out) -> (out,in)
            leaf = "weight"
        elif leaf == "scale":
            leaf = "weight"
        sd[".".join(mods + [leaf])] = v.contiguous()
    return sd
