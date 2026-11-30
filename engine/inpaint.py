"""Công cụ Xoá (Remove) bằng cọ: người dùng tô lên vật cần xoá, app lấp lại bằng AI.

- Vùng lớn: LaMa (Suvorov et al. 2021, Apache 2.0) bản ONNX, chạy 512x512 trên vùng cắt quanh nét cọ.
- Nốt nhỏ (mụn, sợi tóc ngắn): vá nhanh bằng nội suy + mượn texture da (skin.heal), gần như tức thì.

Nét cọ lưu ở toạ độ chuẩn hoá (0..1) nên áp được cho ảnh preview lẫn ảnh gốc khi xuất.
stroke = {"m": "heal" | "keep" | "erase", "r": bán kính / cạnh dài ảnh, "p": [[x, y], ...]}
"""
from __future__ import annotations

import os
import threading

import cv2
import numpy as np

from . import paths
from .util import fblur

from . import skin as SK

MODEL_REL = "inpaint/lama_fp32.onnx"
_sess = None
_lock = threading.Lock()
SIZE = 512


def _session():
    global _sess
    if _sess is None and paths.has(MODEL_REL):
        _sess = paths.ort_session(paths.model(MODEL_REL))
    return _sess


def available() -> bool:
    return paths.has(MODEL_REL)


def stroke_mask(shape, st: dict, soft: bool = False) -> np.ndarray:
    """Vẽ nét cọ thành mask uint8 (0/255), hoặc float 0..1 viền mềm khi soft=True."""
    h, w = shape[:2]
    L = max(h, w)
    r = max(1.0, float(st.get("r", 0.01)) * L)
    pts = np.asarray(st.get("p") or [], np.float32).reshape(-1, 2) * np.array([w, h], np.float32)
    m = np.zeros((h, w), np.uint8)
    if not len(pts):
        return m.astype(np.float32) if soft else m
    sh = 4  # sub-pixel
    ip = np.round(pts * (1 << sh)).astype(np.int32)
    ir = int(round(r * (1 << sh)))
    if len(ip) == 1:
        cv2.circle(m, tuple(ip[0]), ir, 255, -1, cv2.LINE_AA, sh)
    else:
        cv2.polylines(m, [ip.reshape(-1, 1, 2)], False, 255, max(1, int(round(2 * r))), cv2.LINE_AA, sh)
        for q in (ip[0], ip[-1]):
            cv2.circle(m, tuple(q), ir, 255, -1, cv2.LINE_AA, sh)
    if soft:
        f = m.astype(np.float32) / 255.0
        return fblur(f, (0, 0), max(0.6, r * 0.25))
    return m


def _lama(crop: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """crop uint8 HxWx3, mask uint8 HxW -> uint8 HxWx3 đã lấp."""
    h, w = mask.shape
    img = cv2.resize(crop, (SIZE, SIZE), interpolation=cv2.INTER_AREA if max(h, w) > SIZE else cv2.INTER_CUBIC)
    m = cv2.resize(mask, (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)
    m = (cv2.dilate(m, np.ones((5, 5), np.uint8)) > 20).astype(np.float32)
    x = img.astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    with _lock:
        out = _session().run(None, {"image": x, "mask": m[None, None]})[0][0]
    out = np.clip(out.transpose(1, 2, 0), 0, 255).astype(np.uint8)
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_CUBIC if max(h, w) > SIZE else cv2.INTER_AREA)


def heal_stroke(rgb: np.ndarray, st: dict) -> np.ndarray:
    """Xoá vùng nét cọ trên ảnh rgb (uint8). Trả ảnh mới."""
    h, w = rgb.shape[:2]
    m = stroke_mask(rgb.shape, st)
    ys, xs = np.nonzero(m)
    if not len(ys):
        return rgb
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    bw, bh = x1 - x0, y1 - y0
    L = max(h, w)
    r = max(1.0, float(st.get("r", 0.01)) * L)

    # Nốt nhỏ: vá nhanh, giữ texture
    if (max(bw, bh) <= L * 0.03 or not available()):
        pad = int(r * 6) + 4
        cx0, cy0, cx1, cy1 = max(0, x0 - pad), max(0, y0 - pad), min(w, x1 + pad), min(h, y1 + pad)
        out = rgb.copy()
        out[cy0:cy1, cx0:cx1] = SK.heal(rgb[cy0:cy1, cx0:cx1], m[cy0:cy1, cx0:cx1], max(1.0, r * 0.25))
        return out

    # Vùng lớn: LaMa trên vùng cắt vuông có đủ ngữ cảnh xung quanh.
    # Biên vừa đủ (1.5x) để LaMa làm việc ở độ phân giải cao nhất có thể.
    side = int(max(bw, bh) * 1.5 + 4 * r + 32)
    side = min(side, max(h, w))
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    sx0 = int(np.clip(cx - side // 2, 0, max(0, w - side)))
    sy0 = int(np.clip(cy - side // 2, 0, max(0, h - side)))
    sx1, sy1 = min(w, sx0 + side), min(h, sy0 + side)
    crop, cm = rgb[sy0:sy1, sx0:sx1], m[sy0:sy1, sx0:sx1]
    filled = _lama(crop, cm).astype(np.float32)

    # Ảnh lớn: kết quả LaMa (512px) bị phóng to -> thêm hạt (grain) cùng độ nhiễu với ảnh gốc
    scale = max(crop.shape[:2]) / SIZE
    if scale > 1.3:
        cf = crop.astype(np.float32)
        hp = cf - fblur(cf, (0, 0), 1.2)
        known = cm < 10
        sd = float(np.std(hp[known])) if known.any() else 0.0
        sd *= 1 - 1 / scale  # phần chi tiết đã mất khi phóng to
        if sd > 0.2:
            rng = np.random.default_rng(len(st.get("p") or []))
            n = rng.normal(0, sd, cf.shape[:2]).astype(np.float32)
            n = fblur(n, (0, 0), 0.6) * 1.6
            filled += n[..., None]

    g = max(1, int(r * 0.3))
    feather = fblur(cv2.dilate(cm, np.ones((2 * g + 1,) * 2, np.uint8)).astype(np.float32) / 255.0,
                               (0, 0), max(0.8, g * 0.6))[..., None]
    feather = np.clip(feather * 1.4, 0, 1)
    out = rgb.copy()
    out[sy0:sy1, sx0:sx1] = np.clip(crop * (1 - feather) + filled * feather + 0.5, 0, 255).astype(np.uint8)
    return out


def apply_mask_strokes(alpha: np.ndarray, fg: np.ndarray, base: np.ndarray, strokes: list[dict]):
    """Cọ tinh chỉnh vùng tách nền: 'keep' thêm vào chủ thể, 'erase' trả về nền. Theo thứ tự vẽ."""
    if not strokes:
        return alpha, fg
    alpha = alpha.copy()
    fg = fg.copy()
    for st in strokes:
        m = stroke_mask(alpha.shape, st, soft=True)
        if st.get("m") == "keep":
            alpha = np.maximum(alpha, m)
            fg = fg * (1 - m[..., None]) + base * m[..., None]
        else:
            alpha = alpha * (1 - m)
    return alpha, fg
