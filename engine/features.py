"""Chi tiết chân dung: quầng thâm/bọng mắt, sáng mắt, trắng răng, son môi, da hồng hào."""
from __future__ import annotations

import cv2
import numpy as np

from .util import fblur

from . import face as F

INNER_MOUTH = [78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
LOWER_LID_R = [33, 7, 163, 144, 145, 153, 154, 155, 133]
LOWER_LID_L = [263, 249, 390, 373, 374, 380, 381, 382, 362]
CHEEKS = (50, 280)  # giữa gò má trái / phải


def _gray(x):
    sm = x[::8, ::8]
    return float(np.abs(sm - sm.mean(axis=2, keepdims=True)).mean()) < 0.012


def _poly_mask(shape, polys, feather):
    m = np.zeros(shape[:2], np.uint8)
    for p in polys:
        cv2.fillPoly(m, [np.round(p).astype(np.int32)], 255, lineType=cv2.LINE_AA)
    m = m.astype(np.float32) / 255
    if feather > 0:
        m = fblur(m, (0, 0), feather)
    return m


def _under_eye_polys(f: F.Face):
    polys = []
    for lid, eye in ((LOWER_LID_R, F.RIGHT_EYE), (LOWER_LID_L, F.LEFT_EYE)):
        lp = f.pts[lid]
        ew = f.pts[eye][:, 0].max() - f.pts[eye][:, 0].min()
        down = lp.copy()
        # cong xuống: giữa sâu hơn hai đầu
        n = len(lp)
        prof = np.sin(np.linspace(0, np.pi, n)) * 0.55 + 0.15
        down[:, 1] += ew * prof
        top = lp.copy()
        top[:, 1] += ew * 0.06
        polys.append(np.vstack([top, down[::-1]]))
    return polys


def apply(rgb_f: np.ndarray, faces, skin_mask, s: dict) -> np.ndarray:
    """rgb_f float32 0..1. Trả float32."""
    g = lambda k: float(s.get(k, 0) or 0)
    if not faces or not any(g(k) for k in ("dark_circles", "eye_brighten", "teeth_whiten", "lips", "rosy")):
        return rgb_f
    x = rgb_f
    lab = cv2.cvtColor(np.clip(x, 0, 1), cv2.COLOR_RGB2LAB)
    for f in faces:
        fw = f.width
        if g("dark_circles"):
            m = _poly_mask(x.shape, _under_eye_polys(f), fw * 0.025)
            # độ sáng tham chiếu = vùng má/da xung quanh (blur lớn có trọng số, loại vùng quầng)
            wgt = np.clip(skin_mask - m, 0, 1)
            sig = fw * 0.07
            den = fblur(wgt, (0, 0), sig) + 1e-4
            for c, k in ((0, 1.0), (1, 0.6), (2, 0.6)):
                ref = fblur(lab[..., c] * wgt, (0, 0), sig) / den
                diff = ref - lab[..., c]
                if c == 0:
                    diff = np.maximum(diff, 0)  # chỉ làm sáng
                lab[..., c] += diff * m * g("dark_circles") * k

        if g("eye_brighten"):
            m = _poly_mask(x.shape, [f.pts[F.LEFT_EYE], f.pts[F.RIGHT_EYE]], fw * 0.004)
            L = lab[..., 0]
            blur = fblur(L, (0, 0), fw * 0.01)
            sharp = L + (L - blur) * 0.8 * g("eye_brighten")
            lab[..., 0] = L + (np.clip(sharp * (1 + 0.12 * g("eye_brighten")), 0, 100) - L) * m

        if g("teeth_whiten"):
            m = _poly_mask(x.shape, [f.pts[INNER_MOUTH]], fw * 0.003)
            L, b = lab[..., 0], lab[..., 2]
            teeth = _smooth_step(35, 55, L) * (np.abs(lab[..., 1]) < 25)
            tm = m * teeth * g("teeth_whiten")
            lab[..., 2] = b - np.maximum(b, 0) * 0.85 * tm
            lab[..., 0] = np.minimum(L + 10 * tm, 98)

        if g("lips"):
            outer = _poly_mask(x.shape, [f.pts[F.LIPS]], fw * 0.006)
            inner = _poly_mask(x.shape, [f.pts[INNER_MOUTH]], fw * 0.004)
            m = np.clip(outer - inner, 0, 1) * g("lips")
            lab[..., 1] += (np.maximum(lab[..., 1], 0) * 0.45 + 4) * m
            lab[..., 0] -= 3 * m

    if g("rosy") and not _gray(x):
        # má hồng: đậm ở gò má, nhạt dần; cả vùng da chỉ ấm lên rất nhẹ
        blush = np.zeros(x.shape[:2], np.float32)
        for f in faces:
            fw = f.width
            for i in CHEEKS:
                cx, cy = f.pts[i]
                cv2.circle(blush, (int(cx), int(cy)), max(2, int(fw * 0.13)), 1.0, -1, cv2.LINE_AA)
            blush = fblur(blush, (0, 0), max(1.0, fw * 0.09))
        blush = np.clip(blush * 1.4, 0, 1) * skin_mask
        r = g("rosy")
        lab[..., 1] += (blush * 7.0 + skin_mask * 1.2) * r
        lab[..., 2] -= blush * 1.2 * r
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB), 0, 1)


def _smooth_step(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)
