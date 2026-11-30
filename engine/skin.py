"""Retouch da: mask vùng da, xoá mụn, frequency separation giữ texture, đều màu, sáng da."""
from __future__ import annotations

import cv2
import numpy as np

from .util import fblur

from . import face as F


def _fill(mask, pts, val):
    cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], val, lineType=cv2.LINE_AA)


def _ellipse_dist(shape, c, ax_x, ax_y):
    h, w = shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    return np.sqrt(((xx - c[0]) / max(1.0, ax_x)) ** 2 + ((yy - c[1]) / max(1.0, ax_y)) ** 2)


def is_grayscale(rgb: np.ndarray) -> bool:
    small = rgb[::8, ::8].astype(np.int16)
    return float(np.abs(small - small.mean(axis=2, keepdims=True)).mean()) < 3.0


def feature_holes(shape, faces, scale=1.0) -> np.ndarray:
    """Mắt, lông mày, môi, lỗ mũi (mềm) – những chỗ không được làm như da."""
    h, w = shape[:2]
    holes = np.zeros((h, w), np.uint8)
    for f in faces:
        p = f.pts * scale
        fw = f.width * scale
        for idx in (F.LEFT_EYE, F.RIGHT_EYE, F.LEFT_BROW, F.RIGHT_BROW, F.LIPS, *F.NOSTRILS):
            _fill(holes, p[idx], 255)
        g = max(1, int(fw * 0.015))
        holes = cv2.dilate(holes, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1,) * 2))
    fw = max((f.width * scale for f in faces), default=100)
    return fblur(holes.astype(np.float32) / 255.0, (0, 0), max(1.0, fw * 0.012))


def skin_mask(rgb: np.ndarray, faces: list[F.Face], work_side: int = 768) -> np.ndarray:
    """Mask da mềm (float32 0..1) cho CẢ ảnh: mặt tới chân tóc, tai, cổ.

    1. Học màu da từ vùng má/trán/mũi của chính khuôn mặt (Lab, Mahalanobis trên a-b + độ sáng).
    2. Giới hạn trong vùng đầu + cổ quanh mỗi khuôn mặt (để không ăn sang tường/đồ gỗ cùng màu).
    3. Guided filter theo ảnh -> viền mask bám đúng chân tóc/hàm, không có vạch cứng.
    4. Trừ mắt, mày, môi, lỗ mũi.
    """
    h, w = rgb.shape[:2]
    if not faces:
        return np.zeros((h, w), np.float32)
    s = min(1.0, work_side / max(h, w))
    sw, sh = max(1, int(w * s)), max(1, int(h * s))
    small = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA) if s < 1 else rgb
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    gray = is_grayscale(small)
    holes = feature_holes((sh, sw), faces, s)

    prob = np.zeros((sh, sw), np.float32)
    for f in faces:
        p = f.pts * s
        oval = p[F.FACE_OVAL]
        fw = float(oval[:, 0].max() - oval[:, 0].min())
        fh = float(oval[:, 1].max() - oval[:, 1].min())
        c = oval.mean(axis=0)
        # vùng lấy mẫu màu: oval thu nhỏ, trừ các bộ phận
        seed = np.zeros((sh, sw), np.uint8)
        _fill(seed, c + (oval - c) * 0.78, 255)
        sel = (seed > 0) & (holes < 0.05)
        px = lab[sel]
        if len(px) < 30:
            continue
        L, AB = px[:, 0], px[:, 1:]
        # bỏ 10% điểm lệch nhất (râu, tóc mái, bóng) rồi tính lại thống kê
        med = np.median(AB, axis=0)
        d0 = np.linalg.norm(AB - med, axis=1)
        keep = d0 <= np.percentile(d0, 90)
        AB, L = AB[keep], L[keep]
        mu = AB.mean(axis=0)
        cov = np.cov(AB.T) + np.eye(2) * 4.0
        inv = np.linalg.inv(cov)
        mL, sL = float(np.median(L)), float(L.std()) + 6.0

        # vị trí: đầu (tới chân tóc, hai tai) + cổ / ngực trên
        chin = p[F.CHIN]
        head = _ellipse_dist((sh, sw), c - np.array([0, 0.12 * fh]), 0.72 * fw, 0.80 * fh)
        neck = _ellipse_dist((sh, sw), chin + np.array([0, 0.55 * fh]), 0.62 * fw, 0.75 * fh)
        d = lab[..., 1:] - mu
        d2 = np.einsum("...i,ij,...j->...", d, inv, d)
        p_col = np.ones_like(d2) if gray else np.exp(-0.5 * d2 / 2.6 ** 2)
        # cho phép vùng tối hơn nhiều (cổ, bóng cằm), ít hơn với vùng sáng chói
        dl = (lab[..., 0] - mL) / sL
        p_l = np.exp(-0.5 * np.where(dl < 0, dl / 2.4, dl / 2.4) ** 2)
        if gray:  # ảnh đen trắng: chỉ dựa vào độ sáng + vị trí
            p_l = np.exp(-0.5 * (dl / 1.2) ** 2)
            p_l = p_l * np.clip(1.15 - np.minimum(head, neck), 0, 1)

        prior = np.clip(1.25 - np.minimum(head, neck) * 0.75, 0, 1) ** 2
        core = np.zeros((sh, sw), np.uint8)
        _fill(core, c + (oval - c) * 0.9, 255)
        core = core.astype(np.float32) / 255.0
        p_face = np.maximum(p_col * p_l, core * np.minimum(1.0, p_col * p_l * 4)) * prior
        prob = np.maximum(prob, p_face)

    # bám cạnh ảnh
    fw_s = max(f.width * s for f in faces)
    g = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    r = max(2, int(fw_s * 0.02))
    prob = guided_filter(g, prob, r, 1e-3)
    prob = np.clip((prob - 0.15) / 0.6, 0, 1)
    prob = fblur(prob, (0, 0), max(0.8, fw_s * 0.006))
    prob = prob * (1 - holes)
    if s < 1:
        prob = cv2.resize(prob, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(prob, 0, 1).astype(np.float32)


def guided_filter(I: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
    """Guided filter (He et al.) – làm mịn giữ cạnh. I, p: float32."""
    k = (2 * r + 1, 2 * r + 1)
    mean = lambda x: cv2.boxFilter(x, -1, k, borderType=cv2.BORDER_REFLECT)
    mI, mp = mean(I), mean(p)
    cov = mean(I * p) - mI * mp
    var = mean(I * I) - mI * mI
    a = cov / (var + eps)
    b = mp - a * mI
    return mean(a) * I + mean(b)


def _hull(mask, pts, val=255):
    cv2.fillConvexPoly(mask, cv2.convexHull(np.round(pts).astype(np.int32)), val, lineType=cv2.LINE_AA)


def protect_mask(shape, faces: list[F.Face]) -> np.ndarray:
    """Vùng KHÔNG được coi là mụn: mắt + mí + bọng mắt + lông mày, môi + khoé môi, cánh mũi,
    lỗ mũi và mép mặt. uint8 0/255."""
    h, w = shape[:2]
    m = np.zeros((h, w), np.uint8)
    for f in faces:
        p = f.pts
        fw = f.width
        for eye, brow in ((F.LEFT_EYE, F.LEFT_BROW), (F.RIGHT_EYE, F.RIGHT_BROW)):
            e = p[eye]
            ew = float(e[:, 0].max() - e[:, 0].min())
            c = e.mean(axis=0)
            # mắt nới rộng sang hai bên (khoé mắt, nếp chân chim) + xuống dưới (mí dưới, bọng mắt)
            wide = c + (e - c) * np.array([1.35, 1.0])
            below = e[e[:, 1] >= c[1]] + np.array([0, 0.38 * ew])
            _hull(m, np.vstack([wide, below, p[brow]]))
        lips = p[F.LIPS]
        lw = float(lips[:, 0].max() - lips[:, 0].min())
        lc = lips.mean(axis=0)
        _hull(m, lc + (lips - lc) * np.array([1.18, 1.35]))
        # lỗ mũi + vùng bóng dưới chóp mũi (nhân trung trên)
        _hull(m, np.vstack([p[F.NOSTRILS[0]], p[F.NOSTRILS[1]], p[[2, 94, 19, 164, 97, 326]]]))
        for i in F.NOSE_WINGS:
            cv2.circle(m, tuple(np.round(p[i]).astype(int)), int(fw * 0.055), 255, -1)
        g = max(1, int(fw * 0.02))
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1,) * 2))
        # mép mặt (đường viền hàm, chân tóc)
        edge = np.zeros_like(m)
        _fill(edge, p[F.FACE_OVAL], 255)
        k = max(3, int(fw * 0.035)) | 1
        edge = cv2.subtract(edge, cv2.erode(edge, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))))
        m = cv2.bitwise_or(m, edge)
    return m


def detect_blemishes(rgb: np.ndarray, mask: np.ndarray, faces: list[F.Face], strength: float) -> np.ndarray:
    """Tìm mụn/nốt: đốm TRÒN nhỏ tối hơn hoặc đỏ hơn vùng da xung quanh.
    Loại các nét dài (nếp nhăn, sợi tóc, rãnh mũi má) bằng tỉ lệ dài/rộng và độ đầy."""
    fw = float(np.median([f.width for f in faces]))
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    L, A = lab[..., 0], lab[..., 1]
    s = max(1.0, fw * 0.007)            # bán kính mụn điển hình
    # Difference of Gaussians: dương ở nơi tối/đỏ hơn vùng quanh
    dark = fblur(L, (0, 0), s * 3) - fblur(L, (0, 0), s * 0.6)
    red = fblur(A, (0, 0), s * 0.6) - fblur(A, (0, 0), s * 3)
    thr = 13 - 7 * strength
    cand = ((dark > thr) | ((red > thr * 0.45) & (dark > thr * 0.25))).astype(np.uint8)

    allowed = (mask > 0.6) & (protect_mask(rgb.shape, faces) == 0)
    cand &= allowed.astype(np.uint8)

    n, lbl, st, _ = cv2.connectedComponentsWithStats(cand, 8)
    if n <= 1:
        return np.zeros(rgb.shape[:2], np.uint8)
    area = st[:, cv2.CC_STAT_AREA].astype(np.float32)
    bw = st[:, cv2.CC_STAT_WIDTH].astype(np.float32)
    bh = st[:, cv2.CC_STAT_HEIGHT].astype(np.float32)
    aspect = np.maximum(bw, bh) / np.maximum(1, np.minimum(bw, bh))
    fill = area / np.maximum(1, bw * bh)
    min_a = max(3.0, (s * 0.5) ** 2 * np.pi)
    max_a = (fw * (0.018 + 0.012 * strength)) ** 2
    keep = (area >= min_a) & (area <= max_a) & (aspect <= 2.0) & (fill >= 0.42)
    keep[0] = False
    # đốm phải nằm trọn trong vùng da (không chạm tóc, mắt, mép mặt)
    if keep.any():
        ring_ok = cv2.erode(allowed.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(s * 2) | 1,) * 2))
        inside = np.bincount(lbl.ravel(), weights=ring_ok.ravel(), minlength=n)
        keep &= inside >= area * 0.7
    return (keep[lbl] * 255).astype(np.uint8)


def heal(rgb: np.ndarray, spots: np.ndarray, radius: float) -> np.ndarray:
    """Vá đốm: nội suy lớp màu nền (TELEA) rồi trả lại texture da lấy từ vùng lân cận,
    để chỗ vá không bị bệt như nhựa."""
    if not spots.any():
        return rgb
    d = max(1, int(radius))
    m = cv2.dilate(spots, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * d + 1,) * 2))
    I = rgb.astype(np.float32)
    sig = max(0.8, radius * 0.6)
    low = fblur(I, (0, 0), sig)
    detail = I - low
    low_u8 = np.clip(low + 0.5, 0, 255).astype(np.uint8)
    # lớp màu nền đã mờ -> vá ở độ phân giải thấp cho nhanh (ảnh 20MP: 5s -> <0.5s)
    k = max(1.0, d / 2.0)
    if k > 1.2:
        hh, ww = m.shape
        sw, sh = max(8, int(ww / k)), max(8, int(hh / k))
        lo = cv2.resize(low_u8, (sw, sh), interpolation=cv2.INTER_AREA)
        mm = (cv2.resize(m, (sw, sh), interpolation=cv2.INTER_AREA) > 0).astype(np.uint8) * 255
        fs = cv2.inpaint(lo, mm, max(3, int(d * 2 / k)), cv2.INPAINT_TELEA)
        filled = cv2.resize(fs, (ww, hh), interpolation=cv2.INTER_CUBIC).astype(np.float32)
        filled = np.where((m > 0)[..., None], filled, low)
    else:
        filled = cv2.inpaint(low_u8, m, max(3, d * 2), cv2.INPAINT_TELEA).astype(np.float32)
    # texture: mượn từ vùng cách đó ~3 bán kính (trung bình 2 hướng để không lộ lặp)
    o = max(2, d * 3)
    tex = 0.5 * (np.roll(detail, o, axis=1) + np.roll(detail, -o, axis=0))
    out = filled + tex
    soft = fblur(m.astype(np.float32) / 255.0, (0, 0), max(0.6, d * 0.5))[..., None]
    soft = np.clip(soft * 1.6, 0, 1)
    res = I * (1 - soft) + out * soft
    return np.clip(res + 0.5, 0, 255).astype(np.uint8)


def remove_blemishes(rgb: np.ndarray, mask: np.ndarray, faces: list[F.Face], strength: float) -> np.ndarray:
    if strength <= 0 or not faces:
        return rgb
    fw = float(np.median([f.width for f in faces]))
    spots = detect_blemishes(rgb, mask, faces, strength)
    return heal(rgb, spots, fw * 0.006)


def retouch(rgb: np.ndarray, faces: list[F.Face], smooth=0.6, texture=0.6, blemish=0.5,
            even_tone=0.3, brighten=0.0, mask: np.ndarray | None = None) -> np.ndarray:
    """Pipeline retouch da. Các tham số 0..1. Trả về uint8 RGB."""
    if not faces or (smooth <= 0 and blemish <= 0 and even_tone <= 0 and brighten <= 0):
        return rgb
    fw = float(np.median([f.width for f in faces]))
    if mask is None:
        mask = skin_mask(rgb, faces)

    img = remove_blemishes(rgb, mask, faces, blemish)
    I = img.astype(np.float32) / 255.0

    out = I
    if smooth > 0:
        # Frequency separation 3 lớp:
        #   nền (màu, khối)  | tần số giữa (mảng sần, lỗ chân lông to, vết không đều) | hạt da mịn
        # Làm mịn = bỏ tần số giữa; "Giữ texture" = giữ lại hạt da mịn để không bị bệt như nhựa.
        r = max(2, int(fw * 0.035))
        base = guided_filter(I, I, r, eps=(0.015 + 0.05 * smooth) ** 2)
        fine_sig = max(0.6, fw * 0.0028)
        fine = I - fblur(I, (0, 0), fine_sig)
        smoothed = base + fine * (0.25 + 0.75 * texture)
        out = I + (smoothed - I) * (mask[..., None] * min(1.0, smooth * 1.15))

    if even_tone > 0:
        # Làm đều màu: kéo kênh a,b về màu trung bình cục bộ lớn của vùng da
        lab = cv2.cvtColor(np.clip(out, 0, 1), cv2.COLOR_RGB2LAB)
        sig = fw * 0.08
        wsum = fblur(mask, (0, 0), sig) + 1e-4
        for c in (1, 2):
            local = fblur(lab[..., c] * mask, (0, 0), sig) / wsum
            lab[..., c] += (local - lab[..., c]) * mask * even_tone * 0.7
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    if brighten > 0:
        lab = cv2.cvtColor(np.clip(out, 0, 1), cv2.COLOR_RGB2LAB)
        L = lab[..., 0] / 100.0
        # nâng nhẹ, nhiều ở vùng trung tính/tối, gần như không đụng vùng đã sáng (tránh bệt)
        lift = 0.11 * brighten * (1 - L) ** 1.3 * np.clip(L * 4, 0, 1)
        lab[..., 0] = np.clip((L + lift * mask) * 100, 0, 100)
        out = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)

    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)
