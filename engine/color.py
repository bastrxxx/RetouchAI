"""Chỉnh màu chuyên sâu kiểu Lightroom.

Thứ tự xử lý (giống Camera Raw):
  Cân bằng trắng + phơi sáng (tuyến tính) -> tông (vùng sáng/tối, trắng/đen, tương phản)
  -> Texture / Clarity / Dehaze -> Đường cong (RGB, R, G, B) -> Pha trộn màu HSL (8 dải)
  -> Color Grading (bóng tối / trung tính / vùng sáng / toàn cục) -> Vibrance / Saturation
  -> Chi tiết (khử nhiễu, làm nét) -> Hiệu ứng (vignette, hạt film)

Thang giá trị như Lightroom: -100..100 (exposure -5..5 stop). Mọi bán kính tính theo cạnh dài
của ảnh nên preview 1600px và ảnh gốc 24MP cho kết quả giống nhau.
"""
from __future__ import annotations

import cv2
import numpy as np

from .util import fblur

BANDS = ("red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta")
BAND_HUE = np.array([0, 30, 60, 120, 180, 240, 280, 320], np.float32)  # độ

SCALAR_KEYS = (
    "temperature", "tint", "exposure", "contrast", "highlights", "shadows", "whites", "blacks",
    "texture_amt", "clarity", "dehaze", "vibrance", "saturation",
    *[f"{p}_{b}" for p in ("hue", "sat", "lum") for b in BANDS],
    *[f"cg_{z}_{c}" for z in ("shadow", "mid", "high", "global") for c in ("hue", "sat", "lum")],
    "cg_balance",
    "sharpen", "noise", "color_noise",
    "vignette", "grain",
)
# Giá trị mặc định khác 0
NONZERO = {"cg_blend": 50, "sharpen_radius": 1.0, "vignette_mid": 50, "vignette_feather": 50, "grain_size": 25}
CURVE_ID = [[0, 0], [255, 255]]
DEFAULTS = {**{k: 0 for k in SCALAR_KEYS}, **NONZERO,
            "curve": {"rgb": CURVE_ID, "r": CURVE_ID, "g": CURVE_ID, "b": CURVE_ID}}


def _curve_active(c) -> bool:
    if not isinstance(c, dict):
        return False
    return any(len(v or []) > 2 or [list(map(float, p)) for p in (v or CURVE_ID)] != [[0, 0], [255, 255]]
               for v in c.values())


def is_identity(s: dict) -> bool:
    return all(abs(float(s.get(k, 0) or 0)) < 1e-6 for k in SCALAR_KEYS) and not _curve_active(s.get("curve"))


# ------------------------------------------------------------------ tiện ích
def _smooth(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0), 0, 1)
    return t * t * (3 - 2 * t)


def _luma(x):
    return 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]


def _guided(I, p, r, eps):
    k = (2 * r + 1, 2 * r + 1)
    mean = lambda a: cv2.boxFilter(a, -1, k, borderType=cv2.BORDER_REFLECT)
    mI, mp = mean(I), mean(p)
    a = (mean(I * p) - mI * mp) / (mean(I * I) - mI * mI + eps)
    b = mp - a * mI
    return mean(a) * I + mean(b)


def _with_luma(x, Y, Y2):
    """Đổi độ sáng mà giữ màu: nhân RGB theo tỉ lệ Y2/Y (pha thêm cộng ở vùng rất tối)."""
    ratio = (Y2 + 1e-4) / (Y + 1e-4)
    add = (Y2 - Y)[..., None]
    w = _smooth(0.02, 0.12, Y)[..., None]
    return x * (w * ratio[..., None] + (1 - w)) + add * (1 - w)


def curve_lut(points) -> np.ndarray:
    """Đường cong qua các điểm (0..255) -> LUT 1024 mẫu, nội suy cubic đơn điệu (Fritsch–Carlson)."""
    p = sorted(((float(a), float(b)) for a, b in (points or CURVE_ID)), key=lambda t: t[0])
    xs = np.array([a for a, _ in p], np.float64) / 255
    ys = np.array([b for _, b in p], np.float64) / 255
    xs, idx = np.unique(xs, return_index=True)
    ys = ys[idx]
    t = np.linspace(0, 1, 1024)
    if len(xs) < 2:
        return np.clip(np.full_like(t, ys[0] if len(ys) else 0), 0, 1).astype(np.float32)
    d = np.diff(ys) / np.diff(xs)
    m = np.zeros_like(ys)
    m[1:-1] = np.where(d[:-1] * d[1:] > 0, 2 / (1 / np.where(d[:-1] == 0, 1e-9, d[:-1]) + 1 / np.where(d[1:] == 0, 1e-9, d[1:])), 0)
    m[0], m[-1] = d[0], d[-1]
    tc = np.clip(t, xs[0], xs[-1])
    k = np.clip(np.searchsorted(xs, tc) - 1, 0, len(xs) - 2)
    h = xs[k + 1] - xs[k]
    u = (tc - xs[k]) / h
    h00, h10, h01, h11 = 2 * u**3 - 3 * u**2 + 1, u**3 - 2 * u**2 + u, -2 * u**3 + 3 * u**2, u**3 - u**2
    y = h00 * ys[k] + h10 * h * m[k] + h01 * ys[k + 1] + h11 * h * m[k + 1]
    y = np.where(t < xs[0], ys[0], np.where(t > xs[-1], ys[-1], y))
    return np.clip(y, 0, 1).astype(np.float32)


def _apply_lut(x, lut):
    return lut[np.clip((x * 1023 + 0.5).astype(np.int32), 0, 1023)]


def _hue_rgb(hue_deg):
    """Màu thuần (bão hoà 1) của một góc hue, trừ đi xám trung bình -> vector dịch màu."""
    c = cv2.cvtColor(np.array([[[hue_deg, 1.0, 1.0]]], np.float32), cv2.COLOR_HSV2RGB)[0, 0]
    return c - c.mean()


# ------------------------------------------------------------------ các bước
def _tone(x, g):
    if g("highlights") or g("shadows"):
        Y = _luma(x)
        sig = max(x.shape[:2]) / 120
        Yb = fblur(Y, (0, 0), sig)
        hm = _smooth(0.45, 1.0, Yb)[..., None]
        sm = (1 - _smooth(0.0, 0.55, Yb))[..., None]
        x = x + hm * (g("highlights") / 100) * 0.35 * np.where(g("highlights") < 0, x, 1 - x)
        x = x + sm * (g("shadows") / 100) * 0.45 * np.where(g("shadows") > 0, 1 - x, x)
    w, b = g("whites") / 100, g("blacks") / 100
    if w or b:
        lo, hi = -0.12 * b, 1 - 0.18 * w
        x = (x - lo) / max(1e-3, hi - lo)
    c = g("contrast") / 100
    if c:
        x = np.clip(x, 0, 1)
        if c > 0:
            sx = x * x * (3 - 2 * x)
            x = x + (sx - x) * c * 1.2
        else:
            x = 0.5 + (x - 0.5) * (1 + c * 0.6)
    return x


def _presence(x, g):
    L = max(x.shape[:2])
    tex, cla, dh = g("texture_amt") / 100, g("clarity") / 100, g("dehaze") / 100
    if dh:
        # Dehaze theo dark channel prior (He et al.) ở độ phân giải thấp cho nhanh
        s = min(1.0, 512 / L)
        small = cv2.resize(x, None, fx=s, fy=s, interpolation=cv2.INTER_AREA) if s < 1 else x
        k = max(3, int(max(small.shape[:2]) / 40)) | 1
        dark = cv2.erode(small.min(axis=2), np.ones((k, k), np.uint8))
        A = np.percentile(small.reshape(-1, 3)[dark.reshape(-1) >= np.percentile(dark, 99.5)], 90, axis=0).astype(np.float32)
        A = np.full(3, np.clip(float(A.mean()), 0.5, 1.0), np.float32)  # sương mù trung tính, không ám màu
        t = 1 - 0.9 * fblur(dark, (0, 0), k) / max(1e-3, float(A.max()))
        t = cv2.resize(t, (x.shape[1], x.shape[0]), interpolation=cv2.INTER_LINEAR)[..., None]
        if dh > 0:
            tt = 1 - dh * (1 - t)
            x = (x - A) / np.maximum(tt, 0.15) + A
        else:
            x = x * (1 + dh * 0.6) - A * dh * 0.6
        x = np.clip(x, 0, 1)
    if tex or cla:
        Y = _luma(np.clip(x, 0, 1)).astype(np.float32)
        Y2 = Y.copy()
        if cla:
            r = max(4, int(L / 60))
            base = _guided(Y, Y, r, 0.02)  # nền giữ cạnh -> không viền quầng
            mid = 4 * Y * (1 - Y)
            Y2 = Y2 + (Y - base) * cla * 1.6 * mid
        if tex:
            sig = max(0.8, L / 900)
            detail = Y - fblur(Y, (0, 0), sig)
            # chỉ tác động chi tiết vừa và nhỏ, giảm ở cạnh mạnh
            edge = np.abs(fblur(Y, (0, 0), sig * 3) - fblur(Y, (0, 0), sig * 6))
            w = 1 / (1 + edge * 25)
            Y2 = Y2 + detail * tex * (1.6 if tex > 0 else 0.95) * w
        x = _with_luma(x, Y, np.clip(Y2, 0, 1))
    return x


def _curves(x, c):
    if not _curve_active(c):
        return x
    x = np.clip(x, 0, 1)
    rgb = curve_lut(c.get("rgb"))
    out = _apply_lut(x, rgb)
    for i, ch in enumerate(("r", "g", "b")):
        pts = c.get(ch)
        if pts and [list(map(float, p)) for p in pts] != [[0, 0], [255, 255]]:
            out[..., i] = _apply_lut(out[..., i], curve_lut(pts))
    return out


def _hsl(x, g):
    vals = np.array([[g(f"{p}_{b}") / 100 for b in BANDS] for p in ("hue", "sat", "lum")], np.float32)
    if not vals.any():
        return x
    x = np.clip(x, 0, 1)
    hsv = cv2.cvtColor(x, cv2.COLOR_RGB2HSV)  # H 0..360, S, V 0..1
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    xp = np.concatenate([BAND_HUE - 360, BAND_HUE, BAND_HUE + 360])

    def band(v):
        return np.interp(H, xp, np.tile(v, 3)).astype(np.float32)

    w = _smooth(0.0, 0.18, S)  # màu xám gần như không bị ảnh hưởng
    if vals[0].any():
        H2 = H + band(vals[0] * np.array([20, 25, 30, 40, 40, 40, 30, 25], np.float32)) * w
        hsv[..., 0] = np.mod(H2, 360)
    if vals[1].any():
        k = band(vals[1])
        hsv[..., 1] = np.clip(S * (1 + k * np.where(k > 0, 0.9, 1.0)), 0, 1)
    out = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
    if vals[2].any():
        k = band(vals[2]) * w
        Y = _luma(out)
        Y2 = np.clip(Y * (1 + k * 0.55), 0, 1)
        out = _with_luma(out, Y, Y2)
    return out


def _grading(x, g):
    zones = ("shadow", "mid", "high", "global")
    if not any(g(f"cg_{z}_sat") or g(f"cg_{z}_lum") for z in zones):
        return x
    x = np.clip(x, 0, 1)
    Y = _luma(x)
    blend = max(0.05, g("cg_blend") / 100)
    bal = g("cg_balance") / 100
    piv = 0.5 - 0.3 * bal
    w = 0.15 + 0.6 * blend
    sh = 1 - _smooth(piv - w, piv + w * 0.4, Y)
    hi = _smooth(piv - w * 0.4, piv + w, Y)
    mid = np.clip(1 - sh - hi, 0, 1)
    masks = {"shadow": sh, "mid": mid, "high": hi, "global": np.ones_like(Y)}
    out = x.copy()
    for z in zones:
        sat, lum = g(f"cg_{z}_sat") / 100, g(f"cg_{z}_lum") / 100
        m = masks[z][..., None]
        if sat:
            out = out + _hue_rgb(g(f"cg_{z}_hue")) * (sat * 0.35) * m
        if lum:
            out = out + lum * 0.25 * m * np.where(lum > 0, 1 - out, out)
    return out


def _vib_sat(x, g):
    v, sa = g("vibrance") / 100, g("saturation") / 100
    if not (v or sa):
        return x
    x = np.clip(x, 0, 1)
    Y = _luma(x)[..., None]
    mx, mn = x.max(axis=2, keepdims=True), x.min(axis=2, keepdims=True)
    cur = mx - mn
    skin = ((x[..., :1] > x[..., 1:2]) & (x[..., 1:2] > x[..., 2:3])).astype(np.float32) * 0.5
    k = 1 + sa + v * (1 - cur) * (1 - skin)
    return Y + (x - Y) * k


def _detail(x, g):
    L = max(x.shape[:2])
    scale = L / 1600
    nr, cn, sh = g("noise") / 100, g("color_noise") / 100, g("sharpen") / 150
    if not (nr or cn or sh):
        return x
    x = np.clip(x, 0, 1).astype(np.float32)
    if cn:
        lab = cv2.cvtColor(x, cv2.COLOR_RGB2LAB)
        sig = max(0.5, (1 + 4 * cn) * scale)
        for c in (1, 2):
            lab[..., c] = fblur(lab[..., c], (0, 0), sig)
        x = cv2.cvtColor(lab, cv2.COLOR_LAB2RGB)
    if nr:
        Y = _luma(x)
        r = max(1, int(round((1 + 2 * nr) * scale)))
        Y2 = _guided(Y, Y, r, (0.004 + 0.02 * nr) ** 2)
        x = _with_luma(x, Y, Y + (Y2 - Y) * min(1.0, nr * 1.3))
    if sh:
        Y = _luma(x)
        rad = max(0.5, float(g("sharpen_radius") or 1.0)) * scale
        detail = Y - fblur(Y, (0, 0), rad)
        # bỏ qua nhiễu nhỏ (threshold) để không làm sần da
        detail = np.sign(detail) * np.maximum(np.abs(detail) - 0.004, 0)
        x = _with_luma(x, Y, np.clip(Y + detail * sh * 2.2, 0, 1))
    return x


def _effects(x, g, seed=7):
    h, w = x.shape[:2]
    v, gr = g("vignette") / 100, g("grain") / 100
    if v:
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        nx, ny = (xx - w / 2) / (w / 2), (yy - h / 2) / (h / 2)
        d = np.sqrt(nx * nx + ny * ny) / np.sqrt(2)
        mid = 0.15 + 0.7 * (g("vignette_mid") / 100)
        fe = 0.05 + 0.6 * (g("vignette_feather") / 100)
        m = _smooth(mid - fe * 0.5, mid + fe * 0.5 + 0.2, d)[..., None]
        if v < 0:
            x = x * (1 + v * 0.85 * m)
        else:
            x = x + (1 - x) * v * 0.85 * m
    if gr:
        L = max(h, w)
        size = 0.5 + 2.5 * (g("grain_size") / 100)
        cell = max(1.0, size * L / 1600)
        sw, shh = max(8, int(w / cell)), max(8, int(h / cell))
        rng = np.random.default_rng(seed)
        n = rng.normal(0, 1, (shh, sw)).astype(np.float32)
        n = cv2.resize(n, (w, h), interpolation=cv2.INTER_CUBIC)
        Y = _luma(np.clip(x, 0, 1))
        amp = gr * 0.09 * (0.4 + 4 * Y * (1 - Y))
        x = x + (n * amp)[..., None]
    return x


def _getter(s):
    return lambda k: float(s.get(k) if s.get(k) is not None else NONZERO.get(k, 0))


def finish(img: np.ndarray, s: dict) -> np.ndarray:
    """Chi tiết + hiệu ứng: áp lên ảnh CUỐI (sau khi ghép nền) để vignette/hạt phủ cả nền mới."""
    g = _getter(s)
    if not any(g(k) for k in ("sharpen", "noise", "color_noise", "vignette", "grain")):
        return img
    x = _detail(np.clip(img, 0, 1).astype(np.float32), g)
    return np.clip(_effects(x, g), 0, 1).astype(np.float32)


def apply(img: np.ndarray, s: dict, with_finish: bool = True) -> np.ndarray:
    """img float32 RGB 0..1 -> float32 RGB 0..1."""
    if img.ndim != 3 or is_identity(s):
        return img
    g = _getter(s)
    x = np.clip(img, 0, 1).astype(np.float32)

    # Cân bằng trắng + phơi sáng trong không gian tuyến tính
    if g("temperature") or g("tint") or g("exposure"):
        lin = x ** 2.2
        t, ti = g("temperature") / 100, g("tint") / 100
        gains = np.array([1 + 0.25 * t, 1 - 0.20 * ti, 1 - 0.25 * t], np.float32)
        lin = lin * gains * (2.0 ** g("exposure"))
        x = np.clip(lin, 0, None) ** (1 / 2.2)

    x = _tone(x, g)
    x = _presence(x, g)
    x = _curves(x, s.get("curve"))
    x = _hsl(x, g)
    x = _grading(x, g)
    x = _vib_sat(x, g)
    x = np.clip(x, 0, 1).astype(np.float32)
    return finish(x, s) if with_finish else x
