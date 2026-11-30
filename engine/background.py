"""Tách nền: BiRefNet Matting (MIT, ONNX) -> closed-form matting từng sợi tóc -> Blur-Fusion khử màu nền."""
from __future__ import annotations

import os
import threading

import cv2
import numpy as np

from . import paths
from .util import fblur

_sessions = {}
_lock = threading.Lock()

# Mô hình riêng (ONNX từ BiRefNet, MIT): huấn luyện cho matting -> alpha mềm từng sợi tóc
OWN = {
    "birefnet-matting": ("background/BiRefNet-matting-epoch_100.onnx", 1024),
    "birefnet-hr-matting": ("background/BiRefNet_HR-matting-epoch_135.onnx", 2048),
}
MODELS = {
    "BiRefNet Matting (chân dung, tóc đẹp)": "birefnet-matting",
    "BiRefNet HR Matting 2048 (siêu nét, chậm)": "birefnet-hr-matting",
    "BiRefNet Portrait (nhanh)": "birefnet-portrait",
    "BiRefNet General (vật thể)": "birefnet-general",
}


def available(model) -> bool:
    if model in OWN:
        return paths.has(OWN[model][0])
    try:  # mô hình rembg (tự tải từ GitHub khi dùng lần đầu); bản Windows không kèm rembg
        import rembg  # noqa
        return True
    except ImportError:
        return False


def _session(name):
    with _lock:
        if name not in _sessions:
            if name in OWN:
                _sessions[name] = paths.ort_session(paths.model(OWN[name][0]))
            else:
                from rembg import new_session
                _sessions[name] = new_session(name)
        return _sessions[name]


def predict_alpha(rgb: np.ndarray, model="birefnet-matting") -> np.ndarray:
    """Alpha thô của mô hình (float32 0..1, cùng kích thước ảnh)."""
    h, w = rgb.shape[:2]
    if model in OWN and not available(model):
        model = "birefnet-portrait"
    if model in OWN:
        size = OWN[model][1]
        x = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        x = (x - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
        sess = _session(model)
        out = sess.run(None, {sess.get_inputs()[0].name: x.transpose(2, 0, 1)[None].astype(np.float32)})[-1][0, 0]
        a = 1.0 / (1.0 + np.exp(-out.astype(np.float32)))
        return np.clip(cv2.resize(a, (w, h), interpolation=cv2.INTER_CUBIC), 0, 1)
    from PIL import Image
    from rembg import remove
    mask = remove(Image.fromarray(rgb), session=_session(model), only_mask=True)
    a = np.asarray(mask, dtype=np.float32) / 255.0
    if a.shape[:2] != (h, w):
        a = cv2.resize(a, (w, h), interpolation=cv2.INTER_LINEAR)
    return a


def _guided(I, p, r, eps):
    k = (2 * r + 1, 2 * r + 1)
    mean = lambda x: cv2.boxFilter(x, -1, k, borderType=cv2.BORDER_REFLECT)
    mI, mp = mean(I), mean(p)
    a = (mean(I * p) - mI * mp) / (mean(I * I) - mI * mI + eps)
    b = mp - a * mI
    return mean(a) * I + mean(b)


def refine_alpha(rgb: np.ndarray, alpha: np.ndarray, side=2048, band_frac=0.006) -> np.ndarray:
    """Tinh chỉnh từng sợi tóc ở độ phân giải cao.

    1. Alpha của mô hình xác định dải viền (trimap).
    2. Trong dải viền, closed-form matting (Levin et al.) tính lại alpha theo màu ảnh ở ~2048px.
    3. Trộn với mô hình: nơi mô hình chắc chắn là người/nền thì giữ (không thủng, không sợi ma).
    4. Phóng về độ phân giải gốc bằng guided filter theo ảnh, rồi thu viền cứng vào ~1px.
    """
    from pymatting import estimate_alpha_cf

    h, w = alpha.shape
    s = min(1.0, side / max(h, w))
    sw, sh = max(1, int(w * s)), max(1, int(h * s))
    im = cv2.resize(rgb, (sw, sh), interpolation=cv2.INTER_AREA).astype(np.float64) / 255.0
    al = cv2.resize(alpha, (sw, sh), interpolation=cv2.INTER_AREA)
    b = max(2, int(max(sw, sh) * band_frac))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * b + 1,) * 2)
    fg = cv2.erode((al > 0.97).astype(np.uint8), k) > 0
    bg = cv2.erode((al < 0.03).astype(np.uint8), k) > 0
    unk = ~(fg | bg)
    A = al.astype(np.float32)
    if unk.any():
        ys, xs = np.nonzero(unk)
        pad = 2 * b
        y0, y1 = max(0, ys.min() - pad), min(sh, ys.max() + pad + 1)
        x0, x1 = max(0, xs.min() - pad), min(sw, xs.max() + pad + 1)
        tri = np.full((y1 - y0, x1 - x0), 0.5)
        tri[fg[y0:y1, x0:x1]] = 1.0
        tri[bg[y0:y1, x0:x1]] = 0.0
        try:
            sub = np.clip(estimate_alpha_cf(im[y0:y1, x0:x1], tri), 0, 1)
            m = al[y0:y1, x0:x1].astype(np.float64)
            sub = np.maximum(sub, np.clip((m - 0.6) / 0.3, 0, 1))
            sub = sub * (1 - np.clip((0.15 - m) / 0.15, 0, 1) * 0.85)
            # Matting chỉ được thêm chi tiết nơi ảnh có sợi tóc thật (cạnh/kết cấu mạnh).
            # Vùng trơn (nền tối, nền mờ) -> giữ alpha của AI, tránh sinh mảng sương xám.
            g = cv2.cvtColor((im[y0:y1, x0:x1] * 255).astype(np.uint8), cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
            hp = np.abs(g - cv2.GaussianBlur(g, (0, 0), 2.0))
            tex = cv2.GaussianBlur(hp, (0, 0), 3.0)
            wtex = np.clip((tex - 0.008) / 0.02, 0, 1).astype(np.float64)
            # và không cho lệch quá xa so với AI
            sub = m + np.clip(sub - m, -0.45, 0.45) * wtex
            A = A.astype(np.float64)
            A[y0:y1, x0:x1] = np.where(unk[y0:y1, x0:x1], sub, A[y0:y1, x0:x1])
            A = A.astype(np.float32)
        except Exception as e:  # thiếu bộ nhớ / ma trận suy biến -> giữ kết quả AI
            print("refine_alpha: matting skipped:", e, flush=True)
    if s < 1.0:
        up = cv2.resize(A, (w, h), interpolation=cv2.INTER_CUBIC)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        r = max(2, int(round(1.5 / s)))
        g = _guided(gray, up, r, 1e-4)
        u = cv2.resize(unk.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(np.float32)
        u = fblur(u, (0, 0), r)
        A = np.clip(up * (1 - u) + g * u, 0, 1)
    return shift_edge(A, max(1, int(round(max(h, w) / 2000))))


def shift_edge(a: np.ndarray, px: int) -> np.ndarray:
    """Thu viền ở cạnh đặc (vai, khối tóc) vào px pixel để bỏ dải màu nền dính mép."""
    if px <= 0:
        return a
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1,) * 2)
    e = fblur(cv2.erode(a, k), (0, 0), px * 0.7)
    hard = fblur((a > 0.95).astype(np.float32), (0, 0), px * 3)
    return np.minimum(a, a * (1 - hard) + np.minimum(a, e) * hard).astype(np.float32)


def _bf(I, F, B, a, r):
    a3 = a[..., None]
    ba = cv2.blur(a, (r, r))[..., None]
    bFA = cv2.blur(F * a3, (r, r)) / (ba + 1e-5)
    bB1A = cv2.blur(B * (1 - a3), (r, r)) / ((1 - ba) + 1e-5)
    F = bFA + a3 * (I - a3 * bFA - (1 - a3) * bB1A)
    return np.clip(F, 0, 1), bB1A


def _propagate(I: np.ndarray, w: np.ndarray, L: int) -> np.ndarray:
    """Lan màu từ những pixel có trọng số w ra xung quanh (normalized convolution nhiều tầng):
    pixel gần vùng chắc chắn lấy màu ở bán kính nhỏ, pixel xa lấy ở bán kính lớn hơn."""
    out = np.zeros_like(I)
    filled = np.zeros(w.shape, np.float32)
    k = max(1.0, L / 1600)
    for sig in (1.5, 3, 6, 12, 24, 48, 96, 192):
        sg = sig * k
        num = fblur(I * w[..., None], (0, 0), sg)
        den = fblur(w, (0, 0), sg)
        est = num / (den[..., None] + 1e-6)
        conf = np.clip(den * 8, 0, 1) * (1 - filled)
        out += est * conf[..., None]
        filled += conf
        if filled.min() > 0.999:
            break
    rest = np.clip(1 - filled, 0, 1)[..., None]
    return out + I * rest


def estimate_foreground(rgb: np.ndarray, alpha: np.ndarray, clean: bool = True):
    """Khử màu nền cũ ở viền (decontaminate) + dọn mảng sương mờ.

    - Blur-Fusion (Forte & Pitié 2021) ước lượng màu tiền cảnh/nền.
    - Màu tóc ở dải viền được lan từ phần tóc chắc chắn ra -> không còn màu nền cũ dính lại;
      vẫn giữ sáng/tối của từng sợi (giới hạn ±10%).
    - Alpha được tính lại theo đường màu F–B: pixel có màu giống nền cũ -> trả về nền (hết “sương”).
    Trả (F, alpha_mới).
    """
    I = rgb.astype(np.float32) / 255.0
    a = alpha.astype(np.float32)
    L = max(a.shape)
    r1 = max(15, int(L * 0.03)) | 1
    r2 = max(3, int(L * 0.002)) | 1
    F, B = _bf(I, I, I, a, r1)
    F, _ = _bf(I, F, B, a, r2)
    if not clean:
        return F, a
    band = (a > 0.003) & (a < 0.97)
    if not band.any():
        return F, a
    wf = np.clip((a - 0.85) / 0.12, 0, 1) ** 2
    wb = np.clip((0.08 - a) / 0.08, 0, 1) ** 2
    Fp = _propagate(I, wf, L)
    Bp = _propagate(I, wb, L)
    # alpha theo đường màu (I = aF + (1-a)B)
    d = Fp - Bp
    den = (d * d).sum(axis=2)
    a_cl = np.clip(((I - Bp) * d).sum(axis=2) / (den + 1e-6), 0, 1)
    contrast = np.clip((den - 0.01) / 0.03, 0, 1)  # chỉ tin khi tóc và nền khác màu rõ
    a_fix = np.minimum(a, a_cl * 1.15 + 0.04)
    a_new = np.where(band, a * (1 - contrast) + a_fix * contrast, a)
    a_new = np.clip(a_new, 0, 1).astype(np.float32)
    # màu: tóc lan từ trong ra + giữ sáng/tối của sợi
    lum = lambda x: x @ np.array([0.299, 0.587, 0.114], np.float32)
    shade = np.clip(lum(F) - lum(Fp), -0.10, 0.10)[..., None]
    Fc = np.clip(Fp + shade, 0, 1)
    t = np.clip((0.97 - a_new) / 0.25, 0, 1)[..., None]  # càng trong suốt càng dùng màu lan
    F = F * (1 - t) + Fc * t
    return F.astype(np.float32), a_new


def repair_hair(rgb: np.ndarray, alpha: np.ndarray, F: np.ndarray, k: float, zone: np.ndarray | None = None):
    """“Sửa tóc bằng AI”.

    1. Làm gọn viền: vùng nửa trong suốt mà ảnh không có sợi tóc thật (mảng mờ, sương) được kéo về
       viền rõ ràng thay vì để lem.
    2. Lấp khe hở giữa các lọn tóc (chỗ AI tách nhầm thành nền): alpha được bù lại và LaMa vẽ thêm
       kết cấu tóc từ phần tóc xung quanh vào đó, để mái tóc liền mạch.
    zone: vùng được phép sửa (quanh đầu). Trả (alpha, F).
    """
    if k <= 0:
        return alpha, F
    from . import inpaint as IP

    h, w = alpha.shape
    L = max(h, w)
    zone = np.ones((h, w), np.float32) if zone is None else zone.astype(np.float32)
    a = alpha.astype(np.float32).copy()
    F = F.copy()

    # 1) làm gọn viền ở vùng trơn
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    sc = L / 1600
    hp = np.abs(g - cv2.GaussianBlur(g, (0, 0), 2.0 * sc))
    tex = fblur(hp, (0, 0), 3.0 * sc)
    smooth_zone = (1 - np.clip((tex - 0.008) / 0.02, 0, 1)) * zone
    lo = 0.2 + 0.12 * k
    t = np.clip((a - lo) / 0.4, 0, 1)
    tight = t * t * (3 - 2 * t)
    band = (a > 0.01) & (a < 0.99)
    a = np.where(band, a + (tight - a) * smooth_zone * k, a)

    # 2) lỗ thủng nằm gọn trong khối tóc (nền lọt qua giữa các lọn) – không đụng sợi tóc bay ở mép ngoài
    from scipy.ndimage import binary_fill_holes
    solid = a > 0.5
    holes = binary_fill_holes(solid) & ~solid & (zone > 0.5)
    if holes.any():
        n, lbl, st, _ = cv2.connectedComponentsWithStats(holes.astype(np.uint8), 8)
        keep = np.zeros(n, bool)
        keep[1:] = st[1:, cv2.CC_STAT_AREA] <= (L * 0.03) ** 2
        holes = keep[lbl]
    if holes.any():
        hm = holes.astype(np.uint8) * 255
        soft = fblur(hm.astype(np.float32) / 255.0, (0, 0), max(1.0, 1.2 * sc))
        a_new = np.maximum(a, np.clip(soft * 1.3, 0, 1) * min(1.0, 0.6 + 0.4 * k))
        # màu tóc cho chỗ bù: LaMa tô từ tóc xung quanh (nền chỉ còn ngoài vùng)
        ys, xs = np.nonzero(hm)
        pad = int(L * 0.03)
        y0, y1 = max(0, ys.min() - pad), min(h, ys.max() + pad + 1)
        x0, x1 = max(0, xs.min() - pad), min(w, xs.max() + pad + 1)
        crop = (np.clip(F[y0:y1, x0:x1], 0, 1) * 255).astype(np.uint8)
        mk = cv2.dilate(hm[y0:y1, x0:x1], np.ones((3, 3), np.uint8))
        filled = None
        if IP.available():
            try:
                filled = IP._lama(crop, mk).astype(np.float32) / 255.0
            except Exception as e:
                print("repair_hair: LaMa skipped:", e, flush=True)
        if filled is None:
            filled = cv2.inpaint(crop, mk, 5, cv2.INPAINT_TELEA).astype(np.float32) / 255.0
        wsub = np.clip(soft[y0:y1, x0:x1] * 1.5, 0, 1)[..., None]
        F[y0:y1, x0:x1] = F[y0:y1, x0:x1] * (1 - wsub) + filled * wsub
        a = a_new
    return np.clip(a, 0, 1).astype(np.float32), F


def composite(fg: np.ndarray, alpha: np.ndarray, mode: str, color=(255, 255, 255),
              bg_image: np.ndarray | None = None, blur=25, orig: np.ndarray | None = None):
    """fg: float32 0..1. Trả về uint8 RGB hoặc RGBA (mode 'transparent')."""
    h, w = alpha.shape
    a = alpha[..., None]
    if mode == "transparent":
        rgba = np.dstack([fg, alpha])
        return (np.clip(rgba, 0, 1) * 255 + 0.5).astype(np.uint8)
    if mode == "color":
        bg = np.empty((h, w, 3), np.float32)
        bg[:] = np.array(color, np.float32) / 255.0
    elif mode == "blur":
        src = (orig.astype(np.float32) / 255.0) if orig is not None else fg
        # làm mờ có trọng số để người không "loang" ra nền
        inv = 1 - alpha
        k = max(1.0, blur * max(h, w) / 1500)
        num = fblur(src * inv[..., None], (0, 0), k)
        den = fblur(inv, (0, 0), k)[..., None] + 1e-4
        bg = num / den
    elif mode == "image" and bg_image is not None:
        bh, bw = bg_image.shape[:2]
        s = max(w / bw, h / bh)
        r = cv2.resize(bg_image[..., :3], (int(bw * s + 0.5), int(bh * s + 0.5)), interpolation=cv2.INTER_AREA)
        y0, x0 = (r.shape[0] - h) // 2, (r.shape[1] - w) // 2
        bg = r[y0:y0 + h, x0:x0 + w].astype(np.float32) / 255.0
    else:
        return (np.clip(fg, 0, 1) * 255 + 0.5).astype(np.uint8)
    out = fg * a + bg * (1 - a)
    return (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)
