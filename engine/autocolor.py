"""Màu AI: (1) màu tự động cho chân dung bằng LUT 3D thích ứng theo ảnh, (2) lấy màu từ ảnh mẫu.

1) Màu tự động – AiLUT (AdaInt, CVPR 2022) huấn luyện trên PPR10K (ảnh chân dung, chuyên gia a).
   Mạng ResNet-18 nhìn bản thu nhỏ của ảnh -> trộn 5 LUT cơ sở + lưới khoảng thích ứng -> "nướng"
   thành một LUT 3D đều 33^3. LUT độc lập độ phân giải: tính một lần trên ảnh preview (cache theo
   ảnh), áp lên preview hay ảnh gốc 24MP đều cho cùng kết quả.
   Trọng số: models/color/ailut_ppr10k_a.safetensors (mã gốc: third_party/adaint, Apache-2.0).
   Phong cách thứ hai 'fivek': Image-Adaptive 3D LUT (TPAMI 2020, FiveK chuyên gia C) – đậm, tương phản
   hơn; models/color/ia3dlut_fivek.safetensors (mã gốc: third_party/ia3dlut, Apache-2.0).
   Ảnh đen trắng -> LUT được trung tính hoá (không ám màu).

2) Lấy màu từ ảnh mẫu – tự cài đặt theo bài báo (không dùng mã color-matcher):
   - 'portrait'  : (khuyên dùng) khớp histogram độ sáng L một phần + Monge–Kantorovich trên (a, b) có
                   kẹp độ khuếch đại/độ dời, mặc định che da 0.5 – không làm vỡ màu khi ảnh mẫu khác cảnh.
   - 'mkl'       : Monge–Kantorovich tuyến tính (Pitié & Kokaram 2007) – biến đổi affine 3x3.
   - 'hm-mvgd-hm': khớp histogram từng kênh -> Gauss đa biến (MVGD) -> khớp histogram lần 2
                   (khớp một phần 60%, kẹp độ dốc; vẫn mạnh/gắt khi ảnh mẫu khác hẳn nội dung).
   - 'reinhard'  : khớp trung bình / độ lệch chuẩn trong không gian Lab (Reinhard et al. 2001).
   Ước lượng trên bản thu nhỏ (<= 512 px), mọi phép biến đổi được nướng thành LUT 3D 65^3 nên áp lên
   ảnh lớn rất nhanh (grid_sample trên GPU/CPU). Có tuỳ chọn giữ độ sáng gốc (keep_luma) và che da
   (protect_skin: giảm biến đổi ở các màu thuộc dải màu da, làm ngay trên LUT nên không tốn thêm).

Quy ước ảnh: float32 RGB 0..1, HxWx3 (giống engine/color.py); ảnh vào cho fit/LUT là uint8 RGB.
LUT: float32 (N, N, N, 3), chỉ số [r, g, b] -> RGB ra.
"""
from __future__ import annotations

import threading

import cv2
import numpy as np

from . import paths

_Y = np.array([0.2126, 0.7152, 0.0722], np.float32)  # Rec.709

# ------------------------------------------------------------------ màu tự động (AI)
EXPERTS = {
    # khoá -> (kiến trúc, tệp trọng số, nhãn tiếng Việt)
    "a": ("ailut", "color/ailut_ppr10k_a.safetensors", "Trong trẻo – chân dung (PPR10K)"),
    "fivek": ("ia3dlut", "color/ia3dlut_fivek.safetensors", "Đậm đà, tương phản (FiveK)"),
}
LUT_SIZE = 33
_MODEL_SIDE = 448  # mạng được huấn luyện trên ảnh ~448-480 px (rồi tự thu về 224/256)
_models: dict = {}
_lock = threading.Lock()


def _ensure_root_on_path():
    import sys
    if paths.ROOT not in sys.path:
        sys.path.insert(0, paths.ROOT)


def auto_experts() -> dict:
    """{khoá: nhãn} của các phong cách màu tự động đã có trọng số."""
    return {k: lab for k, (_, rel, lab) in EXPERTS.items() if paths.has(rel)}


def auto_available() -> bool:
    return bool(auto_experts())


def _load(expert: str):
    with _lock:
        m = _models.get(expert)
        if m is not None:
            return m
        _ensure_root_on_path()
        import torch
        from safetensors.torch import load_file

        arch, rel, _ = EXPERTS[expert]
        sd = {k: v.float() for k, v in load_file(paths.model(rel)).items()}
        if arch == "ailut":
            from third_party.adaint.ailut import AiLUT
            m = AiLUT()
        else:
            from third_party.ia3dlut.model import AdaptiveLUT
            m = AdaptiveLUT()
        m.load_state_dict(sd, strict=False)  # chỉ thiếu bộ đếm num_batches_tracked của BatchNorm
        m.eval()
        dev = paths.torch_device()
        try:
            m.to(dev)
        except Exception:
            dev = torch.device("cpu")
            m.to(dev)
        _models[expert] = (m, dev, arch)
        return _models[expert]


def _predict(m, arch, x, size):
    from third_party.adaint.ailut import bake_uniform_lut
    import torch.nn.functional as F
    if arch == "ailut":
        luts, vert = m.predict(x)
        return bake_uniform_lut(luts[0].float().cpu(), vert[0].float().cpu(), size)
    lut = m.predict(x).float().cpu()  # (33,33,33,3) [r,g,b]
    if lut.shape[0] != size:
        vol = lut.permute(3, 0, 1, 2)[None]
        lut = F.interpolate(vol, size=(size,) * 3, mode="trilinear", align_corners=True)[0].permute(1, 2, 3, 0)
    return lut


def auto_lut(rgb_u8: np.ndarray, expert: str = "a", size: int = LUT_SIZE) -> np.ndarray:
    """LUT 3D (size, size, size, 3) float32 do mạng dự đoán cho ảnh này. Tất định, ~0.03-0.1 s
    (lần đầu thêm ~1-3 s nạp mô hình). Ảnh đen trắng -> LUT trung tính (không ám màu)."""
    _ensure_root_on_path()
    import torch

    if expert not in EXPERTS or not paths.has(EXPERTS[expert][1]):
        expert = next(iter(auto_experts()), "a")
    m, dev, arch = _load(expert)
    rgb = np.ascontiguousarray(rgb_u8[..., :3])
    h, w = rgb.shape[:2]
    s = _MODEL_SIDE / max(h, w)
    if s < 1:
        rgb = cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)[None]
    with torch.no_grad():
        try:
            lut = _predict(m, arch, x.to(dev), size)
        except Exception:  # thiết bị GPU lỗi -> CPU
            m.to("cpu")
            _models[expert] = (m, torch.device("cpu"), arch)
            lut = _predict(m, arch, x, size)
    lut = np.clip(lut.numpy(), 0.0, 1.0).astype(np.float32)
    small = rgb[::4, ::4].astype(np.int16)
    if float(np.abs(small - small.mean(axis=2, keepdims=True)).mean()) < 3.0:  # đen trắng
        lut = np.repeat((lut @ _Y)[..., None], 3, axis=-1).astype(np.float32)
    return lut


# ------------------------------------------------------------------ áp LUT 3D
_lut_dev = None


def _apply_dev():
    global _lut_dev
    if _lut_dev is None:
        try:
            _lut_dev = paths.torch_device()
        except Exception:
            _lut_dev = "cpu"
    return _lut_dev


def _lut_lookup(x: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Nội suy ba tuyến tính LUT (N,N,N,3) cho ảnh x (đã kẹp 0..1). Torch grid_sample, chia khối."""
    global _lut_dev
    import torch
    import torch.nn.functional as F

    h, w = x.shape[:2]
    out = np.empty((h, w, 3), np.float32)
    rows = max(1, (4 * 2**20) // max(1, w))  # ~4 MP mỗi khối
    for attempt in (0, 1):
        dev = _apply_dev() if attempt == 0 else torch.device("cpu")
        try:
            # grid_sample 5D: vol (1, C, D, H, W) với (x, y, z) của lưới = (W, H, D) = (r, g, b)
            vol = torch.from_numpy(np.ascontiguousarray(lut.transpose(3, 2, 1, 0)))[None].to(dev)
            for i in range(0, h, rows):
                xs = torch.from_numpy(np.ascontiguousarray(x[i:i + rows])).to(dev)
                grid = (xs * 2 - 1)[None, None]
                o = F.grid_sample(vol, grid, mode="bilinear", padding_mode="border", align_corners=True)
                out[i:i + rows] = o[0, :, 0].permute(1, 2, 0).cpu().numpy()
            return out
        except Exception as e:
            if attempt:
                raise
            print("LUT trên GPU lỗi, dùng CPU:", e, flush=True)
            _lut_dev = torch.device("cpu")
    return out


def apply_lut(x_f32: np.ndarray, lut: np.ndarray, amount: float = 1.0) -> np.ndarray:
    """Áp LUT 3D lên ảnh float32 RGB 0..1. amount 0..1 (có thể >1 để nhấn mạnh)."""
    amount = float(amount)
    if amount <= 0 or lut is None:
        return x_f32
    x = x_f32.astype(np.float32, copy=False)
    xc = np.clip(x, 0.0, 1.0)
    y = _lut_lookup(xc, np.asarray(lut, np.float32))
    y += x - xc  # giữ phần vượt 0..1 của bộ xử lý trước
    if amount != 1.0:
        y = x + (y - x) * amount
    return y


# ------------------------------------------------------------------ lấy màu từ ảnh mẫu
METHODS = {
    "portrait": "Chân dung (an toàn cho da)",
    "hm-mvgd-hm": "Mạnh (khớp histogram + Gauss)",
    "mkl": "Tuyến tính (MKL)",
    "reinhard": "Nhẹ (Lab Reinhard)",
}
_FIT_SIDE = 512
_TLUT = 65   # LUT 3D nướng sẵn cho chuyển màu
_HBINS = 1024  # mẫu của LUT 1D (khớp histogram)
_HM_MIX = 0.6  # mức khớp histogram (1 = khớp hoàn toàn, dễ gắt khi ảnh mẫu khác nội dung)


def transfer_methods() -> dict:
    return dict(METHODS)


def _small(rgb_u8, side=_FIT_SIDE) -> np.ndarray:
    rgb = np.ascontiguousarray(rgb_u8[..., :3])
    h, w = rgb.shape[:2]
    s = side / max(h, w)
    if s < 1:
        rgb = cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    return rgb.reshape(-1, 3).astype(np.float32) / 255.0


def _sqrtm(c: np.ndarray, inv=False) -> np.ndarray:
    ev, V = np.linalg.eigh((c + c.T) / 2)
    ev = np.maximum(ev, 1e-7)
    return (V * (ev ** (-0.5 if inv else 0.5))) @ V.T


def _cov(p):
    return np.cov(p, rowvar=False) + np.eye(p.shape[1]) * 1e-5


def _limit(T, lo=0.4, hi=2.5):
    """Kẹp các giá trị kỳ dị của ma trận 3x3 (tránh khuếch đại/bóp nhiễu, màu quá đà khi ảnh mẫu khác hẳn)."""
    U, S, Vt = np.linalg.svd(T)
    return (U * np.clip(S, lo, hi)) @ Vt


def _fit_mkl(s, r):
    """Pitié–Kokaram: T = Cs^-1/2 (Cs^1/2 Cr Cs^1/2)^1/2 Cs^-1/2 (nghiệm Monge cho Gauss)."""
    Cs, Cr = _cov(s), _cov(r)
    Ch, Chi = _sqrtm(Cs), _sqrtm(Cs, inv=True)
    T = _limit(Chi @ _sqrtm(Ch @ Cr @ Ch) @ Chi)
    ms, mr = s.mean(0), r.mean(0)
    return T, mr - ms @ T.T


def _fit_mvgd(s, r):
    """Gauss đa biến: tẩy trắng nguồn rồi tô theo hiệp phương sai mẫu, T = Cr^1/2 Cs^-1/2."""
    Cs, Cr = _cov(s), _cov(r)
    T = _limit(_sqrtm(Cr) @ _sqrtm(Cs, inv=True))
    ms, mr = s.mean(0), r.mean(0)
    return T, mr - ms @ T.T


def _affine(p, T, b):
    return p @ T.T + b


def _hm_curve(sv, rv, bins=_HBINS, mix=_HM_MIX, lo=0.4, hi=2.5) -> np.ndarray:
    """Khớp histogram một kênh (giá trị 0..1) -> đường cong 1D `bins` mẫu: v -> Fr^-1(Fs(v)).
    Histogram làm mượt; khớp một phần (đích = trộn CDF mẫu và gốc theo `mix`); độ dốc kẹp [lo, hi]
    để không bị bệt, cháy sáng hay nổi nhiễu."""
    grid = np.linspace(0, 1, bins)
    hs, _ = np.histogram(np.clip(sv, 0, 1), bins=256, range=(0, 1))
    hr, _ = np.histogram(np.clip(rv, 0, 1), bins=256, range=(0, 1))
    k = cv2.getGaussianKernel(17, 3.0).ravel()
    hs = np.convolve(hs.astype(np.float64) + 1e-3 * len(sv) / 256, k, "same")
    hr = np.convolve(hr.astype(np.float64) + 1e-3 * len(rv) / 256, k, "same")
    cs = np.concatenate([[0], np.cumsum(hs)]) / hs.sum()
    cr = np.concatenate([[0], np.cumsum(hr)]) / hr.sum()
    cr = mix * cr + (1 - mix) * cs
    e = np.linspace(0, 1, 257)
    f = np.interp(np.interp(grid, e, cs), cr, e)
    d = np.clip(np.diff(f), lo / (bins - 1), hi / (bins - 1))
    f = np.concatenate([[f[0]], f[0] + np.cumsum(d)])
    return np.clip(f, 0, 1).astype(np.float32)


def _fit_hm(s, r, bins=_HBINS, mix=_HM_MIX) -> np.ndarray:
    """Khớp histogram từng kênh RGB -> LUT 1D (3, bins) trên lưới đều 0..1."""
    return np.stack([_hm_curve(s[:, c], r[:, c], bins, mix) for c in range(3)])


def _hm(p, lut1d):
    g = np.linspace(0, 1, lut1d.shape[1])
    return np.stack([np.interp(np.clip(p[:, c], 0, 1), g, lut1d[c]) for c in range(3)], 1)


def _lab(p):
    return cv2.cvtColor(np.clip(p, 0, 1).reshape(-1, 1, 3).astype(np.float32), cv2.COLOR_RGB2LAB).reshape(-1, 3)


def _rgb(lab):
    return cv2.cvtColor(lab.reshape(-1, 1, 3).astype(np.float32), cv2.COLOR_LAB2RGB).reshape(-1, 3)


def _chain_eval(params: dict, p: np.ndarray) -> np.ndarray:
    """Áp chuỗi biến đổi (dạng gốc, không qua LUT 3D) cho mảng điểm Nx3."""
    for st in params["steps"]:
        k = st[0]
        if k == "hm":
            p = _hm(p, st[1])
        elif k == "affine":
            p = _affine(p, st[1], st[2])
        elif k == "lab":
            L = _lab(p)
            L = (L - st[1]) * st[2] + st[3]
            p = _rgb(L)
        elif k == "portrait":  # L: đường cong 1D; (a, b): affine 2x2
            L = _lab(p)
            g = np.linspace(0, 1, st[1].shape[0])
            L[:, 0] = np.interp(np.clip(L[:, 0] / 100, 0, 1), g, st[1]) * 100
            L[:, 1:] = L[:, 1:] @ st[2].T + st[3]
            p = _rgb(L)
    return np.clip(p, 0, 1)


def _grid(n):
    g = np.linspace(0, 1, n, dtype=np.float32)
    return np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3)


def transfer_fit(src_u8: np.ndarray, ref_u8: np.ndarray, method: str = "hm-mvgd-hm") -> dict:
    """Ước lượng phép chuyển màu src -> ref trên bản thu nhỏ. Trả dict tham số (gồm LUT 3D nướng sẵn)."""
    if method not in METHODS:
        method = "hm-mvgd-hm"
    s, r = _small(src_u8), _small(ref_u8)
    steps = []
    if method == "mkl":
        T, b = _fit_mkl(s, r)
        steps.append(("affine", T, b))
    elif method == "hm-mvgd-hm":
        h1 = _fit_hm(s, r)
        s1 = _hm(s, h1)
        T, b = _fit_mvgd(s1, r)
        s2 = np.clip(_affine(s1, T, b), 0, 1)
        h2 = _fit_hm(s2, r)
        steps += [("hm", h1), ("affine", T, b), ("hm", h2)]
    elif method == "portrait":
        ls, lr = _lab(s), _lab(r)
        # độ sáng: khớp histogram L một phần (giữ khối, độ dốc 0.5..2)
        curve = _hm_curve(ls[:, 0] / 100, lr[:, 0] / 100, mix=0.5, lo=0.5, hi=2.0)
        # sắc màu: Monge–Kantorovich trên mặt phẳng (a, b), kẹp độ khuếch đại và độ dời
        Cs, Cr = np.cov(ls[:, 1:], rowvar=False) + np.eye(2), np.cov(lr[:, 1:], rowvar=False) + np.eye(2)
        Ch, Chi = _sqrtm(Cs), _sqrtm(Cs, inv=True)
        T = _limit(Chi @ _sqrtm(Ch @ Cr @ Ch) @ Chi, 0.6, 1.5)
        ms, mr = ls[:, 1:].mean(0), lr[:, 1:].mean(0)
        b = mr - ms @ T.T
        dm = (ms @ T.T + b) - ms  # độ dời trung bình sắc màu
        n = float(np.linalg.norm(dm))
        if n > 12.0:
            b -= dm * (1 - 12.0 / n)
        steps.append(("portrait", curve, T, b))
    else:  # reinhard
        ls, lr = _lab(s), _lab(r)
        ms, ss = ls.mean(0), ls.std(0) + 1e-4
        mr, sr = lr.mean(0), lr.std(0) + 1e-4
        ratio = np.clip(sr / ss, 0.5, 2.0)  # tránh kéo giãn quá mức
        steps.append(("lab", ms, ratio, mr))
    params = {"method": method, "steps": steps, "protect_skin": 0.5 if method == "portrait" else 0.0}
    g = _grid(_TLUT)
    params["lut"] = _chain_eval(params, g).reshape(_TLUT, _TLUT, _TLUT, 3).astype(np.float32)
    # trọng số "màu da" cho từng nút LUT (dùng cho protect_skin)
    params["skin_w"] = _skin_weight(g).reshape(_TLUT, _TLUT, _TLUT, 1)
    return params


def _skin_weight(p: np.ndarray) -> np.ndarray:
    """Khả năng một màu là màu da (0..1), theo YCrCb – Gauss mềm (không tạo đường viền), gồm da sáng và ngăm."""
    ycc = cv2.cvtColor(p.reshape(-1, 1, 3).astype(np.float32), cv2.COLOR_RGB2YCrCb).reshape(-1, 3)
    Y, Cr, Cb = ycc[:, 0], (ycc[:, 1] - 0.5) * 255, (ycc[:, 2] - 0.5) * 255
    # tâm và bán trục của elip da trong mặt phẳng Cr-Cb (đơn vị 8-bit lệch 128)
    d = ((Cr - 20.0) / 14.0) ** 2 + ((Cb + 16.0) / 14.0) ** 2
    w = np.exp(-0.5 * d)
    w *= _smooth01((Y - 0.06) / 0.2)  # bỏ vùng quá tối
    return w.astype(np.float32)


def _smooth01(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def transfer_apply(x_f32: np.ndarray, params: dict, amount: float = 1.0, keep_luma: bool = False,
                   protect_skin: float | None = None) -> np.ndarray:
    """Áp màu ảnh mẫu lên ảnh float32 (mọi độ phân giải).
    keep_luma: giữ độ sáng gốc, chỉ lấy sắc màu.
    protect_skin 0..1: ở các màu thuộc dải màu da chỉ giữ thay đổi độ sáng, bỏ dần thay đổi sắc màu
      (None = mặc định của phương pháp: 'portrait' 0.5, còn lại 0).
    Cả hai đều chỉ sửa LUT 65^3 (vài ms), không tốn thêm theo độ phân giải."""
    amount = float(amount)
    if amount <= 0 or not params:
        return x_f32
    lut = params["lut"]
    if protect_skin is None:
        protect_skin = float(params.get("protect_skin", 0.0))
    if keep_luma or protect_skin > 0:
        ident = _grid(lut.shape[0]).reshape(lut.shape)
        dy = (lut @ _Y - ident @ _Y)[..., None]  # thay đổi độ sáng của từng nút
        if protect_skin > 0:
            w = np.clip(params["skin_w"] * float(protect_skin), 0, 1)
            lut = lut * (1 - w) + (ident + dy) * w  # da: giữ sắc màu gốc, theo độ sáng mới
        if keep_luma:
            # dời độ sáng của từng nút về độ sáng gốc (cộng, giữ độ chênh màu) -> vẫn chỉ là một LUT
            lut = lut - (lut @ _Y - ident @ _Y)[..., None]
        lut = np.clip(lut, 0, 1)
    return apply_lut(x_f32, lut.astype(np.float32), amount)
