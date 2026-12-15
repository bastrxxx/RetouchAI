"""Phục hồi ảnh bằng AI: khuôn mặt (CodeFormer) và toàn ảnh (MAXIM).

- CodeFormer (sczhou/CodeFormer, S-Lab License 1.0 - chỉ dùng phi thương mại): phục dựng khuôn mặt mờ / vỡ /
  nén nặng bằng bộ mã (codebook) khuôn mặt + transformer. `fidelity` (w) = 0 tạo chi tiết mạnh nhất,
  1 giữ đúng nét gốc nhất. Mặt được căn về 512px theo 5 điểm mốc, chạy mạng, dán lại bằng mặt nạ mềm,
  giữ màu/tông của ảnh gốc.
- MAXIM (google-research/maxim, Apache 2.0): mạng MLP đa trục cho khử mờ, khử nhiễu, ảnh thiếu sáng,
  khử sương mù, khử mưa, chỉnh màu. Kiến trúc chuyển sang PyTorch ở third_party/maxim, trọng số gốc
  (Flax .npz) chuyển sang safetensors. Ảnh lớn chạy theo ô có chồng mép, trộn mềm để không lộ đường nối.

Mô hình: <models>/restore/codeformer.pth, <models>/restore/maxim_<task>.safetensors
"""
from __future__ import annotations

import importlib.util
import os
import sys
import threading

import cv2
import numpy as np

from . import paths

CF_MODEL = "restore/codeformer.pth"
_TP = os.path.join(paths.ROOT, "third_party")

try:  # dùng chung khoá GPU với upscale để hai việc nặng không chạy chồng nhau
    from .upscale import _lock as _gpu_lock
except Exception:  # pragma: no cover
    _gpu_lock = threading.Lock()

_cache: dict = {}
_load_lock = threading.Lock()


def _import_vendored(name: str, sub: str):
    """Nạp gói trong third_party/<sub> dưới tên riêng (tránh trùng với gói pip cùng tên)."""
    mod_name = "_retouch_tp_" + name
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    d = os.path.join(_TP, sub)
    spec = importlib.util.spec_from_file_location(mod_name, os.path.join(d, "__init__.py"),
                                                  submodule_search_locations=[d])
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _to_u8(x: np.ndarray) -> np.ndarray:
    return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)


# ====================================================================== CodeFormer
# 5 điểm chuẩn FFHQ ở ảnh 512 (giống upscale.py / facexlib): mắt trái ảnh, mắt phải ảnh, mũi, 2 khoé miệng
_TPL = np.array([[192.98, 239.95], [318.90, 240.19], [256.63, 314.02], [201.26, 371.41], [313.09, 371.15]],
                np.float32)


def _five(pts: np.ndarray) -> np.ndarray:
    """478 điểm MediaPipe -> 5 điểm FFHQ (tâm mống mắt nếu có)."""
    le = pts[[33, 133, 159, 145]].mean(0) if len(pts) < 470 else pts[468]
    re = pts[[362, 263, 386, 374]].mean(0) if len(pts) < 474 else pts[473]
    return np.array([le, re, pts[4], pts[61], pts[291]], np.float32)


def _face_mask() -> np.ndarray:
    m = np.zeros((512, 512), np.float32)
    cv2.ellipse(m, (256, 286), (190, 238), 0, 0, 360, 1, -1)
    return cv2.GaussianBlur(m, (0, 0), 20)


def codeformer_available() -> bool:
    return paths.has(CF_MODEL) and os.path.exists(os.path.join(_TP, "codeformer", "codeformer_arch.py"))


def _load_codeformer():
    with _load_lock:
        if "cf" not in _cache:
            import torch
            arch = _import_vendored("codeformer", "codeformer")
            net = arch.CodeFormer(dim_embd=512, codebook_size=1024, n_head=8, n_layers=9,
                                  connect_list=["32", "64", "128", "256"])
            ck = torch.load(paths.model(CF_MODEL), map_location="cpu", weights_only=True)
            net.load_state_dict(ck.get("params_ema", ck.get("params", ck)), strict=True)
            net.eval()
            for p in net.parameters():
                p.requires_grad_(False)
            dev = paths.torch_device()
            net = net.to(dev)
            # fp16 trên MPS/CUDA: đã kiểm tra khớp fp32 (PSNR > 40 dB, không NaN, không lệch màu).
            # Đặt RETOUCHAI_CF_FP32=1 để tắt.
            half = dev.type in ("mps", "cuda") and not os.environ.get("RETOUCHAI_CF_FP32")
            if half:
                net = net.half()
            _cache["cf"] = (net, dev, torch.float16 if half else torch.float32)
        return _cache["cf"]


def _cf_run(crop: np.ndarray, w: float) -> np.ndarray:
    """crop float32 0..1 512x512x3 -> float32 0..1."""
    import torch
    net, dev, dt = _load_codeformer()
    t = torch.from_numpy(np.ascontiguousarray(crop.transpose(2, 0, 1)))[None].to(dev, dt) * 2 - 1
    with _gpu_lock, torch.no_grad():
        out = net(t, w=float(w), adain=True)[0]
        if dt != torch.float32 and not torch.isfinite(out).all():  # an toàn: lỗi số học fp16 -> chạy lại fp32
            net.float()
            out = net(t.float(), w=float(w), adain=True)[0]
            net.half()
    return ((out[0].float().clamp(-1, 1) + 1) / 2).permute(1, 2, 0).cpu().numpy()


def restore_faces_cf(rgb_u8: np.ndarray, faces, fidelity: float = 0.5, amount: float = 1.0,
                     progress=None) -> np.ndarray:
    """Phục hồi khuôn mặt bằng CodeFormer.

    rgb_u8: ảnh uint8 RGB (hoặc RGBA - kênh alpha giữ nguyên); faces: danh sách face.Face (toạ độ của ảnh này);
    fidelity: 0 = tạo chi tiết mạnh nhất .. 1 = giống ảnh gốc nhất; amount: 0..1 mức trộn với ảnh gốc.
    """
    if amount <= 0 or not faces or not codeformer_available():
        if progress:
            progress(1.0)
        return rgb_u8
    fidelity = float(np.clip(fidelity, 0, 1))
    amount = float(np.clip(amount, 0, 1))
    alpha = rgb_u8[..., 3:] if rgb_u8.ndim == 3 and rgb_u8.shape[2] == 4 else None
    img = rgb_u8[..., :3].astype(np.float32) / 255.0
    out = img.copy()
    H, W = img.shape[:2]
    base_mask = _face_mask()
    n = len(faces)
    # mặt nhỏ trước, mặt lớn sau (mặt lớn đè lên khi chồng nhau)
    order = sorted(range(n), key=lambda i: faces[i].width if hasattr(faces[i], "width") else 0)
    for k, i in enumerate(order):
        f = faces[i]
        pts = getattr(f, "pts", f)
        p5 = _five(np.asarray(pts, np.float32)) if len(pts) > 5 else np.asarray(pts, np.float32)
        M, _ = cv2.estimateAffinePartial2D(p5, _TPL, method=cv2.LMEDS)
        if M is None:
            continue
        s = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))  # px của ảnh 512 / px ảnh gốc
        size = 512 / s  # cạnh vùng mặt (crop 512) trong ảnh gốc
        if size < 24:  # quá nhỏ, không có gì để phục hồi
            continue
        if s < 1:  # mặt lớn hơn 512px: lọc chống răng cưa trước khi thu nhỏ
            sig = 0.5 / s
            Mi0 = cv2.invertAffineTransform(M)
            cs0 = cv2.transform(np.array([[[0, 0], [512, 0], [0, 512], [512, 512]]], np.float32), Mi0)[0]
            bx0, by0 = np.maximum(0, np.floor(cs0.min(0)).astype(int) - 8)
            bx1, by1 = np.minimum([W, H], np.ceil(cs0.max(0)).astype(int) + 8)
            src = img[by0:by1, bx0:bx1]
            src = cv2.GaussianBlur(src, (0, 0), sig) if src.size else src
            Ms = M.copy(); Ms[:, 2] += M[:, :2] @ np.array([bx0, by0], np.float64)
            crop = cv2.warpAffine(src, Ms, (512, 512), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        else:
            crop = cv2.warpAffine(img, M, (512, 512), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        r = _cf_run(crop, fidelity)
        # giữ màu/tông của ảnh gốc ở tần số rất thấp, lấy hình khối + chi tiết từ CodeFormer
        r = np.clip(r - cv2.GaussianBlur(r, (0, 0), 16) + cv2.GaussianBlur(crop, (0, 0), 16), 0, 1)
        if float(np.abs(crop - crop.mean(2, keepdims=True)).mean()) < 0.006:
            # ảnh đen trắng: CodeFormer hay tô màu (mắt xanh, da hồng) -> chỉ lấy độ sáng
            r = np.repeat(cv2.cvtColor(r, cv2.COLOR_RGB2GRAY)[..., None], 3, axis=2)
        Mi = cv2.invertAffineTransform(M)
        cs = cv2.transform(np.array([[[0, 0], [512, 0], [0, 512], [512, 512]]], np.float32), Mi)[0]
        x0, y0 = np.maximum(0, np.floor(cs.min(0)).astype(int))
        x1, y1 = np.minimum([W, H], np.ceil(cs.max(0)).astype(int))
        if x1 <= x0 or y1 <= y0:
            continue
        Mr = Mi.copy(); Mr[:, 2] -= (x0, y0)
        dsize = (int(x1 - x0), int(y1 - y0))
        if s > 1:  # thu nhỏ kết quả 512 về mặt nhỏ: lọc trước để không răng cưa
            r = cv2.GaussianBlur(r, (0, 0), 0.45 * s)
        back = cv2.warpAffine(r, Mr, dsize, flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        mk = cv2.warpAffine(base_mask, Mr, dsize, flags=cv2.INTER_LINEAR)[..., None]
        roi = out[y0:y1, x0:x1]
        # Giữ chi tiết thật của ảnh gốc (lỗ chân lông, sợi tóc, râu) mà CodeFormer làm mịn mất:
        # - mặt lớn hơn 512px: mọi chi tiết mịn hơn độ phân giải của CodeFormer lấy từ ảnh gốc
        # - ảnh gốc càng nét so với kết quả CodeFormer thì giữ lại càng nhiều chi tiết gốc
        sharp_src = float(cv2.Laplacian(cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY), cv2.CV_32F).var())
        sharp_cf = float(cv2.Laplacian(cv2.cvtColor(r, cv2.COLOR_RGB2GRAY), cv2.CV_32F).var()) + 1e-8
        keep = float(np.clip(sharp_src / sharp_cf, 0, 1)) ** 0.5  # 0 = ảnh gốc mờ hẳn .. 1 = ảnh gốc nét như kết quả
        sd = max(1.0, 1.1 * size / 512)
        hf = roi - cv2.GaussianBlur(roi, (0, 0), sd)
        if size > 560:
            back = cv2.GaussianBlur(back, (0, 0), sd) + hf
        else:
            back = back + hf * keep * 0.7
        if keep > 0.5:  # ảnh gốc đã khá nét: lấy thêm dải chi tiết trung bình của ảnh gốc
            sd2 = 2.5 * max(1.0, size / 512)
            mid = (roi - cv2.GaussianBlur(roi, (0, 0), sd2)) - (back - cv2.GaussianBlur(back, (0, 0), sd2))
            back = back + mid * (keep - 0.5) * 1.2
        a = mk * amount
        out[y0:y1, x0:x1] = roi * (1 - a) + back * a
        if progress:
            progress((k + 1) / n)
    res = _to_u8(out)
    if alpha is not None:
        res = np.dstack([res, alpha])
    if progress:
        progress(1.0)
    return res


# ====================================================================== MAXIM
# task -> (tệp, số stage, nhãn tiếng Việt). Checkpoint gốc: deblur=GoPro (RealBlur-J lệch màu trên ảnh thật),
# denoise=SIDD, lowlight=LOL, dehaze=SOTS-Outdoor, derain=Rain13k (vệt mưa), raindrop=Raindrop, enhance=FiveK
_MAXIM = {
    "deblur": ("restore/maxim_deblur.safetensors", 3, "Khử mờ rung tay / chuyển động"),
    "denoise": ("restore/maxim_denoise.safetensors", 3, "Khử nhiễu hạt"),
    "lowlight": ("restore/maxim_lowlight.safetensors", 2, "Làm sáng ảnh thiếu sáng"),
    "dehaze": ("restore/maxim_dehaze.safetensors", 2, "Khử sương mù"),
    "derain": ("restore/maxim_derain.safetensors", 2, "Xoá vệt mưa"),
    "raindrop": ("restore/maxim_raindrop.safetensors", 2, "Xoá giọt nước trên ống kính / kính"),
    "enhance": ("restore/maxim_enhance.safetensors", 2, "Tự chỉnh màu (kiểu chuyên gia)"),
}
TILE = 512        # ô chạy mạng (bội số 64). MAXIM trộn toàn cục trong ô -> giữ cố định để kết quả ổn định
OVERLAP = 96      # chồng mép giữa các ô (trộn mềm tuyến tính)
_MIN = 64


def maxim_tasks() -> dict:
    return {k: v[2] for k, v in _MAXIM.items()}


def maxim_available(task: str) -> bool:
    return task in _MAXIM and paths.has(_MAXIM[task][0]) and \
        os.path.exists(os.path.join(_TP, "maxim", "maxim_torch.py"))


def _load_maxim(task: str):
    with _load_lock:
        key = "maxim_" + task
        if key not in _cache:
            import torch
            from safetensors.torch import load_file
            arch = _import_vendored("maxim", "maxim")
            rel, stages, _ = _MAXIM[task]
            net = arch.MAXIM(num_stages=stages)
            net.load_state_dict(load_file(paths.model(rel)), strict=True)
            net.eval()
            for p in net.parameters():
                p.requires_grad_(False)
            dev = paths.torch_device()
            # fp16 trên MPS/CUDA: đã kiểm tra khớp fp32 (PSNR 53-65 dB so với fp32 / kết quả gốc của Google),
            # nhanh hơn ~15-40%. Gặp NaN/inf thì tự chạy lại ô đó bằng fp32. RETOUCHAI_MAXIM_FP32=1 để tắt.
            half = dev.type in ("mps", "cuda") and not os.environ.get("RETOUCHAI_MAXIM_FP32")
            net = net.to(dev)
            if half:
                net = net.half()
            # chỉ giữ một mạng MAXIM trong bộ nhớ
            for k in [k for k in _cache if k.startswith("maxim_")]:
                del _cache[k]
            _cache[key] = (net, dev, torch.float16 if half else torch.float32)
        return _cache[key]


def _starts(n: int, tile: int, step: int) -> list:
    if n <= tile:
        return [0]
    s = list(range(0, n - tile + 1, step))
    if s[-1] + tile < n:
        s.append(n - tile)
    return s


def seconds_estimate(h: int, w: int, task: str = "denoise") -> float:
    """Ước lượng thời gian (giây, GPU Apple M-series): theo số ô 512px. CPU chậm hơn ~10-20 lần."""
    stages = _MAXIM.get(task, (None, 3))[1]
    per_tile = 1.15 if stages == 3 else 1.0  # giây / ô 512x512 (đo trên MPS, fp16; lần đầu thêm ~5-10 s biên dịch)
    step = TILE - OVERLAP
    nt = len(_starts(max(h, _MIN), TILE, step)) * len(_starts(max(w, _MIN), TILE, step))
    return 4.0 + nt * per_tile


def maxim(rgb_u8: np.ndarray, task: str, progress=None) -> np.ndarray:
    """Chạy MAXIM cho `task` (xem maxim_tasks()). rgb_u8 uint8 RGB/RGBA -> uint8 cùng kích thước."""
    import torch
    if task not in _MAXIM:
        raise ValueError(f"unknown MAXIM task: {task}")
    net, dev, dt = _load_maxim(task)
    alpha = rgb_u8[..., 3:] if rgb_u8.ndim == 3 and rgb_u8.shape[2] == 4 else None
    x = rgb_u8[..., :3].astype(np.float32) / 255.0
    h, w = x.shape[:2]
    # ảnh nhỏ hơn 1 ô: chỉ đệm (phản chiếu) tới bội số 64; ảnh lớn: chạy theo ô TILE cố định
    th = TILE if h > TILE else -(-h // 64) * 64
    tw = TILE if w > TILE else -(-w // 64) * 64
    ph, pw = max(0, th - h), max(0, tw - w)
    if ph or pw:  # đệm đối xứng hai phía như bản gốc (mod_padding_symmetric)
        t, l = ph // 2, pw // 2
        x = cv2.copyMakeBorder(x, t, ph - t, l, pw - l, cv2.BORDER_REFLECT_101)
    else:
        t = l = 0
    H, W = x.shape[:2]
    ys = _starts(H, th, th - OVERLAP)
    xs = _starts(W, tw, tw - OVERLAP)
    acc = np.zeros((H, W, 3), np.float32)
    wsum = np.zeros((H, W), np.float32)

    def ramp(n, lo_edge, hi_edge):
        r = np.ones(n, np.float32)
        f = OVERLAP
        if n > 2 * f:
            rr = (np.arange(f, dtype=np.float32) + 0.5) / f
            if not lo_edge:
                r[:f] = rr
            if not hi_edge:
                r[-f:] = rr[::-1]
        return r

    total, done = len(ys) * len(xs), 0
    for y0 in ys:
        for x0 in xs:
            tile = x[y0:y0 + th, x0:x0 + tw]
            inp = torch.from_numpy(np.ascontiguousarray(tile))[None].to(dev, dt)
            with _gpu_lock, torch.no_grad():
                o = net(inp)
                if dt != torch.float32 and not torch.isfinite(o).all():
                    net.float()
                    o = net(inp.float())
                    net.half()
            o = o[0].float().clamp(0, 1).cpu().numpy()
            wt = ramp(th, y0 == 0, y0 + th >= H)[:, None] * ramp(tw, x0 == 0, x0 + tw >= W)[None, :]
            acc[y0:y0 + th, x0:x0 + tw] += o * wt[..., None]
            wsum[y0:y0 + th, x0:x0 + tw] += wt
            done += 1
            if progress:
                progress(done / total)
    out = acc / np.maximum(wsum, 1e-6)[..., None]
    out = _to_u8(out[t:t + h, l:l + w])
    if alpha is not None:
        out = np.dstack([out, alpha])
    return out


def release():
    """Giải phóng các mạng đã nạp (gọi khi cần bộ nhớ cho việc khác)."""
    with _load_lock:
        _cache.clear()
    try:
        import torch
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass
