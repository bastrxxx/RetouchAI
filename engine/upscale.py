"""Upscale bằng AI: phục dựng chi tiết thật (sợi tóc, mi mắt, lỗ chân lông), không chỉ phóng to.

Mô hình (đều CC-BY-4.0, tác giả Philip Hofmann, kiến trúc DAT2 - Dual Aggregation Transformer):
- 4xBHI_dat2_real: ảnh thật bị nén JPG/WebP, nhiễu, hơi mờ (ảnh mạng, ảnh điện thoại, ảnh cũ).
- 4xNomos2_hq_dat2: ảnh gốc sạch (máy ảnh, PNG/TIFF) -> chi tiết sắc nhất.
Khuôn mặt nhỏ: GFPGAN v1.4 (Apache 2.0) phục dựng mắt/môi/da, trộn theo mức người dùng chọn.

Chạy bằng PyTorch trên GPU Apple (MPS), cắt ảnh thành ô 256px có chồng mép để không lộ đường nối.
"""
from __future__ import annotations

import os
import threading

import cv2
import numpy as np

from . import paths

MODELS = {"real": "upscale/4xBHI_dat2_real.safetensors", "clean": "upscale/4xNomos2_hq_dat2.safetensors"}
FACE_MODEL = "upscale/GFPGANv1.4.pth"
TILE, PAD = 384, 24
MAX_OUT_PX = 220e6  # giới hạn bộ nhớ (~ 15000 x 14600)

_models: dict = {}
_lock = threading.Lock()  # GPU chỉ chạy một việc một lúc


def available() -> bool:
    return all(paths.has(f) for f in MODELS.values())


def _device():
    return paths.torch_device()


def _load(name: str):
    if name not in _models:
        import spandrel
        import torch
        m = spandrel.ModelLoader().load_from_file(paths.model(name)).eval()
        dev = _device()
        net = m.model.to(dev)
        half = dev.type in ("mps", "cuda") and name != FACE_MODEL
        if half:
            net = net.half()
        for p in net.parameters():
            p.requires_grad_(False)
        _models[name] = (net, dev, torch.float16 if half else torch.float32)
    return _models[name]


# ------------------------------------------------------------------ đánh giá chất lượng ảnh vào
def assess(rgb: np.ndarray) -> dict:
    """Ước lượng mức nén JPG (khối 8x8) và nhiễu -> chọn mô hình phù hợp."""
    g = cv2.cvtColor(rgb[..., :3], cv2.COLOR_RGB2GRAY).astype(np.float32)
    h, w = g.shape
    s = min(1.0, 2048 / max(h, w))
    if s < 1:  # thu nhỏ làm mất dấu khối 8x8 -> lấy vùng cắt ở giữa thay vì thu nhỏ
        ch, cw = min(h, 1536), min(w, 1536)
        y0, x0 = (h - ch) // 2 // 8 * 8, (w - cw) // 2 // 8 * 8
        g = g[y0:y0 + ch, x0:x0 + cw]
    dx = np.abs(np.diff(g, axis=1))
    cols = dx.mean(axis=0)
    n = len(cols) // 8 * 8
    c = cols[:n].reshape(-1, 8)
    block = float(c[:, 7].mean() / (c[:, :7].mean() + 1e-6))  # biên khối / trong khối
    # nhiễu: độ lệch Laplacian ở vùng phẳng (Immerkaer)
    k = np.array([[1, -2, 1], [-2, 4, -2], [1, -2, 1]], np.float32)
    lap = np.abs(cv2.filter2D(g, -1, k))
    grad = cv2.GaussianBlur(np.abs(cv2.Sobel(g, cv2.CV_32F, 1, 0)) + np.abs(cv2.Sobel(g, cv2.CV_32F, 0, 1)), (0, 0), 2)
    flat = grad < np.percentile(grad, 30)
    noise = float(np.sqrt(np.pi / 2) * lap[flat].mean() / 6) if flat.any() else 0.0
    clean = block < 1.08 and noise < 2.0
    return {"block": round(block, 3), "noise": round(noise, 2), "model": "clean" if clean else "real"}


# ------------------------------------------------------------------ siêu phân giải theo ô
def _run_tiles(rgb: np.ndarray, which: str, scale: float, progress=None) -> np.ndarray:
    import torch
    net, dev, dt = _load(MODELS[which])
    h, w = rgb.shape[:2]
    oh, ow = int(round(h * scale)), int(round(w * scale))
    x = rgb.astype(np.float32) / 255.0
    # ảnh nhỏ hơn 1 ô: đệm phản chiếu
    ph, pw = max(0, TILE - h), max(0, TILE - w)
    if ph or pw:
        x = cv2.copyMakeBorder(x, 0, ph, 0, pw, cv2.BORDER_REFLECT_101)
    H, W = x.shape[:2]
    step = TILE - 2 * PAD
    ys = list(range(0, max(1, H - TILE) + 1, step))
    xs = list(range(0, max(1, W - TILE) + 1, step))
    if ys[-1] + TILE < H:
        ys.append(H - TILE)
    if xs[-1] + TILE < W:
        xs.append(W - TILE)
    acc = np.zeros((int(round(H * scale)), int(round(W * scale)), 3), np.float32)
    wsum = np.zeros(acc.shape[:2], np.float32)
    ts = int(round(TILE * scale))
    # trọng số: phẳng ở giữa, giảm dần ở vùng chồng mép
    r = np.ones(ts, np.float32)
    f = int(round(PAD * scale * 2))
    ramp = (np.arange(f, dtype=np.float32) + 0.5) / f
    r[:f], r[-f:] = ramp, ramp[::-1]
    total, done = len(ys) * len(xs), 0
    for y in ys:
        for x0 in xs:
            t = x[y:y + TILE, x0:x0 + TILE]
            inp = torch.from_numpy(np.ascontiguousarray(t.transpose(2, 0, 1)))[None].to(dev, dt)
            with _lock, torch.inference_mode():
                out = net(inp)
            o = out[0].float().clamp_(0, 1).permute(1, 2, 0).cpu().numpy()
            if o.shape[0] != ts:
                o = cv2.resize(o, (ts, ts), interpolation=cv2.INTER_AREA)
            wy = r.copy(); wx = r.copy()
            if y == 0: wy[:f] = 1
            if y + TILE >= H: wy[-f:] = 1
            if x0 == 0: wx[:f] = 1
            if x0 + TILE >= W: wx[-f:] = 1
            wt = wy[:, None] * wx[None, :]
            Y, X = int(round(y * scale)), int(round(x0 * scale))
            hh, ww = min(ts, acc.shape[0] - Y), min(ts, acc.shape[1] - X)
            acc[Y:Y + hh, X:X + ww] += o[:hh, :ww] * wt[:hh, :ww, None]
            wsum[Y:Y + hh, X:X + ww] += wt[:hh, :ww]
            done += 1
            if progress:
                progress(done / total)
    out = acc / np.maximum(wsum, 1e-6)[..., None]
    return out[:oh, :ow]


# ------------------------------------------------------------------ phục dựng khuôn mặt nhỏ
# 5 điểm chuẩn FFHQ ở ảnh 512: mắt trái ảnh, mắt phải ảnh, mũi, khoé miệng trái, khoé miệng phải
_TPL = np.array([[192.98, 239.95], [318.90, 240.19], [256.63, 314.02], [201.26, 371.41], [313.09, 371.15]], np.float32)


def _five(pts: np.ndarray) -> np.ndarray:
    le = pts[[33, 133, 159, 145]].mean(0) if len(pts) < 470 else pts[468]
    re = pts[[362, 263, 386, 374]].mean(0) if len(pts) < 474 else pts[473]
    return np.array([le, re, pts[4], pts[61], pts[291]], np.float32)


def _face_mask() -> np.ndarray:
    m = np.zeros((512, 512), np.float32)
    cv2.ellipse(m, (256, 290), (182, 232), 0, 0, 360, 1, -1)
    return cv2.GaussianBlur(m, (0, 0), 22)


def restore_faces(img: np.ndarray, faces5: list, amount: float, progress=None) -> np.ndarray:
    """img float32 0..1 RGB (ảnh đã upscale); faces5: 5 điểm mốc mỗi mặt ở toạ độ img."""
    if amount <= 0 or not faces5 or not paths.has(FACE_MODEL):
        return img
    import torch
    net, dev, dt = _load(FACE_MODEL)
    out = img.copy()
    H, W = img.shape[:2]
    base_mask = _face_mask()
    for i, p5 in enumerate(faces5):
        M, _ = cv2.estimateAffinePartial2D(p5, _TPL, method=cv2.LMEDS)
        if M is None:
            continue
        s = float(np.sqrt(abs(np.linalg.det(M[:, :2]))))  # 512-px / px ảnh
        size = 512 / s  # cạnh vùng mặt trong ảnh kết quả
        w_size = float(np.clip((3200 - size) / 1600, 0, 1))  # mặt rất lớn: DAT2 đã đủ, GFPGAN ít tác dụng
        if w_size <= 0:
            continue
        crop = cv2.warpAffine(img, M, (512, 512), flags=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC,
                              borderMode=cv2.BORDER_REFLECT_101)
        t = torch.from_numpy(np.ascontiguousarray(crop.transpose(2, 0, 1)))[None].to(dev, dt) * 2 - 1
        with _lock, torch.inference_mode():
            r = net(t)
        r = r[0] if isinstance(r, (tuple, list)) else r
        r = ((r[0].float().clamp(-1, 1) + 1) / 2).permute(1, 2, 0).cpu().numpy()
        # giữ màu/tông của ảnh (tần số rất thấp), lấy hình khối mắt/môi/mũi từ GFPGAN
        r = np.clip(r - cv2.GaussianBlur(r, (0, 0), 20) + cv2.GaussianBlur(crop, (0, 0), 20), 0, 1)
        # chỉ làm việc trong hộp bao vùng mặt của ảnh kết quả
        Mi = cv2.invertAffineTransform(M)
        cs = cv2.transform(np.array([[[0, 0], [512, 0], [0, 512], [512, 512]]], np.float32), Mi)[0]
        x0, y0 = np.maximum(0, np.floor(cs.min(0)).astype(int))
        x1, y1 = np.minimum([W, H], np.ceil(cs.max(0)).astype(int))
        if x1 <= x0 or y1 <= y0:
            continue
        Mr = Mi.copy(); Mr[:, 2] -= (x0, y0)
        back = cv2.warpAffine(r, Mr, (x1 - x0, y1 - y0), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        mk = cv2.warpAffine(base_mask, Mr, (x1 - x0, y1 - y0), flags=cv2.INTER_LINEAR)[..., None]
        roi = out[y0:y1, x0:x1]
        if size > 560:
            # mặt lớn hơn 512px: GFPGAN cho cấu trúc, DAT2 giữ chi tiết mịn hơn độ phân giải 512 (lỗ chân lông, mi)
            sd = 0.7 * size / 512
            back = cv2.GaussianBlur(back, (0, 0), sd) + (roi - cv2.GaussianBlur(roi, (0, 0), sd))
        a = mk * (amount * w_size)
        out[y0:y1, x0:x1] = roi * (1 - a) + back * a
        if progress:
            progress((i + 1) / len(faces5))
    return out


# ------------------------------------------------------------------ API chính
def plan(h: int, w: int, scale: float) -> float:
    """Hệ số phóng thực tế (giới hạn theo bộ nhớ)."""
    scale = float(np.clip(scale, 1, 4))
    if h * w * scale * scale > MAX_OUT_PX:
        scale = float(np.sqrt(MAX_OUT_PX / (h * w)))
    return max(1.0, scale)


def seconds_estimate(h: int, w: int) -> float:
    """Thời gian ước tính (M1 Max, DAT2 fp16): ~30 µs mỗi điểm ảnh vào (gồm chồng mép ô)."""
    return h * w * 30e-6 + 3


def upscale(img: np.ndarray, scale: float = 2, mode: str = "auto", face: float = 0.5,
            faces=None, progress=None) -> np.ndarray:
    """img uint8 RGB/RGBA -> uint8 cùng số kênh, kích thước x scale."""
    h, w = img.shape[:2]
    scale = plan(h, w, scale)
    if scale <= 1.0:
        return img
    rgb = img[..., :3]
    which = mode if mode in MODELS else assess(rgb)["model"]
    p = (lambda a, b: (lambda v: progress(a + (b - a) * v))) if progress else (lambda a, b: None)
    out = _run_tiles(rgb, which, scale, p(0, 0.9))
    if face > 0 and faces:
        f5 = [_five(fc.pts) * scale for fc in faces]
        out = restore_faces(out, f5, face, p(0.9, 1.0))
    out = (np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8)
    if img.shape[2] == 4:
        a = cv2.resize(img[..., 3], (out.shape[1], out.shape[0]), interpolation=cv2.INTER_CUBIC)
        out = np.dstack([out, a])
    if progress:
        progress(1.0)
    return out


# ------------------------------------------------------------------ SeedVR2: upscale diffusion tạo chi tiết thật
# SeedVR2 (ByteDance Seed, Apache 2.0): diffusion transformer 1 bước, dựng lại sợi tóc, kết cấu da, vải như ảnh
# chụp độ phân giải cao, thay vì chỉ làm nét như mô hình GAN/transformer thường. Chạy bằng bản cài đặt
# numz/ComfyUI-SeedVR2_VideoUpscaler (Apache 2.0, hỗ trợ GPU Apple) trong một tiến trình riêng để giải phóng
# ~11GB bộ nhớ ngay sau khi xong.
SV_DIR = os.path.join(paths.ROOT, "third_party", "seedvr2")
SV_DIT = "seedvr2_ema_3b_fp16.safetensors"
SV_VAE = "ema_vae_fp16.safetensors"
SV_MAX_OUT_PX = 24e6  # trên mức này bộ nhớ 32GB không đủ
_sv_lock = threading.Lock()
_PHASES = [("Phase 1", 0.03), ("Phase 2", 0.22), ("EulerSampler: 100", 0.55), ("Phase 3", 0.6), ("Phase 4", 0.96)]


def diffusion_available() -> bool:
    return (os.path.exists(os.path.join(SV_DIR, "inference_cli.py"))
            and paths.has("seedvr2/" + SV_DIT) and paths.has("seedvr2/" + SV_VAE))


def diffusion_usable() -> bool:
    """Cần GPU NVIDIA (CUDA) hoặc GPU Apple; trên CPU chạy hàng giờ nên không cho dùng."""
    return paths.gpu_info()["backend"] in ("cuda", "mps")


def diffusion_plan(h: int, w: int, scale: float) -> float:
    scale = float(np.clip(scale, 1, 4))
    if h * w * scale * scale > SV_MAX_OUT_PX:
        scale = float(np.sqrt(SV_MAX_OUT_PX / (h * w)))
    return max(1.0, scale)


def diffusion_seconds(h: int, w: int, scale: float) -> float:
    """Ước tính trên M1 Max: ~40 giây nạp mô hình + ~19 giây mỗi megapixel ảnh kết quả."""
    s = diffusion_plan(h, w, scale)
    return 40 + h * w * s * s / 1e6 * 19


def upscale_diffusion(img: np.ndarray, scale: float = 2, progress=None, log=None) -> np.ndarray:
    """img uint8 RGB/RGBA -> uint8 cùng số kênh, phóng x scale bằng SeedVR2."""
    import subprocess
    import sys
    import tempfile

    h, w = img.shape[:2]
    scale = diffusion_plan(h, w, scale)
    if scale <= 1.0:
        return img
    short = int(round(min(h, w) * scale)) // 2 * 2
    out_px = h * w * scale * scale
    with tempfile.TemporaryDirectory(prefix="retouchai_sv_") as td:
        src, dst = os.path.join(td, "in.png"), os.path.join(td, "out.png")
        from PIL import Image  # PIL thay cv2: cv2 trên Windows không mở được đường dẫn có dấu
        Image.fromarray(np.ascontiguousarray(img[..., :3])).save(src)
        py = sys.executable
        if paths.IS_WIN and py.lower().endswith("pythonw.exe"):
            py = py[:-len("pythonw.exe")] + "python.exe"
        cmd = [py, os.path.join(SV_DIR, "inference_cli.py"), src, "--output", dst,
               "--model_dir", os.path.dirname(paths.model("seedvr2/" + SV_DIT)), "--dit_model", SV_DIT,
               "--resolution", str(short), "--batch_size", "1", "--color_correction", "lab"]
        gi = paths.gpu_info()
        if out_px > 2.5e6 or (gi["backend"] == "cuda" and gi["vram_gb"] < 20):
            cmd += ["--vae_encode_tiled", "--vae_decode_tiled"]
        if gi["backend"] == "cuda" and gi["vram_gb"] < 16:  # card 8–12GB: đổi khối DiT qua RAM
            cmd += ["--blocks_to_swap", "32" if gi["vram_gb"] < 10 else "16", "--dit_offload_device", "cpu"]
            if gi["vram_gb"] < 10:
                cmd += ["--swap_io_components", "--vae_offload_device", "cpu"]
        env = {**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "1", "PYTHONUNBUFFERED": "1",
               "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}  # log có emoji: Windows mặc định cp1252 sẽ lỗi
        kw = {"creationflags": 0x08000000} if paths.IS_WIN else {}  # CREATE_NO_WINDOW: không bật cửa sổ đen
        tail = []
        with _sv_lock:
            p = subprocess.Popen(cmd, cwd=td, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding="utf-8", errors="replace", bufsize=1, **kw)
            for line in p.stdout:
                tail = (tail + [line.rstrip()])[-30:]
                if progress:
                    for key, v in _PHASES:
                        if key in line:
                            progress(v)
            code = p.wait()
        if code != 0 or not os.path.exists(dst):
            raise RuntimeError("SeedVR2 lỗi: " + " | ".join(x for x in tail[-6:] if x.strip()))
        out = np.asarray(Image.open(dst).convert("RGB"))
    # đúng kích thước mong muốn (SeedVR2 làm tròn theo bội số của 2/16)
    ow, oh = int(round(w * scale)), int(round(h * scale))
    if out.shape[1] != ow or out.shape[0] != oh:
        out = cv2.resize(out, (ow, oh), interpolation=cv2.INTER_AREA if out.shape[1] > ow else cv2.INTER_CUBIC)
    if img.shape[2] == 4:
        a = cv2.resize(img[..., 3], (ow, oh), interpolation=cv2.INTER_CUBIC)
        out = np.dstack([out, a])
    if progress:
        progress(1.0)
    return out
