"""Đường dẫn dữ liệu, mô hình và chọn thiết bị tính toán cho macOS / Windows.

Mô hình nằm theo cấu trúc của kho Hugging Face (background/, inpaint/, face/, upscale/, seedvr2/):
- Windows: %LOCALAPPDATA%\\RetouchAI\\models (bộ cài nhẹ, mô hình tải về lần đầu chạy)
- macOS:   ~/Library/Application Support/RetouchAI/models
- Bản cũ có sẵn mô hình trong thư mục app (models/...) vẫn dùng được (đường dẫn cũ).
Có thể đổi bằng biến môi trường RETOUCHAI_MODELS.
"""
from __future__ import annotations

import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
IS_WIN = sys.platform == "win32"
IS_MAC = sys.platform == "darwin"

if IS_WIN:
    DATA_DIR = os.path.join(os.environ.get("LOCALAPPDATA") or os.path.expanduser("~\\AppData\\Local"), "RetouchAI")
elif IS_MAC:
    DATA_DIR = os.path.expanduser("~/Library/Application Support/RetouchAI")
else:
    DATA_DIR = os.path.join(os.environ.get("XDG_DATA_HOME") or os.path.expanduser("~/.local/share"), "RetouchAI")
MODELS_DIR = os.environ.get("RETOUCHAI_MODELS") or os.path.join(DATA_DIR, "models")
os.makedirs(DATA_DIR, exist_ok=True)

# Vị trí cũ (bản macOS đóng gói sẵn mô hình trong app)
_LEGACY = {
    "background/": "models/",
    "inpaint/": "models/",
    "face/": "models/",
    "upscale/": "models/sr/",
    "seedvr2/": "models/seedvr2/",
}


def model(rel: str) -> str:
    """Đường dẫn tuyệt đối của tệp mô hình `rel` (vd 'upscale/GFPGANv1.4.pth').
    Trả vị trí đang có tệp; chưa có thì trả vị trí sẽ tải về."""
    cands = [os.path.join(MODELS_DIR, rel)]
    if os.environ.get("RETOUCHAI_NO_LEGACY"):  # để thử luồng tải mô hình từ đầu
        return os.path.abspath(cands[0])
    cands.append(os.path.join(ROOT, "models", rel))
    for pre, old in _LEGACY.items():
        if rel.startswith(pre):
            cands.append(os.path.join(ROOT, old, rel[len(pre):]))
    for c in cands:
        if os.path.exists(c):
            return os.path.abspath(c)
    return os.path.abspath(cands[0])


def has(rel: str) -> bool:
    return os.path.exists(model(rel))


# ------------------------------------------------------------------ thiết bị
_dev = None


def torch_device():
    """GPU NVIDIA (CUDA) > GPU Apple (MPS) > CPU."""
    global _dev
    if _dev is None:
        import torch
        if torch.cuda.is_available():
            _dev = torch.device("cuda")
        elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            _dev = torch.device("mps")
        else:
            _dev = torch.device("cpu")
    return _dev


def gpu_info() -> dict:
    """Thông tin GPU cho giao diện (không nạp torch nếu chưa cần thì vẫn chấp nhận được: ~1 giây)."""
    try:
        import torch
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            return {"backend": "cuda", "name": p.name, "vram_gb": round(p.total_memory / 2**30, 1)}
        if torch.backends.mps.is_available():
            import psutil
            return {"backend": "mps", "name": "Apple GPU", "vram_gb": round(psutil.virtual_memory().total / 2**30, 1)}
    except Exception:
        pass
    return {"backend": "cpu", "name": "CPU", "vram_gb": 0}


def ort_session(path: str):
    """onnxruntime: CUDA > DirectML (mọi GPU trên Windows) > CPU. Lỗi GPU thì lùi về CPU."""
    import onnxruntime as ort
    avail = ort.get_available_providers()
    prefs = [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider") if p in avail]
    so = ort.SessionOptions()
    if prefs:
        try:
            if "DmlExecutionProvider" in prefs:  # DirectML yêu cầu tắt chạy song song bộ nhớ
                so.enable_mem_pattern = False
                so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            return ort.InferenceSession(path, so, providers=prefs + ["CPUExecutionProvider"])
        except Exception as e:
            print("GPU provider failed, using CPU:", e, flush=True)
    return ort.InferenceSession(path, providers=["CPUExecutionProvider"])


def reveal(path: str):
    """Mở thư mục (chọn sẵn tệp nếu là tệp) trong Finder / Explorer."""
    import subprocess
    if IS_WIN:
        if os.path.isdir(path):
            os.startfile(path)  # noqa
        else:
            subprocess.Popen(["explorer", "/select,", os.path.normpath(path)])
    elif IS_MAC:
        subprocess.Popen(["open", path if os.path.isdir(path) else os.path.dirname(path)])
    else:
        subprocess.Popen(["xdg-open", path if os.path.isdir(path) else os.path.dirname(path)])
