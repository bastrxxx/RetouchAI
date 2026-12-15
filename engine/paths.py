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


_ORT_GPU_BAD = False  # GPU của onnxruntime (DirectML/CUDA) đã lỗi trên máy này -> dùng CPU cho mọi phiên sau


class _SafeSession:
    """Phiên onnxruntime chạy GPU, lỗi khi chạy (vd DirectML chọn nhầm card ảo / thiếu bộ nhớ) thì tự chuyển CPU và chạy lại."""

    def __init__(self, path, sess, gpu):
        self._path, self._sess, self._gpu = path, sess, gpu

    def run(self, *a, **k):
        global _ORT_GPU_BAD
        try:
            return self._sess.run(*a, **k)
        except Exception as e:
            if not self._gpu:
                raise
            print("onnxruntime GPU failed, switching to CPU:", e, flush=True)
            _ORT_GPU_BAD = True
            import onnxruntime as ort
            self._sess = ort.InferenceSession(self._path, providers=["CPUExecutionProvider"])
            self._gpu = False
            return self._sess.run(*a, **k)

    def __getattr__(self, name):
        return getattr(self._sess, name)


def ort_session(path: str):
    """onnxruntime: CUDA > DirectML (mọi GPU trên Windows) > CPU. Lỗi GPU (khi tạo hoặc khi chạy) thì lùi về CPU.
    Đặt RETOUCHAI_ORT_CPU=1 để luôn dùng CPU."""
    import onnxruntime as ort
    avail = ort.get_available_providers()
    prefs = [] if (_ORT_GPU_BAD or os.environ.get("RETOUCHAI_ORT_CPU")) else \
        [p for p in ("CUDAExecutionProvider", "DmlExecutionProvider") if p in avail]
    if prefs:
        try:
            so = ort.SessionOptions()
            if "DmlExecutionProvider" in prefs:  # DirectML yêu cầu tắt chạy song song bộ nhớ
                so.enable_mem_pattern = False
                so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            provs = []
            for p in prefs:
                if p == "DmlExecutionProvider":
                    provs.append((p, {"device_id": _dml_device()}))
                else:
                    provs.append(p)
            sess = ort.InferenceSession(path, so, providers=provs + ["CPUExecutionProvider"])
            gpu = any(p in sess.get_providers() for p in prefs)
            return _SafeSession(path, sess, gpu)
        except Exception as e:
            print("GPU provider failed, using CPU:", e, flush=True)
    return _SafeSession(path, ort.InferenceSession(path, providers=["CPUExecutionProvider"]), False)


_DML_DEV = None


def _dml_device() -> int:
    """Chỉ số card cho DirectML: chọn card thật có nhiều bộ nhớ nhất (bỏ card ảo / Basic Render),
    vd máy có 'StarDesk Virtual Display Adapter' đứng trước RTX 3060."""
    global _DML_DEV
    if _DML_DEV is not None:
        return _DML_DEV
    _DML_DEV = 0
    if not IS_WIN:
        return 0
    try:
        import ctypes
        from ctypes import wintypes

        class DESC(ctypes.Structure):
            _fields_ = [("Description", ctypes.c_wchar * 128), ("VendorId", ctypes.c_uint), ("DeviceId", ctypes.c_uint),
                        ("SubSysId", ctypes.c_uint), ("Revision", ctypes.c_uint), ("DedicatedVideoMemory", ctypes.c_size_t),
                        ("DedicatedSystemMemory", ctypes.c_size_t), ("SharedSystemMemory", ctypes.c_size_t),
                        ("AdapterLuid", ctypes.c_int64), ("Flags", ctypes.c_uint)]

        class GUID(ctypes.Structure):
            _fields_ = [("a", ctypes.c_uint32), ("b", ctypes.c_uint16), ("c", ctypes.c_uint16), ("d", ctypes.c_ubyte * 8)]

        iid = GUID(0x770aae78, 0xf26f, 0x4dba, (ctypes.c_ubyte * 8)(0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87))  # IDXGIFactory1
        fac = ctypes.c_void_p()
        if ctypes.windll.dxgi.CreateDXGIFactory1(ctypes.byref(iid), ctypes.byref(fac)) != 0:
            return 0
        vt = ctypes.cast(ctypes.cast(fac, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
        enum1 = ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p))(vt[12])
        best, best_mem, i = 0, -1, 0
        while True:
            ad = ctypes.c_void_p()
            if enum1(fac, i, ctypes.byref(ad)) != 0:
                break
            avt = ctypes.cast(ctypes.cast(ad, ctypes.POINTER(ctypes.c_void_p))[0], ctypes.POINTER(ctypes.c_void_p))
            d = DESC()
            ctypes.WINFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(DESC))(avt[10])(ad, ctypes.byref(d))  # GetDesc1
            ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(avt[2])(ad)  # Release
            soft = bool(d.Flags & 2)  # DXGI_ADAPTER_FLAG_SOFTWARE
            print(f"DXGI adapter {i}: {d.Description} VRAM={d.DedicatedVideoMemory >> 20}MB{' (software)' if soft else ''}", flush=True)
            if not soft and d.DedicatedVideoMemory > best_mem:
                best, best_mem = i, d.DedicatedVideoMemory
            i += 1
        ctypes.WINFUNCTYPE(ctypes.c_ulong, ctypes.c_void_p)(vt[2])(fac)
        _DML_DEV = best
    except Exception as e:
        print("DXGI enumerate failed:", e, flush=True)
    return _DML_DEV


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
