"""Kiểm tra từng tính năng AI có chạy được trên máy này không (tệp mô hình đủ + chạy thử trên ảnh rất nhỏ).

Mỗi tab trong giao diện gọi /api/check/<tính năng>: OK -> dùng bình thường; lỗi -> hiện lý do + nút "Tải lại"
(kiểm tra SHA-256, xoá tệp hỏng, tải lại phần thiếu rồi khởi động lại app).
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import time
import traceback

import numpy as np

from . import models_dl as DL
from . import paths

_lock = threading.Lock()
_cache: dict[str, dict] = {}


def _img(n=96):
    rng = np.random.default_rng(0)
    a = np.full((n, n, 3), 128, np.uint8)
    a[n // 4:3 * n // 4, n // 4:3 * n // 4] = (200, 160, 140)
    return np.clip(a.astype(int) + rng.integers(-10, 10, a.shape), 0, 255).astype(np.uint8)


def _bg():
    from . import background as BG
    m = "birefnet-matting" if BG.available("birefnet-matting") else "birefnet-portrait"
    a = BG.predict_alpha(_img(), m)
    assert a.shape[:2] == (96, 96)


def _inpaint():
    from . import inpaint as IP
    mask = np.zeros((96, 96), np.uint8); mask[40:56, 40:56] = 255
    IP._lama(_img(), mask)


def _upscale():
    from . import upscale as UP
    out = UP.upscale(_img(48), 2, "auto", 0.0, [])
    assert out.shape[0] >= 90


def _seedvr2():
    from . import upscale as UP
    py = sys.executable
    if paths.IS_WIN and py.lower().endswith("pythonw.exe"):
        py = py[:-len("pythonw.exe")] + "python.exe"
    code = "import sys, os; sys.path.insert(0, os.getcwd()); import src.utils.downloads, src.core.model_loader"
    kw = {"creationflags": 0x08000000} if paths.IS_WIN else {}
    r = subprocess.run([py, "-c", code], cwd=UP.SV_DIR, capture_output=True, text=True, encoding="utf-8",
                       errors="replace", timeout=300, env={**os.environ, "PYTHONUTF8": "1"}, **kw)
    if r.returncode:
        raise RuntimeError((r.stderr or r.stdout).strip().splitlines()[-1][:300])


def _codeformer():
    from . import restore as R
    R._cf_run(np.full((512, 512, 3), 0.5, np.float32), 0.5)


def _maxim():
    from . import restore as R
    R.maxim(_img(64), "denoise")


def _color():
    from . import autocolor as AC
    AC.auto_lut(_img(), "a")


def _relight():
    from . import relight as RL
    if RL.usable():
        RL._load()  # nạp mô hình (GPU); chạy thật mất vài chục giây nên không chạy thử


# tính năng -> (nhóm mô hình, hàm chạy thử, tên hiển thị)
FEATURES = {
    "background": ("core", _bg, "Tách nền"),
    "remove": ("core", _inpaint, "Xoá vật thể (LaMa)"),
    "upscale": ("core", _upscale, "Upscale nhanh (DAT2)"),
    "seedvr2": ("seedvr2", _seedvr2, "Upscale tạo chi tiết (SeedVR2)"),
    "codeformer": ("codeformer", _codeformer, "Phục hồi khuôn mặt (CodeFormer)"),
    "maxim": ("maxim", _maxim, "Phục hồi ảnh (MAXIM)"),
    "color": ("color", _color, "Màu tự động AI"),
    "relight": ("relight", _relight, "Ánh sáng AI (IC-Light)"),
}


def verify_group(group: str, delete_bad=False) -> list[str]:
    """Kiểm tra SHA-256 mọi tệp của nhóm; trả danh sách tệp thiếu/hỏng (xoá tệp hỏng nếu delete_bad)."""
    bad = []
    for f in DL._files(group):
        p = paths.model(f["path"])
        if not os.path.exists(p) or os.path.getsize(p) != f["size"]:
            bad.append(f["path"])
            if delete_bad and os.path.exists(p) and p.startswith(os.path.abspath(paths.MODELS_DIR)):
                os.remove(p)
            continue
        if f["path"] in DL._verified:
            continue
        if DL._sha(p).hexdigest() != f["sha256"]:
            bad.append(f["path"])
            if delete_bad and p.startswith(os.path.abspath(paths.MODELS_DIR)):
                os.remove(p)
        else:
            DL._verified.add(f["path"])
    return bad


def check(feature: str, force=False) -> dict:
    if feature not in FEATURES:
        return {"ok": False, "error": "không rõ tính năng"}
    with _lock:
        if not force and feature in _cache:
            return _cache[feature]
    group, fn, label = FEATURES[feature]
    t = time.time()
    res = {"feature": feature, "label": label, "group": group, "ok": False, "missing": False, "bad": [], "error": ""}
    try:
        bad = verify_group(group)
        if bad:
            res.update(missing=True, bad=bad, error=f"Thiếu hoặc hỏng {len(bad)} tệp mô hình")
        else:
            fn()
            res["ok"] = True
    except Exception as e:
        traceback.print_exc()
        res["error"] = f"{type(e).__name__}: {e}"[:400]
    res["seconds"] = round(time.time() - t, 1)
    res["cpu_fallback"] = bool(getattr(paths, "_ORT_GPU_BAD", False))
    with _lock:
        _cache[feature] = res
    print(f"check {feature}: {'OK' if res['ok'] else res['error']} ({res['seconds']}s)", flush=True)
    return res


def clear(group: str | None = None):
    with _lock:
        for k in [k for k, v in _cache.items() if group is None or v.get("group") == group]:
            _cache.pop(k, None)
