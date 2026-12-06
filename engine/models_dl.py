"""Tải mô hình AI về máy: lần đầu mở app (nhóm 'core') và khi người dùng bật tính năng nặng ('hr', 'seedvr2').

- Danh sách tệp + SHA-256 nằm sẵn trong app (models_manifest.json) => tệp tải về sai/hỏng/bị tráo đều bị loại.
- Tải tiếp từ chỗ dừng (HTTP Range) khi mất mạng; thử lại nhiều lần; lần lượt thử các nguồn (kho chính -> dự phòng).
- Thêm nguồn dự phòng: biến môi trường RETOUCHAI_MIRRORS="https://may-chu-noi-bo/models/;https://..."
  (mỗi nguồn có cùng cấu trúc thư mục với kho Hugging Face).
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
import urllib.request

from . import paths

MANIFEST = json.load(open(os.path.join(os.path.dirname(__file__), "models_manifest.json"), encoding="utf-8"))
REPO = "jackiekiller/RetouchAI-models"
MIRRORS = [f"https://huggingface.co/{REPO}/resolve/main/"] + [
    m.strip().rstrip("/") + "/" for m in os.environ.get("RETOUCHAI_MIRRORS", "").split(";") if m.strip()]
GROUPS = {
    "core": "Mô hình cơ bản (tách nền, khuôn mặt, cọ xoá, upscale nhanh)",
    "hr": "Tách nền HR 2048 (siêu nét)",
    "seedvr2": "Upscale tạo chi tiết AI (SeedVR2)",
    "codeformer": "Phục hồi khuôn mặt (CodeFormer)",
    "maxim": "Phục hồi ảnh (MAXIM: khử mờ, nhiễu, sương, tăng sáng)",
    "color": "Màu tự động AI (PPR10K)",
    "relight": "Ánh sáng AI (IC-Light)",
}
CHUNK = 1 << 20

_lock = threading.Lock()
STATE = {"running": False, "group": None, "file": "", "done": 0, "total": 0, "speed": 0.0, "error": "", "finished": []}
_verified: set[str] = set()  # tệp đã kiểm tra SHA-256 trong lần chạy này


def _files(group):
    return [f for f in MANIFEST["files"] if f["group"] == group]


def _installed(f) -> bool:
    """Coi là có nếu đúng kích thước (kiểm tra SHA-256 đầy đủ khi vừa tải xong)."""
    p = paths.model(f["path"])
    return os.path.exists(p) and os.path.getsize(p) == f["size"]


def status() -> dict:
    out = {}
    for g, label in GROUPS.items():
        fs = _files(g)
        miss = [f for f in fs if not _installed(f)]
        out[g] = {"label": label, "installed": not miss, "size": sum(f["size"] for f in fs),
                  "missing": sum(f["size"] for f in miss)}
    with _lock:
        st = dict(STATE)
    return {"groups": out, "job": st, "dir": paths.MODELS_DIR}


def _sha(path, upto=None):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(CHUNK * 8), b""):
            h.update(b)
    return h


def _fetch(f, on_bytes):
    """Tải 1 tệp vào MODELS_DIR, tải tiếp nếu có .part, kiểm tra SHA-256. Ném lỗi nếu mọi nguồn đều hỏng."""
    dst = os.path.join(paths.MODELS_DIR, f["path"])
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    part = dst + ".part"
    last = None
    for attempt in range(6):
        for base in MIRRORS:
            try:
                have = os.path.getsize(part) if os.path.exists(part) else 0
                if have > f["size"]:
                    os.remove(part); have = 0
                if have < f["size"]:
                    req = urllib.request.Request(base + f["path"], headers={
                        "User-Agent": "RetouchAI-installer", **({"Range": f"bytes={have}-"} if have else {})})
                    with urllib.request.urlopen(req, timeout=60) as r:
                        if have and r.status != 206:  # nguồn không hỗ trợ tải tiếp -> tải lại từ đầu
                            have = 0
                        on_bytes(have, reset=True)
                        with open(part, "ab" if have else "wb") as out:
                            while True:
                                b = r.read(CHUNK)
                                if not b:
                                    break
                                out.write(b)
                                on_bytes(len(b))
                if os.path.getsize(part) != f["size"]:
                    raise IOError("tải thiếu dữ liệu")
                if _sha(part).hexdigest() != f["sha256"]:
                    os.remove(part)
                    raise IOError("sai mã SHA-256 (tệp hỏng hoặc bị thay đổi)")
                os.replace(part, dst)
                _verified.add(f["path"])
                return
            except Exception as e:  # thử nguồn tiếp theo, rồi thử lại sau
                last = f"{base}: {e}"
        time.sleep(min(30, 2 ** attempt))
    raise RuntimeError(last or "không tải được")


def _run(groups):
    todo = [f for g in groups for f in _files(g) if not _installed(f)]
    total = sum(f["size"] for f in todo)
    with _lock:
        STATE.update(running=True, group=",".join(groups), done=0, total=total, error="", speed=0.0, file="")
    base_done = 0
    t0, b0 = time.time(), 0

    for f in todo:
        cur = {"n": 0}

        def on_bytes(n, reset=False, f=f):
            nonlocal t0, b0
            if reset:
                cur["n"] = n
            else:
                cur["n"] += n
            now = time.time()
            with _lock:
                STATE["done"] = base_done + cur["n"]
                if now - t0 > 1:
                    STATE["speed"] = (STATE["done"] - b0) / (now - t0)
                    t0, b0 = now, STATE["done"]

        with _lock:
            STATE["file"] = f["path"]
        try:
            _fetch(f, on_bytes)
        except Exception as e:
            with _lock:
                STATE.update(running=False, error=f"{f['path']}: {e}")
            return
        base_done += f["size"]
    with _lock:
        STATE.update(running=False, done=total, file="")
        STATE["finished"] = sorted(set(STATE["finished"]) | set(groups))


def start(groups: list[str]) -> bool:
    groups = [g for g in groups if g in GROUPS]
    with _lock:
        if STATE["running"] or not groups:
            return False
    threading.Thread(target=_run, args=(groups,), daemon=True).start()
    return True
