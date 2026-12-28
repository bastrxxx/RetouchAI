"""Pipeline xử lý có cache.

Thứ tự: retouch da -> chi tiết (mắt, răng, môi, hồng hào) -> biến dạng khuôn mặt -> màu cơ bản -> nền.
Phát hiện mặt, mask da và alpha nền chỉ tính một lần cho mỗi ảnh (theo kích thước).
"""
from __future__ import annotations

import hashlib
import json
import threading
from dataclasses import dataclass, field

import numpy as np

from . import background as BG
from . import color as COLOR
from . import face as FACE
from .face import Face as _Face
from . import features as FE
from . import inpaint as IP
from . import reshape as RS
from . import skin as SK

DEFAULTS = {
    # Da
    "smooth": 0.0, "texture": 0.7, "blemish": 0.0, "even_tone": 0.0, "brighten": 0.0, "rosy": 0.0,
    # Mắt / răng / môi
    "dark_circles": 0.0, "eye_brighten": 0.0, "teeth_whiten": 0.0, "lips": 0.0,
    # Khuôn mặt
    "slim": 0.0, "chin": 0.0, "eyes": 0.0, "nose": 0.0,
    # Màu cơ bản
    **COLOR.DEFAULTS,
    # Nền: keep | transparent | color | blur | image
    "bg_mode": "keep", "bg_color": "#ffffff", "bg_blur": 25, "bg_model": "birefnet-matting", "hair_fix": 0.5,
    # Upscale AI (chỉ áp khi xuất ảnh): 0 = tắt, 2 / 4 = hệ số; up_mode auto | clean | real
    # up_engine: diffusion (SeedVR2, tạo chi tiết thật, chậm) | fast (DAT2, nhanh, chỉ làm nét)
    "upscale": 0, "up_engine": "diffusion", "up_mode": "auto", "up_face": 0.7,
    # Phục hồi AI (áp lên ảnh gốc trước mọi bước): MAXIM theo thứ tự các tác vụ, rồi CodeFormer cho khuôn mặt
    "mx_tasks": [], "cf_amount": 0.0, "cf_fidelity": 0.6,
    # Màu AI: tự động (PPR10K, LUT theo ảnh) và lấy màu từ ảnh mẫu (ref_id = ảnh mẫu đã tải lên)
    "auto_color": 0.0, "auto_expert": "a",
    "ref_id": "", "ref_method": "portrait", "ref_amount": 0.8, "ref_keep_luma": False, "ref_skin": 0.5,
    # Ánh sáng AI (IC-Light): relight_key = kết quả đã tạo (preset|hướng|seed), relight_amount = mức áp
    "relight_key": "", "relight_preset": "", "relight_dir": "left", "relight_amount": 1.0, "relight_bg": 0.0,
    # Nét cọ: xoá vật thể (heal) và tinh chỉnh vùng tách nền (keep / erase)
    "strokes": [],
}


@dataclass
class _Entry:
    faces: list
    mask: tuple | None = None  # (roi, skin_mask cắt theo roi) cho cả ảnh
    alpha: dict = field(default_factory=dict)
    fg: dict = field(default_factory=dict)
    heal: tuple = ((), None)
    restored: dict = field(default_factory=dict)  # (mx_tasks[, cf_fidelity]) -> ảnh đã phục hồi
    fixed: dict = field(default_factory=dict)  # (model, hair_fix) -> (alpha, fg) sau khi sửa tóc
    lock: threading.Lock = field(default_factory=threading.Lock)


_cache: dict[str, _Entry] = {}
_cache_lock = threading.Lock()


def _key(rgb: np.ndarray) -> str:
    step = max(1, rgb.size // 2_000_000)
    return hashlib.sha1(rgb.reshape(-1)[::step].tobytes() + str(rgb.shape).encode()).hexdigest()


def _entry(rgb) -> _Entry:
    k = _key(rgb)
    with _cache_lock:
        e = _cache.get(k)
        if e is None:
            if len(_cache) > 48:
                _cache.pop(next(iter(_cache)))
            e = _cache[k] = _Entry(faces=None)
    with e.lock:
        if e.faces is None:
            e.faces = FACE.detect_faces(rgb)
    return e


def forget(rgb):
    """Bỏ dữ liệu đã tính của một ảnh khỏi bộ nhớ (ảnh bị gỡ)."""
    with _cache_lock:
        _cache.pop(_key(rgb), None)


def _hex(c):
    c = (c or "#ffffff").lstrip("#")
    return tuple(int(c[i:i + 2], 16) for i in (0, 2, 4))


def _face_roi(fc, shape, pad=0.6):
    """Hộp bao khuôn mặt nới rộng (đủ cho blur/even tone không bị cắt mép)."""
    h, w = shape[:2]
    p = fc.pts
    x0, y0 = p.min(axis=0)
    x1, y1 = p.max(axis=0)
    m = fc.width * pad
    return (max(0, int(x0 - m)), max(0, int(y0 - m * 1.2)), min(w, int(x1 + m) + 1), min(h, int(y1 + m) + 1))


def _healed(e: _Entry, rgb: np.ndarray, strokes: list, rkey=()) -> np.ndarray:
    """Áp các nét Xoá theo thứ tự; dùng lại kết quả của các nét trước (vẽ thêm nét mới chỉ tốn 1 lần)."""
    if not strokes:
        return rgb
    keys = (json.dumps(rkey),) + tuple(json.dumps(x, sort_keys=True) for x in strokes)
    done, img = e.heal
    if img is None or keys[:len(done)] != done:
        done, img = (), rgb
    if not done:
        done = keys[:1]
    for k, st in zip(keys[len(done):], strokes[len(done) - 1:]):
        img = IP.heal_stroke(img, st)
    e.heal = (keys, img)
    return img


def _hair_zone(shape, faces):
    """Vùng quanh đầu (tóc) được phép sửa; không có mặt -> cả ảnh."""
    h, w = shape[:2]
    if not faces:
        return None
    z = np.zeros((h, w), np.uint8)
    for fc in faces:
        oval = fc.pts[FACE.FACE_OVAL]
        c = oval.mean(axis=0)
        fw = float(oval[:, 0].max() - oval[:, 0].min())
        fh = float(oval[:, 1].max() - oval[:, 1].min())
        import cv2
        cv2.ellipse(z, (int(c[0]), int(c[1] - 0.25 * fh)), (int(fw * 1.1), int(fh * 1.05)), 0, 0, 360, 1, -1)
    return z


def _restore(e: _Entry, rgb: np.ndarray, s: dict):
    """Phục hồi AI trên ảnh gốc: MAXIM (khử mờ/nhiễu/sương…) rồi CodeFormer (khuôn mặt). Có cache theo tham số.
    CodeFormer chạy một lần ở mức 100% rồi trộn theo cf_amount -> kéo thanh trượt tức thì."""
    from . import restore as RE
    tasks = tuple(t for t in (s.get("mx_tasks") or []) if RE.maxim_available(t))
    cf = float(s.get("cf_amount") or 0) if e.faces and RE.codeformer_available() else 0.0
    if not tasks and cf <= 0:
        return rgb, ()
    img = rgb
    for i in range(len(tasks)):
        k = tasks[:i + 1]
        if k not in e.restored:
            e.restored[k] = RE.maxim(img, tasks[i])
        img = e.restored[k]
    if cf <= 0:
        return img, tasks
    fid = round(float(s.get("cf_fidelity") if s.get("cf_fidelity") is not None else 0.5), 2)
    k = (tasks, "cf", fid)
    if k not in e.restored:
        e.restored[k] = RE.restore_faces_cf(img, e.faces, fidelity=fid, amount=1.0)
    out = e.restored[k]
    if cf < 0.999:
        out = (img.astype(np.float32) + (out.astype(np.float32) - img) * cf + 0.5).astype(np.uint8)
    return out, (tasks, round(cf, 3), fid)


def _pre_color(x: np.ndarray, s: dict, ex: dict) -> np.ndarray:
    """Màu AI trước bộ chỉnh màu thủ công: LUT tự động (PPR10K) rồi màu từ ảnh mẫu."""
    from . import autocolor as AC
    a = float(s.get("auto_color") or 0)
    if a > 0 and ex.get("auto_lut") is not None:
        x = AC.apply_lut(x, ex["auto_lut"], a)
    r = float(s.get("ref_amount") or 0)
    if r > 0 and ex.get("ref") is not None:
        x = AC.transfer_apply(x, ex["ref"], r, bool(s.get("ref_keep_luma")),
                              protect_skin=float(s.get("ref_skin") if s.get("ref_skin") is not None else 0.5))
    return x


def _relight(x: np.ndarray, s: dict, ex: dict) -> np.ndarray:
    a = float(s.get("relight_amount") or 0)
    if a > 0 and ex.get("relight") is not None:
        from . import relight as RL
        x = RL.apply_gain(x, ex["relight"], a, background=float(s.get("relight_bg") or 0))
    return x


def fg_alpha(rgb: np.ndarray, model: str = "birefnet-matting") -> np.ndarray:
    """Alpha chủ thể (dùng chung cache với tách nền)."""
    rgb = np.ascontiguousarray(rgb[..., :3])
    e = _entry(rgb)
    if not BG.available(model):
        model = next((m for m in BG.MODELS.values() if BG.available(m)), model)
    with e.lock:
        if model not in e.alpha:
            a0 = BG.refine_alpha(rgb, BG.predict_alpha(rgb, model))
            e.fg[model], e.alpha[model] = BG.estimate_foreground(rgb, a0)
    return e.alpha[model]


def analyze(rgb: np.ndarray) -> dict:
    e = _entry(np.ascontiguousarray(rgb[..., :3]))
    return {"faces": len(e.faces)}


def render(rgb: np.ndarray, s: dict, bg_image: np.ndarray | None = None, extras: dict | None = None) -> np.ndarray:
    """rgb uint8 HxWx3. Trả uint8 RGB, hoặc RGBA khi nền trong suốt.
    extras: dữ liệu AI tính sẵn theo ảnh (server cache): auto_lut, ref (tham số chuyển màu), relight (bản đồ ánh sáng)."""
    ex = extras or {}
    s = {**DEFAULTS, **(s or {})}
    f = lambda k: float(s.get(k) or 0)
    rgb = np.ascontiguousarray(rgb[..., :3])
    e = _entry(rgb)
    faces = e.faces
    strokes = [x for x in (s.get("strokes") or []) if isinstance(x, dict) and x.get("p")]
    with e.lock:
        src, rkey = _restore(e, rgb, s)
        base = _healed(e, src, [x for x in strokes if x.get("m") == "heal"], rkey)

    # Mask da chung cho cả ảnh (mặt, tai, cổ); chỉ xử lý trong hộp bao quanh vùng da
    if faces and e.mask is None:
        full = SK.skin_mask(rgb, faces)
        ys, xs = np.nonzero(full > 0.02)
        boxes = [_face_roi(fc, rgb.shape, 0.25) for fc in faces]
        if len(ys):
            boxes.append((int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1))
        pad = int(max(fc.width for fc in faces) * 0.15)
        h, w = rgb.shape[:2]
        x0 = max(0, min(b[0] for b in boxes) - pad); y0 = max(0, min(b[1] for b in boxes) - pad)
        x1 = min(w, max(b[2] for b in boxes) + pad); y1 = min(h, max(b[3] for b in boxes) + pad)
        e.mask = ((x0, y0, x1, y1), np.ascontiguousarray(full[y0:y1, x0:x1]))
    x = base.astype(np.float32) / 255.0
    if faces:
        (x0, y0, x1, y1), m = e.mask
        sub = [_Face(fc.pts - np.array([x0, y0], np.float32)) for fc in faces]
        crop_u8 = (np.clip(x[y0:y1, x0:x1], 0, 1) * 255 + 0.5).astype(np.uint8)
        out = SK.retouch(crop_u8, sub, f("smooth"), f("texture"), f("blemish"), f("even_tone"),
                         f("brighten"), mask=m)
        if out is not crop_u8:
            x[y0:y1, x0:x1] = out.astype(np.float32) / 255.0
        x[y0:y1, x0:x1] = FE.apply(x[y0:y1, x0:x1], sub, m, s)
    x = _relight(x, s, ex)

    wm = RS.build_warp(rgb.shape, faces, f("slim"), f("chin"), f("eyes"), f("nose"))
    x = wm.apply(x)
    mode = s["bg_mode"]
    x = _pre_color(x, s, ex)
    if mode == "keep":
        x = COLOR.apply(x, s)
        return (np.clip(x, 0, 1) * 255 + 0.5).astype(np.uint8)
    x = COLOR.apply(x, s, with_finish=False)

    model = s["bg_model"]
    with e.lock:
        if model not in e.alpha:
            a0 = BG.refine_alpha(rgb, BG.predict_alpha(rgb, model))
            e.fg[model], e.alpha[model] = BG.estimate_foreground(rgb, a0)
    base_f = base.astype(np.float32) / 255.0
    hk = round(float(s.get("hair_fix") or 0), 2)
    key = (model, hk)
    with e.lock:
        if key not in e.fixed:
            while len(e.fixed) >= 3:  # giữ tối đa 3 mức gần nhất (mỗi mức ~30MB ở preview)
                e.fixed.pop(next(iter(e.fixed)))
            e.fixed[key] = BG.repair_hair(rgb, e.alpha[model], e.fg[model], hk, _hair_zone(rgb.shape, faces))
    a_fix, f_fix = e.fixed[key]
    a0, f0 = IP.apply_mask_strokes(a_fix, f_fix, base_f,
                                   [x for x in strokes if x.get("m") in ("keep", "erase")])
    alpha = wm.apply(a0)
    fg_edge = COLOR.apply(_pre_color(_relight(wm.apply(f0), s, ex), s, ex), s, with_finish=False)
    core = np.clip((alpha - 0.9) / 0.08, 0, 1)[..., None]
    fg = fg_edge * (1 - core) + x * core
    orig = (np.clip(COLOR.apply(_pre_color(_relight(wm.apply(base_f), s, ex), s, ex), s, with_finish=False), 0, 1) * 255).astype(np.uint8) if mode == "blur" else None
    out = BG.composite(fg, alpha, mode, _hex(s["bg_color"]), bg_image, float(s["bg_blur"]), orig)
    if COLOR.finish is not None:
        rgb_out = out[..., :3].astype(np.float32) / 255.0
        fin = COLOR.finish(rgb_out, s)
        if fin is not rgb_out:
            out = out.copy()
            out[..., :3] = (fin * 255 + 0.5).astype(np.uint8)
    return out
