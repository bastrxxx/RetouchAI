"""RetouchAI backend: FastAPI phục vụ giao diện editor + API xử lý ảnh."""
from __future__ import annotations

import io
import json
import os
import threading
import time
import sys
import uuid

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel

from engine import pipeline
from engine import upscale as UP

ROOT = os.path.dirname(os.path.abspath(__file__))
from engine import paths as PATHS
DATA_DIR = PATHS.DATA_DIR
PRESETS_FILE = os.path.join(DATA_DIR, "presets.json")
DEFAULT_EXPORT = os.path.expanduser("~/Pictures/RetouchAI")
PREVIEW_SIDE = 1600
THUMB_SIDE = 240
RAW_EXT = {".cr2", ".cr3", ".nef", ".arw", ".dng", ".raf", ".orf", ".rw2", ".pef", ".srw"}

os.makedirs(DATA_DIR, exist_ok=True)
app = FastAPI(title="RetouchAI")


# ---------------------------------------------------------------- ảnh trong bộ nhớ
class Img:
    def __init__(self, name, path, full):
        self.id = uuid.uuid4().hex[:12]
        self.name, self.path = name, path
        self.full = full
        self._full_loaded = full is not None
        h, w = full.shape[:2]
        s = min(1.0, PREVIEW_SIDE / max(h, w))
        self.preview = full if s == 1 else np.asarray(
            Image.fromarray(full).resize((round(w * s), round(h * s)), Image.LANCZOS))
        t = Image.fromarray(self.preview)
        t.thumbnail((THUMB_SIDE, THUMB_SIDE), Image.LANCZOS)
        self.thumb = _jpeg(np.asarray(t), 85)
        self.orig_jpeg = _jpeg(self.preview, 92)
        self.w, self.h = w, h


IMAGES: dict[str, Img] = {}
BG_IMAGES: dict[str, np.ndarray] = {}


def _jpeg(arr, q=90):
    b = io.BytesIO()
    Image.fromarray(arr).save(b, "JPEG", quality=q)
    return b.getvalue()


def _load(data: bytes | None, name: str, path: str | None = None) -> np.ndarray:
    ext = os.path.splitext(name)[1].lower()
    if ext in RAW_EXT:
        import rawpy
        with (rawpy.imread(path) if path else rawpy.imread(io.BytesIO(data))) as raw:
            return raw.postprocess(use_camera_wb=True, no_auto_bright=False, output_bps=8)
    im = Image.open(path) if path else Image.open(io.BytesIO(data))
    im = ImageOps.exif_transpose(im)
    return np.asarray(im.convert("RGB"))


def _info(im: Img):
    return {"id": im.id, "name": im.name, "w": im.w, "h": im.h}


def _get(i) -> Img:
    if i not in IMAGES:
        raise HTTPException(404, "Không tìm thấy ảnh")
    return IMAGES[i]


# ---------------------------------------------------------------- nhập ảnh
@app.post("/api/import")
async def import_files(files: list[UploadFile] = File(...)):
    out = []
    for f in files:
        try:
            im = Img(f.filename, None, _load(await f.read(), f.filename))
            IMAGES[im.id] = im
            out.append(_info(im))
        except Exception as e:  # file hỏng / không hỗ trợ
            out.append({"error": f"{f.filename}: {e}"})
    return out


class Paths(BaseModel):
    paths: list[str]


@app.post("/api/import_paths")
def import_paths(p: Paths):
    out = []
    for path in p.paths:
        try:
            im = Img(os.path.basename(path), path, _load(None, path, path))
            IMAGES[im.id] = im
            out.append(_info(im))
        except Exception as e:
            out.append({"error": f"{os.path.basename(path)}: {e}"})
    return out


@app.delete("/api/images/{i}")
def remove_image(i: str):
    IMAGES.pop(i, None)
    return {"ok": True}


@app.get("/api/thumb/{i}")
def thumb(i: str):
    return Response(_get(i).thumb, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/original/{i}")
def original(i: str):
    return Response(_get(i).orig_jpeg, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/analyze/{i}")
def analyze(i: str):
    return pipeline.analyze(_get(i).preview)


@app.post("/api/bg_image")
async def bg_image(file: UploadFile = File(...)):
    k = uuid.uuid4().hex[:10]
    BG_IMAGES[k] = _load(await file.read(), file.filename)
    return {"id": k}


# ---------------------------------------------------------------- render preview
class RenderReq(BaseModel):
    id: str
    settings: dict = {}


@app.post("/api/render")
def render(r: RenderReq):
    im = _get(r.id)
    t = time.time()
    out = pipeline.render(im.preview, r.settings, BG_IMAGES.get(r.settings.get("bg_image_id")))
    hdr = {"X-Render-Ms": str(int((time.time() - t) * 1000))}
    if out.shape[2] == 4:
        b = io.BytesIO()
        Image.fromarray(out).save(b, "PNG", compress_level=1)
        return Response(b.getvalue(), media_type="image/png", headers=hdr)
    return Response(_jpeg(out, 90), media_type="image/jpeg", headers=hdr)


# ---------------------------------------------------------------- xuất ảnh (job nền)
class ExportItem(BaseModel):
    id: str
    settings: dict = {}


class ExportReq(BaseModel):
    items: list[ExportItem]
    format: str = "jpg"
    quality: int = 95
    long_side: int = 0
    folder: str = ""
    suffix: str = "_retouch"


JOBS: dict[str, dict] = {}


def _export_job(jid, req: ExportReq):
    job = JOBS[jid]
    folder = os.path.expanduser(req.folder or DEFAULT_EXPORT)
    os.makedirs(folder, exist_ok=True)
    job["folder"] = folder
    for n, it in enumerate(req.items):
        try:
            im = _get(it.id)
            full = im.full
            job["stage"] = "render"; job["pct"] = 0
            out = pipeline.render(full, it.settings, BG_IMAGES.get(it.settings.get("bg_image_id")))
            sc = float(it.settings.get("upscale") or 0)
            if sc > 1 and UP.available():
                job["stage"] = "upscale"
                from engine import face as FACE
                faces = FACE.detect_faces(np.ascontiguousarray(out[..., :3])) \
                    if float(it.settings.get("up_face") or 0) > 0 and not _use_diffusion(it.settings) else []
                out = _do_upscale(im, out, it.settings, sc, faces, lambda v: job.__setitem__("pct", round(v, 3)))
            pil = Image.fromarray(out)
            if req.long_side and max(pil.size) > req.long_side:
                pil.thumbnail((req.long_side, req.long_side), Image.LANCZOS)
            base = os.path.splitext(im.name)[0] + req.suffix
            fmt = req.format.lower()
            if out.shape[2] == 4 and fmt == "jpg":
                fmt = "png"  # nền trong suốt bắt buộc PNG
            path = os.path.join(folder, f"{base}.{ 'tif' if fmt == 'tiff' else fmt}")
            if fmt == "jpg":
                pil.convert("RGB").save(path, "JPEG", quality=req.quality, subsampling=0)
            elif fmt == "png":
                pil.save(path, "PNG", compress_level=3)
            else:
                pil.save(path, "TIFF", compression="tiff_lzw")
            job["files"].append(path)
        except Exception as e:
            job["errors"].append(f"{it.id}: {e}")
        job["done"] = n + 1
    job["finished"] = True


@app.post("/api/export")
def export(req: ExportReq):
    jid = uuid.uuid4().hex[:8]
    JOBS[jid] = {"stage": "", "pct": 0, "total": len(req.items), "done": 0, "files": [], "errors": [], "finished": False, "folder": ""}
    threading.Thread(target=_export_job, args=(jid, req), daemon=True).start()
    return {"job": jid}


@app.get("/api/export/{jid}")
def export_status(jid: str):
    if jid not in JOBS:
        raise HTTPException(404)
    return JOBS[jid]


# ---------------------------------------------------------------- upscale AI: thông tin + xem thử
def _assess(im):
    if not hasattr(im, "up_assess"):  # đánh giá trên ảnh gốc (trước khi làm mịn da) cho chính xác
        im.up_assess = UP.assess(im.full)
    return im.up_assess


def _up_model(im, st):
    m = st.get("up_mode")
    return m if m in UP.MODELS else _assess(im)["model"]


def _use_diffusion(st):
    return (st.get("up_engine") or "diffusion") == "diffusion" and UP.diffusion_available() and UP.diffusion_usable()


def _do_upscale(im, img, st, sc, faces, progress=None):
    if _use_diffusion(st):
        return UP.upscale_diffusion(img, sc, progress)
    return UP.upscale(img, sc, _up_model(im, st), float(st.get("up_face") or 0), faces, progress=progress)


@app.get("/api/upscale_info/{i}")
def upscale_info(i: str):
    im = _get(i)
    _assess(im)
    return {"available": UP.available(), **im.up_assess,
            "sec2": UP.seconds_estimate(im.h, im.w), "max2": UP.plan(im.h, im.w, 2), "max4": UP.plan(im.h, im.w, 4),
            "diffusion": UP.diffusion_available() and UP.diffusion_usable(),
            "diffusion_installed": UP.diffusion_available(), "gpu": _gpu(),
            "dsec2": UP.diffusion_seconds(im.h, im.w, 2), "dsec4": UP.diffusion_seconds(im.h, im.w, 4),
            "dmax2": UP.diffusion_plan(im.h, im.w, 2), "dmax4": UP.diffusion_plan(im.h, im.w, 4)}


class UpPreview(BaseModel):
    id: str
    settings: dict = {}
    x: float = 0.5
    y: float = 0.5


@app.post("/api/upscale_preview")
def upscale_preview(r: UpPreview):
    """Xem thử upscale trên một vùng nhỏ của ảnh (đã áp chỉnh sửa màu/da ở độ phân giải gốc nếu ảnh nhỏ)."""
    import base64
    im = _get(r.id)
    st = r.settings
    sc = float(st.get("upscale") or 0) or 4
    src = im.full
    if src is im.preview:  # ảnh nhỏ: xem thử đúng ảnh đã chỉnh
        out = pipeline.render(im.preview, st, BG_IMAGES.get(st.get("bg_image_id")))[..., :3]
    else:  # ảnh lớn: xem thử chất lượng upscale trên ảnh gốc
        out = src
    h, w = out.shape[:2]
    S_ = min(int(680 / sc) // 8 * 8, h, w)  # kết quả ~680px: hiển thị gần đúng 1:1
    cx, cy = int(np.clip(r.x * w, S_ / 2, w - S_ / 2)), int(np.clip(r.y * h, S_ / 2, h - S_ / 2))
    crop = np.ascontiguousarray(out[cy - S_ // 2:cy - S_ // 2 + S_, cx - S_ // 2:cx - S_ // 2 + S_])
    from engine import face as FACE
    face = float(st.get("up_face") or 0)
    diff = _use_diffusion(st)
    faces = []
    if face > 0 and not diff:  # điểm mốc trên toàn ảnh rồi dời về vùng cắt (mặt bị cắt dở vẫn phục dựng được)
        for fc in FACE.detect_faces(np.ascontiguousarray(out)):
            faces.append(FACE.Face(fc.pts - np.array([cx - S_ // 2, cy - S_ // 2], np.float32)))
    t = time.time()
    which = "diffusion" if diff else _up_model(im, st)
    ai = _do_upscale(im, crop, st, sc, faces)
    ms = int((time.time() - t) * 1000)
    bic = np.asarray(Image.fromarray(crop).resize((ai.shape[1], ai.shape[0]), Image.BICUBIC))
    enc = lambda a: "data:image/png;base64," + base64.b64encode(_png(a)).decode()
    return {"before": enc(bic), "after": enc(ai), "ms": ms, "model": which, "size": ai.shape[1], "src": S_}


def _png(a):
    b = io.BytesIO()
    Image.fromarray(a).save(b, "PNG", compress_level=1)
    return b.getvalue()


@app.post("/api/reveal")
def reveal(p: Paths):
    for path in p.paths[:1]:
        if os.path.exists(path):
            PATHS.reveal(path)
    return {"ok": True}


@app.get("/api/config")
def config():
    from engine import background as BG
    return {"default_export": DEFAULT_EXPORT, "defaults": pipeline.DEFAULTS, "platform": sys.platform,
            "bg_models": {m: BG.available(m) or m == "birefnet-hr-matting" for m in BG.MODELS.values()}}


# ---------------------------------------------------------------- tải mô hình (lần đầu / khi cần)
@app.get("/api/models")
def models_status():
    from engine import models_dl as DL
    return {**DL.status(), "gpu": _gpu()}


class DlReq(BaseModel):
    groups: list[str]


@app.post("/api/models/download")
def models_download(r: DlReq):
    from engine import models_dl as DL
    ok = DL.start(r.groups)
    if ok and "core" in r.groups:
        threading.Thread(target=_warm_after_download, daemon=True).start()
    return {"started": ok}


def _warm_after_download():
    from engine import models_dl as DL
    while DL.STATE["running"]:
        time.sleep(1)
    if DL.status()["groups"]["core"]["installed"]:
        warmup()


_GPU = None


def _gpu():
    global _GPU
    if _GPU is None:
        _GPU = PATHS.gpu_info()
    return _GPU


# ---------------------------------------------------------------- preset người dùng
def _read_presets():
    try:
        with open(PRESETS_FILE) as f:
            return json.load(f)
    except Exception:
        return []


@app.get("/api/presets")
def get_presets():
    return _read_presets()


class Preset(BaseModel):
    name: str
    settings: dict


@app.post("/api/presets")
def save_preset(p: Preset):
    items = [x for x in _read_presets() if x["name"] != p.name] + [{"name": p.name, "settings": p.settings}]
    with open(PRESETS_FILE, "w") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
    return items


@app.delete("/api/presets/{name}")
def delete_preset(name: str):
    items = [x for x in _read_presets() if x["name"] != name]
    with open(PRESETS_FILE, "w") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
    return items


# ---------------------------------------------------------------- khởi động
def warmup():
    """Nạp trước mô hình tách nền + biên dịch numba để lần dùng đầu nhanh hơn."""
    from engine import models_dl as DL
    if not DL.status()["groups"]["core"]["installed"]:
        return  # chưa tải mô hình: giao diện sẽ hiện màn hình tải
    try:
        from engine import background as BG
        BG._session("birefnet-matting" if BG.available("birefnet-matting") else "birefnet-portrait")
        a = np.zeros((64, 64), np.float32)
        a[16:48, 16:48] = 1
        img = (np.random.rand(64, 64, 3) * 255).astype(np.uint8)
        BG.estimate_foreground(img, a)
        BG.refine_alpha(img, cv2.GaussianBlur(a, (0, 0), 3))  # biên dịch numba của closed-form matting
        from engine import inpaint as IP
        IP._session()
    except Exception as e:
        print("warmup failed:", e, flush=True)


@app.get("/")
def index():
    return FileResponse(os.path.join(ROOT, "static", "index.html"), headers={"Cache-Control": "no-store"})


app.mount("/static", StaticFiles(directory=os.path.join(ROOT, "static")), name="static")
