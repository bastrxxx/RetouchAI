"""RetouchAI backend: FastAPI phục vụ giao diện editor + API xử lý ảnh."""
from __future__ import annotations

import contextvars
import io
import json
import os
import re
import shutil
import threading
import time
import sys
import uuid
from typing import Literal

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps
from pydantic import BaseModel, Field

from engine import pipeline
from engine import share as SH
from engine import upscale as UP

ROOT = os.path.dirname(os.path.abspath(__file__))
from engine import paths as PATHS
DATA_DIR = PATHS.DATA_DIR
PRESETS_FILE = os.path.join(DATA_DIR, "presets.json")
DEFAULT_EXPORT = os.path.expanduser("~/Pictures/V-Creative")
PREVIEW_SIDE = 1600
THUMB_SIDE = 240
RAW_EXT = {".cr2", ".cr3", ".nef", ".arw", ".dng", ".raf", ".orf", ".rw2", ".pef", ".srw"}

os.makedirs(DATA_DIR, exist_ok=True)
EXPORT_TMP = os.path.join(DATA_DIR, "exports")  # ảnh đã xuất chờ thành viên tải về
app = FastAPI(title="V-Creative")
app.add_middleware(SH.LocalGuard)


@app.exception_handler(Exception)
async def _on_error(request, exc):
    """Lỗi xử lý: ghi traceback vào nhật ký và trả lý do ngắn gọn cho giao diện (thay vì '500 Internal Server Error')."""
    import traceback
    tb = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    print(f"ERROR {request.url.path}:\n{tb}", flush=True)
    if SH.REMOTE.get():  # không để lộ đường dẫn trên máy chủ
        return Response(f"Máy chủ gặp lỗi khi xử lý ({type(exc).__name__}). Hãy báo người quản lý máy chủ.",
                        status_code=500, media_type="text/plain; charset=utf-8")
    msg = f"{type(exc).__name__}: {exc}"
    if isinstance(exc, (FileNotFoundError, OSError)) and "models" in str(exc).replace("\\", "/"):
        msg = "Thiếu tệp mô hình AI (tải chưa xong hoặc bị hỏng). Mở tab chức năng và bấm tải lại. " + msg
    return Response(msg[:600], status_code=500, media_type="text/plain; charset=utf-8")


# ---------------------------------------------------------------- ảnh trong bộ nhớ
def _safe_name(name) -> str:
    """Chỉ giữ tên tệp: tên do máy khác gửi lên không được chứa đường dẫn."""
    n = re.split(r"[\\/]", name or "")[-1]
    return re.sub(r'[<>:"|?*\x00-\x1f]', "_", n).lstrip(".")[:150] or "anh.jpg"


class Owned(dict):
    """Ảnh nền / ảnh mẫu theo từng người: khoá là (người dùng, mã ảnh)."""

    def mine(self, k):
        return self.get((SH.USER.get(), k))


class Img:
    def __init__(self, name, path, full):
        self.id = uuid.uuid4().hex
        self.owner, self.used = SH.USER.get(), time.time()
        self.name, self.path = _safe_name(name), path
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
BG_IMAGES = Owned()
REF_IMAGES = Owned()  # ảnh mẫu để lấy màu (đã thu nhỏ)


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
    im = IMAGES.get(i)
    if im is None or im.owner != SH.USER.get():
        raise HTTPException(404, "Ảnh không còn trên máy chủ (đã quá hạn hoặc máy chủ vừa khởi động lại). Hãy nhập lại ảnh."
                            if SH.REMOTE.get() else "Không tìm thấy ảnh")
    im.used = time.time()
    return im


# ---------------------------------------------------------------- giới hạn và dọn ảnh của thành viên
MAX_IMAGES = 60          # số ảnh mở cùng lúc của mỗi thành viên
IDLE_IMAGE = 2 * 3600    # không dùng 2 giờ -> xoá khỏi bộ nhớ
KEEP_EXPORT = 3600       # ảnh đã xuất được giữ 1 giờ để tải về


def _drop(im: Img):
    IMAGES.pop(im.id, None)
    if im.owner:
        pipeline.forget(im.preview)
        pipeline.forget(im.full)


def _check_quota():
    if not SH.REMOTE.get():
        return
    import psutil
    if sum(1 for x in list(IMAGES.values()) if x.owner == SH.USER.get()) >= MAX_IMAGES:
        raise ValueError(f"mỗi người chỉ mở tối đa {MAX_IMAGES} ảnh, hãy gỡ bớt ảnh cũ")
    if psutil.virtual_memory().available < 1.5e9:
        raise ValueError("máy chủ sắp hết bộ nhớ, thử lại sau")


def _wipe_user(uid: str):
    """Xoá mọi dữ liệu tạm của một thành viên."""
    for im in list(IMAGES.values()):
        if im.owner == uid:
            _drop(im)
    for d in (BG_IMAGES, REF_IMAGES):
        for k in [k for k in list(d) if k[0] == uid]:
            d.pop(k, None)
    for jid, j in list(JOBS.items()):
        if j.get("owner") == uid and j["finished"]:
            _drop_job(jid)


def _drop_job(jid):
    JOBS.pop(jid, None)
    shutil.rmtree(os.path.join(EXPORT_TMP, jid), ignore_errors=True)


def _sweep(now=None):
    now = now or time.time()
    busy = {j.get("owner") for j in list(JOBS.values()) if not j["finished"]}  # đang xuất dở: giữ ảnh lại
    alive = set(busy)
    for im in list(IMAGES.values()):
        if im.owner and im.owner not in busy and now - im.used > IDLE_IMAGE:
            _drop(im)
        elif im.owner:
            alive.add(im.owner)
    for d in (BG_IMAGES, REF_IMAGES):
        for k in [k for k in list(d) if k[0] and k[0] not in alive]:
            d.pop(k, None)
    for jid, j in list(JOBS.items()):
        if j.get("owner") and j["finished"] and now - j.get("end", now) > KEEP_EXPORT:
            _drop_job(jid)


def _sweeper():
    while True:
        time.sleep(300)
        try:
            _sweep()
        except Exception as e:
            print("sweep failed:", e, flush=True)


def start_sharing():
    """Gọi khi app khởi động: dọn tệp tạm cũ, mở lại cổng chia sẻ nếu đang bật."""
    shutil.rmtree(EXPORT_TMP, ignore_errors=True)
    threading.Thread(target=_sweeper, daemon=True).start()
    if SH.CONF["enabled"]:
        SH.start(app)


def _thread(fn, *args):
    """Chạy nền nhưng vẫn biết đang làm cho người dùng nào."""
    threading.Thread(target=contextvars.copy_context().run, args=(fn, *args), daemon=True).start()


def _new_job(**kw) -> str:
    jid = uuid.uuid4().hex
    JOBS[jid] = {"owner": SH.USER.get(), "stage": "", "pct": 0, "ahead": 0, "errors": [], "finished": False, **kw}
    return jid


def _job(jid) -> dict:
    j = JOBS.get(jid)
    if j is None or j["owner"] != SH.USER.get():
        raise HTTPException(404, "Không tìm thấy việc này")
    return j


def _allowed(st: dict) -> dict:
    """CodeFormer chỉ được dùng phi thương mại: chủ máy phải bật thì thành viên mới dùng được."""
    if SH.REMOTE.get() and not SH.CONF["codeformer"]:
        st = {**st, "cf_amount": 0}
    return st


def _bg_of(st):
    return BG_IMAGES.mine(st.get("bg_image_id"))


# ---------------------------------------------------------------- nhập ảnh
@app.post("/api/import")
def import_files(files: list[UploadFile] = File(...)):
    out = []
    for f in files:
        try:
            _check_quota()
            im = Img(f.filename, None, _load(f.file.read(), f.filename or ""))
            IMAGES[im.id] = im
            out.append(_info(im))
        except Exception as e:  # file hỏng / không hỗ trợ
            out.append({"error": f"{_safe_name(f.filename)}: {e}"})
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
    im = IMAGES.get(i)
    if im and im.owner == SH.USER.get():
        _drop(im)
    return {"ok": True}


@app.get("/api/thumb/{i}")
def thumb(i: str):
    return Response(_get(i).thumb, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


@app.get("/api/original/{i}")
def original(i: str):
    return Response(_get(i).orig_jpeg, media_type="image/jpeg", headers={"Cache-Control": "private, max-age=3600"})


@app.get("/api/analyze/{i}")
def analyze(i: str):
    im = _get(i)
    with SH.PREVIEW.turn():
        return pipeline.analyze(im.preview)


def _put_small(store: Owned, k, a):
    """Thành viên giữ tối đa 10 ảnh nền / 10 ảnh mẫu, cũ nhất bị bỏ trước."""
    u = SH.USER.get()
    store[(u, k)] = a
    if u:
        for old in [x for x in list(store) if x[0] == u][:-10]:
            store.pop(old, None)


@app.post("/api/bg_image")
def bg_image(file: UploadFile = File(...)):
    k = uuid.uuid4().hex
    _put_small(BG_IMAGES, k, _load(file.file.read(), file.filename or ""))
    return {"id": k}


# ---------------------------------------------------------------- dữ liệu AI theo ảnh (màu tự động, ảnh mẫu, ánh sáng)
def _extras(im: Img, st: dict) -> dict:
    """Tính (và cache trên ảnh) các dữ liệu không phụ thuộc độ phân giải: LUT màu tự động, tham số chuyển màu
    theo ảnh mẫu, bản đồ ánh sáng IC-Light. Dùng chung cho xem trước và xuất ảnh -> kết quả giống nhau."""
    ex = {}
    if float(st.get("auto_color") or 0) > 0:
        from engine import autocolor as AC
        if AC.auto_available():
            exp = st.get("auto_expert") or "a"
            c = im.__dict__.setdefault("auto_luts", {})
            if exp not in c:
                c[exp] = AC.auto_lut(im.preview, exp)
            ex["auto_lut"] = c[exp]
    rid = st.get("ref_id")
    ref = REF_IMAGES.mine(rid) if rid and float(st.get("ref_amount") or 0) > 0 else None
    if ref is not None:
        from engine import autocolor as AC
        meth = st.get("ref_method") or "portrait"
        c = im.__dict__.setdefault("ref_params", {})
        if (rid, meth) not in c:
            c[(rid, meth)] = AC.transfer_fit(im.preview, ref, meth)
        ex["ref"] = c[(rid, meth)]
    rk = st.get("relight_key")
    if rk and float(st.get("relight_amount") or 0) > 0:
        g = im.__dict__.get("relights", {}).get(rk)
        if g is not None:
            ex["relight"] = g
    return ex


@app.post("/api/ref_image")
def ref_image(file: UploadFile = File(...)):
    """Ảnh mẫu để lấy màu: lưu bản thu nhỏ (đủ cho việc khớp màu) + ảnh nhỏ để hiển thị."""
    import base64
    a = _load(file.file.read(), file.filename or "")
    h, w = a.shape[:2]
    s = min(1.0, 768 / max(h, w))
    if s < 1:
        a = np.asarray(Image.fromarray(a).resize((round(w * s), round(h * s)), Image.LANCZOS))
    k = uuid.uuid4().hex
    _put_small(REF_IMAGES, k, a)
    t = Image.fromarray(a)
    t.thumbnail((THUMB_SIDE, THUMB_SIDE), Image.LANCZOS)
    return {"id": k, "thumb": "data:image/jpeg;base64," + base64.b64encode(_jpeg(np.asarray(t), 85)).decode()}


@app.get("/api/ai_info")
def ai_info():
    """Tính năng AI nào dùng được + danh sách lựa chọn cho giao diện."""
    from engine import autocolor as AC, relight as RL, restore as RE
    gpu = _gpu()
    return {
        "gpu": gpu,
        "codeformer": RE.codeformer_available(),
        "codeformer_off": SH.REMOTE.get() and not SH.CONF["codeformer"],
        "maxim": {k: {"label": v, "ok": RE.maxim_available(k)} for k, v in RE.maxim_tasks().items()},
        "auto": AC.auto_available(),
        "experts": AC.auto_experts() if hasattr(AC, "auto_experts") else {"a": "Mặc định"},
        "methods": AC.transfer_methods(),
        "relight": RL.available(), "relight_usable": RL.usable(),
        "relight_presets": {k: v[0] for k, v in RL.presets().items()},
        "relight_dirs": RL.directions(),
        "relight_sec": RL.seconds_estimate() if hasattr(RL, "seconds_estimate") else 60,
    }


class RelightReq(BaseModel):
    id: str
    preset: str
    direction: str = "left"
    seed: int = 12345


def _relight_job(jid, im: Img, r: RelightReq):
    from engine import relight as RL
    job = JOBS[jid]
    try:
        job["stage"] = "queue"
        with SH.HEAVY.turn(job):
            job["stage"] = "alpha"
            alpha = pipeline.fg_alpha(im.preview)
            job["stage"] = "relight"
            g = RL.relight(im.preview, alpha, r.preset, r.direction, seed=r.seed,
                           progress=lambda v: job.__setitem__("pct", round(float(v), 3)))
        key = f"{r.preset}|{r.direction}|{r.seed}"
        im.__dict__.setdefault("relights", {})[key] = g
        job["key"] = key
    except Exception as e:
        import traceback
        traceback.print_exc()
        job["errors"].append(f"Máy chủ gặp lỗi ({type(e).__name__})" if SH.REMOTE.get() else str(e))
    job["end"] = time.time()
    job["finished"] = True


@app.post("/api/relight")
def relight(r: RelightReq):
    im = _get(r.id)
    key = f"{r.preset}|{r.direction}|{r.seed}"
    jid = _new_job(key="")
    if key in im.__dict__.get("relights", {}):
        JOBS[jid].update(finished=True, key=key, pct=1, end=time.time())
    else:
        _thread(_relight_job, jid, im, r)
    return {"job": jid}


def _view(j: dict) -> dict:
    out = {k: v for k, v in j.items() if k != "owner"}
    if SH.REMOTE.get() and "files" in j:  # thành viên chỉ thấy tên tệp, không thấy đường dẫn trên máy chủ
        out.update(files=[os.path.basename(f) for f in j["files"]], folder="")
    return out


@app.get("/api/job/{jid}")
def job_status(jid: str):
    return _view(_job(jid))


# ---------------------------------------------------------------- render preview
class RenderReq(BaseModel):
    id: str
    settings: dict = {}


@app.post("/api/render")
def render(r: RenderReq):
    im = _get(r.id)
    st = _allowed(r.settings)
    me = im.render_seq = object()
    with SH.PREVIEW.turn():
        if im.render_seq is not me:  # đã có yêu cầu mới hơn cho ảnh này: bỏ qua bản cũ, đỡ dồn việc
            raise HTTPException(409, "superseded")
        t = time.time()
        out = pipeline.render(im.preview, st, _bg_of(st), _extras(im, st))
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
    format: Literal["jpg", "png", "tiff"] = "jpg"
    quality: int = Field(95, ge=1, le=100)
    long_side: int = 0
    folder: str = ""
    suffix: str = "_retouch"


JOBS: dict[str, dict] = {}


def _export_one(job, req: ExportReq, im: Img, st: dict, folder: str):
    job["stage"] = "render"
    out = pipeline.render(im.full, st, _bg_of(st), _extras(im, st))
    sc = float(st.get("upscale") or 0)
    if sc > 1 and UP.available():
        job["stage"] = "upscale"
        from engine import face as FACE
        faces = FACE.detect_faces(np.ascontiguousarray(out[..., :3])) \
            if float(st.get("up_face") or 0) > 0 and not _use_diffusion(st) else []
        out = _do_upscale(im, out, st, sc, faces, lambda v: job.__setitem__("pct", round(v, 3)))
    pil = Image.fromarray(out)
    if req.long_side and max(pil.size) > req.long_side:
        pil.thumbnail((req.long_side, req.long_side), Image.LANCZOS)
    base = os.path.splitext(im.name)[0] + req.suffix
    fmt = req.format
    if out.shape[2] == 4 and fmt == "jpg":
        fmt = "png"  # nền trong suốt bắt buộc PNG
    ext = "tif" if fmt == "tiff" else fmt
    path = os.path.join(folder, f"{base}.{ext}")
    if im.owner:  # hai ảnh trùng tên trong cùng một lần xuất: không ghi đè nhau
        k = 2
        while os.path.exists(path):
            path = os.path.join(folder, f"{base}_{k}.{ext}")
            k += 1
    if fmt == "jpg":
        pil.convert("RGB").save(path, "JPEG", quality=req.quality, subsampling=0)
    elif fmt == "png":
        pil.save(path, "PNG", compress_level=3)
    else:
        pil.save(path, "TIFF", compression="tiff_lzw")
    job["files"].append(path)


def _export_job(jid, req: ExportReq):
    job = JOBS[jid]
    remote = SH.REMOTE.get()
    if remote:  # thành viên: lưu tạm trên máy chủ rồi tải về, không chọn được thư mục
        folder, req.suffix = os.path.join(EXPORT_TMP, jid), "_retouch"
    else:
        folder = os.path.expanduser(req.folder or DEFAULT_EXPORT)
    os.makedirs(folder, exist_ok=True)
    job["folder"] = folder
    for n, it in enumerate(req.items):
        im = None
        try:
            im = _get(it.id)
            job["stage"], job["pct"] = "queue", 0
            with SH.HEAVY.turn(job):
                _export_one(job, req, im, _allowed(it.settings), folder)
        except Exception as e:
            print(f"export failed: {type(e).__name__}: {e}", flush=True)
            job["errors"].append(f"{im.name if im else 'Ảnh'}: {type(e).__name__ if remote and im else getattr(e, 'detail', e)}")
        job["done"] = n + 1
    job["end"] = time.time()
    job["finished"] = True


@app.post("/api/export")
def export(req: ExportReq):
    if SH.REMOTE.get() and shutil.disk_usage(DATA_DIR).free < 3e9:
        raise HTTPException(507, "Ổ đĩa máy chủ sắp đầy, chưa xuất ảnh được")
    jid = _new_job(total=len(req.items), done=0, files=[], folder="")
    _thread(_export_job, jid, req)
    return {"job": jid}


@app.get("/api/export/{jid}")
def export_status(jid: str):
    return _view(_job(jid))


@app.get("/api/export/{jid}/file/{n}")
def export_file(jid: str, n: int):
    files = _job(jid).get("files") or []
    if not 0 <= n < len(files) or not os.path.exists(files[n]):
        raise HTTPException(404, "Tệp đã quá hạn tải, hãy xuất lại")
    return FileResponse(files[n], filename=os.path.basename(files[n]), headers={"Cache-Control": "no-store"})


@app.get("/api/export/{jid}/zip")
def export_zip(jid: str):
    import zipfile
    j = _job(jid)
    if not SH.REMOTE.get() or not j["finished"] or not j.get("files"):
        raise HTTPException(404, "Chưa có tệp để tải")
    path = os.path.join(EXPORT_TMP, jid, "V-Creative.zip")
    with _ZIP_LOCK:
        if not os.path.exists(path):
            with zipfile.ZipFile(path + ".part", "w", zipfile.ZIP_STORED) as z:  # ảnh đã nén sẵn
                for f in j["files"]:
                    z.write(f, os.path.basename(f))
            os.replace(path + ".part", path)
    return FileResponse(path, filename="V-Creative.zip", headers={"Cache-Control": "no-store"})


_ZIP_LOCK = threading.Lock()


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
    with SH.PREVIEW.turn():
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
    im = _get(r.id)
    with SH.HEAVY.turn():
        return _upscale_preview(im, _allowed(r.settings), r)


def _upscale_preview(im: Img, st: dict, r: UpPreview):
    import base64
    sc = float(st.get("upscale") or 0) or 4
    src = im.full
    if src is im.preview:  # ảnh nhỏ: xem thử đúng ảnh đã chỉnh
        out = pipeline.render(im.preview, st, _bg_of(st), _extras(im, st))[..., :3]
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
    remote = SH.REMOTE.get()
    return {"remote": remote, "user": SH.user_name(SH.USER.get()) if remote else "",
            "place": None if remote else SH.CONF["place"], "sharing": SH.running() and not remote,
            "max_upload": SH.MAX_UPLOAD if remote else 0,
            "default_export": "" if remote else DEFAULT_EXPORT, "defaults": pipeline.DEFAULTS, "platform": sys.platform,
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


@app.get("/api/check/{feature}")
def feature_check(feature: str, force: int = 0):
    """Tính năng AI có chạy được không (tệp mô hình đủ + chạy thử trên ảnh nhỏ)."""
    from engine import health as H
    res = H.check(feature, bool(force) and not SH.REMOTE.get())
    if SH.REMOTE.get() and not res.get("ok"):
        res = {**res, "error": "Hãy báo người quản lý máy chủ kiểm tra chức năng này."}
    return res


@app.post("/api/models/repair")
def models_repair(r: DlReq):
    """Kiểm tra SHA-256, xoá tệp mô hình hỏng; giao diện tải lại phần thiếu ngay sau đó."""
    from engine import health as H
    from engine import models_dl as DL
    out = {}
    for g in r.groups:
        if g in DL.GROUPS:
            out[g] = H.verify_group(g, delete_bad=True)
            H.clear(g)
    return {"bad": out}


def _warm_after_download():
    from engine import models_dl as DL
    while DL.STATE["running"]:
        time.sleep(1)
    if DL.status()["groups"]["core"]["installed"]:
        warmup()


@app.post("/api/restart")
def restart_app():
    """Khởi động lại app (nạp mô hình vừa tải). Chỉ có tác dụng khi chạy bằng cửa sổ app (desktop.py)."""
    main = sys.modules.get("__main__")
    fn = getattr(main, "restart", None)
    if not fn or "--serve" in sys.argv:
        return {"ok": False}
    threading.Timer(0.5, fn).start()
    return {"ok": True}


_GPU = None


def _gpu():
    global _GPU
    if _GPU is None:
        _GPU = PATHS.gpu_info()
    return _GPU


# ---------------------------------------------------------------- preset người dùng
def _presets_file():
    u = SH.USER.get()  # mã tài khoản do app sinh (chỉ gồm 0-9a-f)
    return os.path.join(DATA_DIR, f"presets-{u}.json") if u else PRESETS_FILE


def _read_presets():
    try:
        with open(_presets_file(), encoding="utf-8") as f:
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
    with open(_presets_file(), "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
    return items


@app.delete("/api/presets/{name}")
def delete_preset(name: str):
    items = [x for x in _read_presets() if x["name"] != name]
    with open(_presets_file(), "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
    return items


# ---------------------------------------------------------------- máy chủ riêng: đăng nhập (phía thành viên)
@app.get("/api/hello")
def hello():
    return {"app": "V-Creative"}


class LoginReq(BaseModel):
    name: str
    password: str


@app.post("/api/login")
def login(r: LoginReq, request: Request):
    if not SH.REMOTE.get():
        raise HTTPException(404)
    try:
        tok = SH.login(r.name, r.password, request.client.host)
    except PermissionError as e:
        raise HTTPException(429, str(e))
    except ValueError as e:
        raise HTTPException(403, str(e))
    res = JSONResponse({"ok": True}, headers={"Cache-Control": "no-store"})
    res.set_cookie(SH.COOKIE, tok, max_age=SH.SESSION_DAYS * 86400, httponly=True, samesite="strict", path="/")
    return res


@app.post("/api/logout")
def logout(request: Request):
    SH.logout(request.cookies.get(SH.COOKIE, ""))
    res = JSONResponse({"ok": True})
    res.delete_cookie(SH.COOKIE, path="/")
    return res


# ---------------------------------------------------------------- máy chủ riêng: quản lý (chỉ chủ máy; Gate chặn từ xa)
def _owner_only():
    if SH.REMOTE.get():
        raise HTTPException(403, "Chỉ chủ máy mới dùng được chức năng này")


def _share_do(fn, *a, **k):
    _owner_only()
    try:
        return fn(*a, **k)
    except ValueError as e:
        raise HTTPException(400, str(e))


@app.get("/api/share")
def share_status():
    return _share_do(SH.status)


class ShareReq(BaseModel):
    enabled: bool | None = None
    port: int | None = None
    codeformer: bool | None = None


@app.post("/api/share")
def share_set(r: ShareReq):
    _share_do(SH.configure, app, r.enabled, r.port, r.codeformer)
    return SH.status()


class NameReq(BaseModel):
    name: str


@app.post("/api/share/users")
def share_add(r: NameReq):
    return _share_do(SH.add_user, r.name)


@app.post("/api/share/users/{uid}/reset")
def share_reset(uid: str):
    return _share_do(SH.reset_password, uid)


@app.delete("/api/share/users/{uid}")
def share_remove(uid: str):
    _owner_only()
    if SH.user_name(uid):
        SH.remove_user(uid)
        _wipe_user(uid)
        try:
            os.remove(os.path.join(DATA_DIR, f"presets-{uid}.json"))
        except OSError:
            pass
    return SH.status()


@app.get("/api/share/qr")
def share_qr(url: str):
    _owner_only()
    m = cv2.QRCodeEncoder.create().encode(url[:200])
    return Response(_png(cv2.cvtColor(cv2.resize(m, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2RGB)),
                    media_type="image/png")


class PlaceReq(BaseModel):
    url: str | None = None
    use: bool = False


@app.post("/api/place")
def set_place(r: PlaceReq):
    """Chọn nơi xử lý. Chỉ chuyển sang máy chủ khi kết nối được."""
    _owner_only()
    url = _share_do(SH.norm_url, r.url) if r.url else None
    if r.use:
        url = url or SH.CONF["place"]["url"]
        if not url or not SH.probe(url):
            raise HTTPException(400, "Không kết nối được máy chủ. Kiểm tra địa chỉ, máy chủ đang bật V-Creative và cùng mạng (hoặc cùng Tailscale).")
    SH.set_place(url, r.use)
    return SH.CONF["place"]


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
