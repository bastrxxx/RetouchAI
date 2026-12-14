"""Đổi ánh sáng chân dung bằng AI: IC-Light "fc" (lllyasviel, Apache-2.0) trên SD1.5 Realistic Vision 5.1.

IC-Light chỉ chạy tốt ở ~512–768px, còn app sửa ảnh độ phân giải cao, nên:
1. Chạy IC-Light trên bản thu nhỏ (cạnh dài ~768, bội số 64), nền thay bằng xám theo alpha BiRefNet của app,
   ánh sáng định hướng bằng latent khởi tạo dạng dải sáng (Trái / Phải / Trên / Dưới / Không) như demo gốc.
2. Không lấy ảnh AI làm kết quả. Chỉ đo "hệ số ánh sáng" = relit / gốc trong không gian tuyến tính:
   độ sáng (log) + màu (log, mượt hơn), làm mượt có trọng số (chỉ người theo alpha, bỏ vùng IC-Light vẽ lại
   chi tiết khác ảnh gốc như mắt/chân mày, loại điểm lệch) => chỉ còn ánh sáng tầng thấp, không còn kết cấu.
3. Phóng hệ số (mượt) lên độ phân giải đầy đủ rồi nhân vào ảnh gốc => mặt, da, lỗ chân lông, tóc giữ nguyên,
   chỉ ánh sáng thay đổi. Trộn bằng alpha gốc từng sợi tóc nên không quầng ở viền tóc; nền giữ nguyên.

API:
    available() / usable() / presets() / directions() / seconds_estimate()
    g = relight(rgb_u8, alpha_f32, preset, direction="left", seed=12345, steps=25, progress=None)
    out = apply_gain(x_f32, g, amount=1.0)          # nhanh, dùng cho thanh trượt
    unload()
"""
from __future__ import annotations

import os
import threading
import time
from dataclasses import dataclass

import cv2
import numpy as np

from . import paths

REL = "relight"  # models/relight/{unet,vae,text_encoder,tokenizer,scheduler}
_FILES = (
    "unet/config.json", "unet/diffusion_pytorch_model.safetensors",
    "vae/config.json", "vae/diffusion_pytorch_model.safetensors",
    "text_encoder/config.json", "text_encoder/model.safetensors",
    "tokenizer/vocab.json", "tokenizer/merges.txt", "tokenizer/tokenizer_config.json",
    "tokenizer/special_tokens_map.json", "scheduler/scheduler_config.json",
)

SUBJECT = "portrait photo of a person, detailed face, natural skin"
A_PROMPT = "best quality"
N_PROMPT = "lowres, bad anatomy, bad hands, cropped, worst quality"

_PRESETS = {
    "soft_studio": ("Ánh sáng studio mềm", "soft studio lighting, softbox, clean light, professional portrait"),
    "window": ("Cửa sổ ánh sáng tự nhiên", "sunshine from window, natural daylight, soft shadows"),
    "golden_hour": ("Nắng hoàng hôn", "golden hour, warm sunset light, sunlight, warm glow"),
    "sunset_sea": ("Hoàng hôn biển", "sunset over sea, orange and pink sky light, warm rim light"),
    "candle": ("Ánh nến ấm", "warm candle light, cozy home atmosphere, dim warm illumination"),
    "neon": ("Đèn neon", "neon light, city at night, pink and blue light"),
    "cyberpunk": ("Cyberpunk RGB", "sci-fi RGB glowing, cyberpunk, magenta and cyan light"),
    "dramatic": ("Sáng tối kịch tính", "dramatic light and shadow, single hard key light, deep shadows, color photo"),
    "window_shadow": ("Bóng đổ rèm cửa", "shadow from window, light and shadow, sunbeam"),
    "cool_moon": ("Ánh trăng lạnh", "cool blue moonlight, night, soft cold light"),
}

_DIRECTIONS = {
    "left": "Từ trái",
    "right": "Từ phải",
    "top": "Từ trên",
    "bottom": "Từ dưới",
    "none": "Tự do (theo mô tả)",
}

_lock = threading.Lock()
_run_lock = threading.Lock()  # một lần khuếch tán tại một thời điểm (GPU dùng chung)
_pipe = None          # dict: tokenizer, text_encoder, vae, unet, scheduler_config, device, dtype
_last_seconds = {}    # {fast: giây} thời gian chạy relight gần nhất (để ước lượng)


# ------------------------------------------------------------------ trạng thái
def model_dir() -> str:
    return os.path.dirname(os.path.dirname(paths.model(REL + "/" + _FILES[0])))


def available() -> bool:
    return all(paths.has(REL + "/" + f) for f in _FILES)


def usable() -> bool:
    """Chỉ bật khi có GPU (CUDA / Apple MPS). CPU: ~3–8 phút mỗi lần, quá chậm cho thao tác tương tác."""
    try:
        return paths.torch_device().type in ("cuda", "mps")
    except Exception:
        return False


def presets() -> dict:
    return dict(_PRESETS)


def directions() -> dict:
    return dict(_DIRECTIONS)


def seconds_estimate(fast: bool = False) -> float:
    """Ước lượng thời gian một lần relight (giây), cộng thời gian nạp mô hình nếu chưa nạp.
    Dùng thời gian đo được lần trước (cùng chế độ) nếu có."""
    load = 0.0 if _pipe is not None else _load_estimate()
    last = _last_seconds.get(bool(fast))
    if last is not None:
        return float(last) + load
    try:
        t = paths.torch_device().type
    except Exception:
        t = "cpu"
    # đo trên M-series 32GB (MPS): ~35 s đủ hai tầng, ~12 s chế độ nhanh; CUDA ước lượng theo RTX 30xx
    run = {"cuda": (10.0, 4.0), "mps": (35.0, 12.0)}.get(t, (420.0, 150.0))[1 if fast else 0]
    return run + load


def _load_estimate() -> float:
    return 10.0


def unload():
    """Giải phóng mô hình (~2.5 GB VRAM/RAM hợp nhất). Lần relight sau sẽ nạp lại (~6–10 s)."""
    global _pipe
    with _run_lock, _lock:
        if _pipe is None:
            return
        dev = _pipe["device"]
        _pipe = None
    import gc
    gc.collect()
    try:
        import torch
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        elif dev.type == "mps":
            torch.mps.empty_cache()
    except Exception:
        pass


def _load():
    global _pipe
    with _lock:
        if _pipe is not None:
            return _pipe
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        import torch
        from diffusers import AutoencoderKL, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTokenizer
        import json

        d = model_dir()
        dev = paths.torch_device()
        dt = torch.float16 if dev.type in ("cuda", "mps") else torch.float32
        # VAE: fp16 SD1.5 VAE có thể tràn số (NaN) khi decode -> bf16 trên CUDA (như demo), fp32 nơi khác.
        if dev.type == "cuda":
            vdt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
        else:
            vdt = torch.float32
        tok = CLIPTokenizer.from_pretrained(os.path.join(d, "tokenizer"), local_files_only=True)
        te = CLIPTextModel.from_pretrained(os.path.join(d, "text_encoder"), torch_dtype=dt,
                                           local_files_only=True).to(dev).eval()
        vae = AutoencoderKL.from_pretrained(os.path.join(d, "vae"), torch_dtype=vdt,
                                            local_files_only=True).to(dev).eval()
        unet = UNet2DConditionModel.from_pretrained(os.path.join(d, "unet"), torch_dtype=dt,
                                                    local_files_only=True).to(dev).eval()
        try:
            if dev.type == "cuda":  # SDPA (flash / mem-efficient) trên CUDA
                from diffusers.models.attention_processor import AttnProcessor2_0
                unet.set_attn_processor(AttnProcessor2_0())
                vae.set_attn_processor(AttnProcessor2_0())
            else:
                # MPS: SDPA tạo nguyên ma trận chú ý (7680² x 8 đầu) -> ~12 GB và chậm hơn.
                # Chia lát theo đầu chú ý: 0.94 s/bước thay vì 1.23 s, bộ nhớ ~4 GB thay vì ~12–16 GB.
                unet.set_attention_slice(4)
        except Exception as e:
            print("relight: attention setup:", e, flush=True)
        sched_cfg = json.load(open(os.path.join(d, "scheduler", "scheduler_config.json"), encoding="utf-8"))
        _pipe = dict(tokenizer=tok, text_encoder=te, vae=vae, unet=unet, sched_cfg=sched_cfg,
                     device=dev, dtype=dt, vdtype=vdt)
        return _pipe


# ------------------------------------------------------------------ khuếch tán (như gradio_demo.py)
def _encode_prompt(P, txt):
    import torch
    tok, te = P["tokenizer"], P["text_encoder"]
    max_len = tok.model_max_length
    chunk = max_len - 2
    ids = tok(txt, truncation=False, add_special_tokens=False)["input_ids"]
    chunks = [[tok.bos_token_id] + ids[i:i + chunk] + [tok.eos_token_id] for i in range(0, max(1, len(ids)), chunk)]
    chunks = [c[:max_len] if len(c) >= max_len else c + [tok.eos_token_id] * (max_len - len(c)) for c in chunks]
    t = torch.tensor(chunks, dtype=torch.int64, device=P["device"])
    return te(t).last_hidden_state  # (n_chunks, 77, 768)


def _encode_pair(P, pos, neg):
    import torch
    c, uc = _encode_prompt(P, pos), _encode_prompt(P, neg)
    n = max(len(c), len(uc))
    c = torch.cat([c] * -(-n // len(c)))[:n]
    uc = torch.cat([uc] * -(-n // len(uc)))[:n]
    return torch.cat(list(c), 0)[None], torch.cat(list(uc), 0)[None]


def _to_t(P, img_u8):
    import torch
    x = torch.from_numpy(np.ascontiguousarray(img_u8)).float() / 127.0 - 1.0
    return x.permute(2, 0, 1)[None].to(P["device"], P["vdtype"])


def _vae_enc(P, img_u8):
    vae = P["vae"]
    return vae.encode(_to_t(P, img_u8)).latent_dist.mode() * vae.config.scaling_factor


def _vae_dec(P, lat):
    vae = P["vae"]
    x = vae.decode(lat.to(P["vdtype"]) / vae.config.scaling_factor).sample
    x = (x[0].permute(1, 2, 0).float().cpu().numpy() * 127.5 + 127.5)
    return np.clip(x, 0, 255).astype(np.uint8)


def _sample(P, cond, uncond, concat, init, strength, steps, cfg, gen, prog):
    """img2img (init != None) hoặc text2img, DPM++ 2M SDE Karras, CFG. Trả latent."""
    import torch
    from diffusers import DPMSolverMultistepScheduler
    from diffusers.utils.torch_utils import randn_tensor

    unet, dev, dt = P["unet"], P["device"], P["dtype"]
    sch = DPMSolverMultistepScheduler.from_config(P["sched_cfg"])
    if init is None:
        n = steps
        sch.set_timesteps(n, device=dev)
        ts = sch.timesteps
        shape = (1, 4) + tuple(concat.shape[2:])
        lat = randn_tensor(shape, generator=gen, device=dev, dtype=torch.float32) * sch.init_noise_sigma
    else:
        n = int(round(steps / strength))
        sch.set_timesteps(n, device=dev)
        t_start = max(n - min(int(n * strength), n), 0)
        ts = sch.timesteps[t_start * sch.order:]
        if hasattr(sch, "set_begin_index"):
            sch.set_begin_index(t_start * sch.order)
        noise = randn_tensor(init.shape, generator=gen, device=dev, dtype=torch.float32)
        lat = sch.add_noise(init.float(), noise, ts[:1].repeat(init.shape[0]))
    emb = torch.cat([uncond, cond]).to(dt)
    cc = torch.cat([concat] * 2).to(dt)
    for i, t in enumerate(ts):
        x = sch.scale_model_input(torch.cat([lat] * 2), t)
        eps = unet(torch.cat([x.to(dt), cc], 1), t, encoder_hidden_states=emb).sample.float()
        e_u, e_c = eps.chunk(2)
        eps = e_u + cfg * (e_c - e_u)
        lat = sch.step(eps, t, lat, generator=gen).prev_sample
        if prog:
            prog(i + 1, len(ts))
    return lat


def _dims(w, h, long_side):
    s = long_side / max(w, h)
    return max(64, int(round(w * s / 64)) * 64), max(64, int(round(h * s / 64)) * 64)


def _grad(direction, W, H):
    if direction == "left":
        g = np.tile(np.linspace(255, 0, W), (H, 1))
    elif direction == "right":
        g = np.tile(np.linspace(0, 255, W), (H, 1))
    elif direction == "top":
        g = np.tile(np.linspace(255, 0, H)[:, None], (1, W))
    elif direction == "bottom":
        g = np.tile(np.linspace(0, 255, H)[:, None], (1, W))
    else:
        return None
    return np.stack([g] * 3, -1).astype(np.uint8)


def _run_iclight(rgb_u8, alpha, prompt, direction, seed, steps, cfg=2.0, lowres=512, highres=768,
                 lowres_denoise=0.9, highres_denoise=0.5, progress=None, fast=False):
    """IC-Light fc hai tầng như demo: ~512px (latent khởi tạo theo hướng sáng) -> ~768px (denoise 0.5).
    Trả (fg_input_u8, relit_u8) ở kích thước tầng cao (bội số 64)."""
    import torch
    P = _load()
    h, w = rgb_u8.shape[:2]
    W1, H1 = _dims(w, h, lowres)
    W2, H2 = _dims(w, h, highres)

    def prep(W, H):
        im = cv2.resize(rgb_u8, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)
        a = cv2.resize(alpha, (W, H), interpolation=cv2.INTER_AREA)[..., None]
        return np.clip(127 + (im - 127) * a, 0, 255).astype(np.uint8)  # nền xám như demo (run_rmbg)

    def n_i2i(strength):
        n = int(round(steps / strength))
        return min(int(n * strength), n)

    n1 = n_i2i(lowres_denoise) if direction in _GRADS else steps
    total = max(1, n1 + (0 if fast else n_i2i(highres_denoise)))
    done = [0]

    def prog(i, n):
        done[0] += 1
        if progress:
            try:
                progress(min(1.0, done[0] / total))
            except Exception:
                pass

    with torch.inference_mode():
        gen = torch.Generator("cpu").manual_seed(int(seed))
        cond, uncond = _encode_pair(P, prompt + ", " + A_PROMPT, N_PROMPT)
        fg1 = prep(W1, H1)
        concat = _vae_enc(P, fg1).to(P["dtype"])
        bg = _grad(direction, W1, H1)
        if bg is None:
            lat = _sample(P, cond, uncond, concat, None, 1.0, steps, cfg, gen, prog)
        else:
            lat = _sample(P, cond, uncond, concat, _vae_enc(P, bg).float(), lowres_denoise, steps, cfg, gen, prog)
        px = _vae_dec(P, lat)
        if fast:  # chỉ một tầng (~512px): nhanh ~2.5 lần, đủ cho hệ số ánh sáng tầng thấp
            return fg1, px
        px = cv2.resize(px, (W2, H2), interpolation=cv2.INTER_LANCZOS4)
        fg2 = prep(W2, H2)
        concat = _vae_enc(P, fg2).to(P["dtype"])
        lat = _sample(P, cond, uncond, concat, _vae_enc(P, px).float(), highres_denoise, steps, cfg, gen, prog)
        out = _vae_dec(P, lat)
    return fg2, out


_GRADS = ("left", "right", "top", "bottom")


# ------------------------------------------------------------------ hệ số ánh sáng
def _lin(x):  # sRGB 0..1 -> tuyến tính
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4).astype(np.float32)


_LUM = np.array([0.2126, 0.7152, 0.0722], np.float32)


def _wblur(x, w, sigma, fallback_sigma):
    """Làm mượt có trọng số (normalized convolution); nơi không có trọng số -> ngoại suy từ vùng rộng."""
    if x.ndim == 3:
        ww = w[..., None]
    else:
        ww = w
    num = cv2.GaussianBlur(x * ww, (0, 0), sigma)
    den = cv2.GaussianBlur(w, (0, 0), sigma)
    numb = cv2.GaussianBlur(x * ww, (0, 0), fallback_sigma)
    denb = cv2.GaussianBlur(w, (0, 0), fallback_sigma)
    if x.ndim == 3:
        den, denb = den[..., None], denb[..., None]
    far = numb / (denb + 1e-6)
    lam = 2e-2
    return (num + lam * far) / (den + lam)


@dataclass
class Gain:
    """Hệ số ánh sáng nhỏ gọn để cache (~1–4 MB + alpha). Ở kích thước làm việc (~768px), mượt không gian:
    lum    = log(gain độ sáng, tuyến tính)            (h, w)    float16
    chroma = log(gain màu từng kênh / gain độ sáng)    (h, w, 3) float16
    alpha  = alpha người (uint8, kích thước alpha đưa vào relight, thường là ảnh gốc)."""
    lum: np.ndarray
    chroma: np.ndarray
    alpha: np.ndarray
    preset: str = ""
    direction: str = ""
    seed: int = 0
    relit_preview: np.ndarray | None = None  # ảnh IC-Light thô (uint8 ~768px) để xem thử / gỡ lỗi

    @property
    def nbytes(self):
        return sum(z.nbytes for z in (self.lum, self.chroma, self.alpha))


def compute_gain(orig_u8, relit_u8, alpha_small):
    """orig/relit: uint8 cùng kích thước (ảnh gốc thu nhỏ có nền thật / ảnh IC-Light), alpha_small float 0..1.
    Trả (lum, chroma) float32: log-gain tuyến tính, đã làm mượt (chỉ ánh sáng tầng thấp, không kết cấu)."""
    h, w = orig_u8.shape[:2]
    L = max(h, w)
    O = orig_u8.astype(np.float32) / 255.0
    Ol, Rl = _lin(O), _lin(relit_u8.astype(np.float32) / 255.0)
    e = 0.01
    Yo, Yr = Ol @ _LUM, Rl @ _LUM
    lum = np.clip(np.log(Yr + e) - np.log(Yo + e), np.log(1 / 40), np.log(4)).astype(np.float32)
    chroma = np.clip(np.log((Rl + e) / (Yr[..., None] + e)) - np.log((Ol + e) / (Yo[..., None] + e)),
                     -1.5, 1.5).astype(np.float32)

    # Trọng số tin cậy:
    #  - chỉ người (alpha lõi), bỏ dải viền;
    #  - giảm ở vùng quá tối / cháy sáng (tỉ lệ nhiễu);
    #  - giảm nơi IC-Light vẽ lại chi tiết khác ảnh gốc (mắt, chân mày, tóc lệch chỗ): so sánh tầng cao.
    a = np.clip(alpha_small, 0, 1).astype(np.float32)
    a_core = cv2.erode(a, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    conf = np.clip(Yo / 0.02, 0.1, 1.0) * np.clip((0.97 - Yo) / 0.1, 0.1, 1.0)
    lo, lr = np.log(Yo + e), np.log(Yr + e)
    s_hp = max(1.0, 0.006 * L)
    hpo = lo - cv2.GaussianBlur(lo, (0, 0), s_hp)
    hpr = lr - cv2.GaussianBlur(lr, (0, 0), s_hp)
    struct = np.exp(-(cv2.GaussianBlur(np.abs(hpr - hpo), (0, 0), s_hp) / 0.25) ** 2)
    wgt = (a_core ** 2 * conf * (0.05 + 0.95 * struct)).astype(np.float32)

    s1, s2 = 0.015 * L, 0.12 * L
    lum_s = _wblur(lum, wgt, s1, s2)
    # vòng 2: loại điểm lệch (robust) rồi làm mượt lại
    w2 = (wgt * np.exp(-((lum - lum_s) / 0.4) ** 2)).astype(np.float32)
    lum_s = _wblur(lum, w2, s1, s2).astype(np.float32)
    # Màu ánh sáng: IC-Light hay đổi luôn màu vật (áo tím -> xám) -> chỉ lấy màu tầng rất thấp, bỏ điểm lệch
    # (áo/vật đổi màu riêng lẻ), giới hạn biên độ để không sinh mảng xanh/tím lạ.
    chroma = np.clip(chroma, -1.0, 1.0)
    c0 = _wblur(chroma, w2, 0.08 * L, 0.2 * L)
    dev = np.sqrt(((chroma - c0) ** 2).sum(-1))
    wc = (w2 * np.exp(-(dev / 0.25) ** 2)).astype(np.float32)
    chroma_s = _wblur(chroma, wc, 0.03 * L, 0.2 * L).astype(np.float32)
    # IC-Light đôi khi vẽ ảnh gần như đen trắng (prompt "low key", "chiaroscuro"...): tỉ lệ màu khi đó chỉ
    # "khử màu" ảnh gốc và gây ám xanh lạ -> giảm truyền màu theo độ bão hoà của ảnh relit so với ảnh gốc.
    sat = lambda Z, Y: np.log((Z + e) / (Y[..., None] + e)).std(-1)
    m_fg = wgt > 0.3 * wgt.max() if wgt.max() > 0 else np.ones_like(wgt, bool)
    s_o = float(np.median(sat(Ol, Yo)[m_fg])) if m_fg.any() else 0.0
    s_r = float(np.median(sat(Rl, Yr)[m_fg])) if m_fg.any() else 0.0
    if s_o > 0.05:
        chroma_s *= float(np.clip(s_r / (0.5 * s_o), 0.0, 1.0))
    return lum_s, chroma_s


def relight(rgb_u8: np.ndarray, alpha_f32: np.ndarray, preset: str, direction: str = "left",
            seed: int = 12345, steps: int = 25, progress=None, prompt: str | None = None,
            fast: bool = False) -> Gain:
    """Chạy IC-Light trên bản thu nhỏ của ảnh, trả hệ số ánh sáng (Gain) để áp lên ảnh gốc bằng apply_gain.
    preset: khoá trong presets() (hoặc prompt tiếng Anh tuỳ ý qua `prompt`). direction: khoá trong directions().
    progress(fraction 0..1) được gọi sau mỗi bước khuếch tán.
    fast=True: bỏ tầng 768px (chỉ ~512px) -> nhanh ~2.5 lần, bóng đổ kém chính xác hơn một chút."""
    t0 = time.time()
    if prompt is None:
        prompt = _PRESETS.get(preset, _PRESETS["soft_studio"])[1]
    direction = direction if direction in _DIRECTIONS else "none"
    h, w = rgb_u8.shape[:2]
    alpha = np.asarray(alpha_f32, dtype=np.float32)
    if alpha.ndim == 3:
        alpha = alpha[..., 0]
    alpha_store = np.clip(alpha * 255 + 0.5, 0, 255).astype(np.uint8)
    # thu nhỏ trước (nhanh); IC-Light chạy ở <= 768px
    s = min(1.0, 1536 / max(h, w))
    small = cv2.resize(rgb_u8, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA) \
        if s < 1 else np.ascontiguousarray(rgb_u8[..., :3])
    asmall = cv2.resize(alpha, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA)
    with _run_lock:
        loaded_before = _pipe is not None
        tl = time.time()
        _load()
        tl = time.time() - tl
        fg, relit = _run_iclight(small, asmall, SUBJECT + ", " + prompt, direction, seed, steps,
                                 progress=progress, fast=fast)
    H2, W2 = relit.shape[:2]
    orig = cv2.resize(small, (W2, H2), interpolation=cv2.INTER_AREA)
    a2 = cv2.resize(asmall, (W2, H2), interpolation=cv2.INTER_AREA)
    lum, ch = compute_gain(orig, relit, a2)
    _last_seconds[bool(fast)] = time.time() - t0 - (0 if loaded_before else tl)
    return Gain(lum=lum.astype(np.float16), chroma=ch.astype(np.float16), alpha=alpha_store,
                preset=preset, direction=direction, seed=int(seed), relit_preview=relit)


def _shoulder(out, x):
    """Vai mềm cho phần bị đẩy quá sáng (tránh cháy cứng), không đụng pixel không bị làm sáng thêm:
    knee = max(0.85, x); out' = min(out,knee) + (1-knee)·t/(1+t), t = max(out-knee,0)/(1-knee).
    Liên tục, đạo hàm 1 tại knee, tiệm cận 1. Xem như ảnh 1 kênh (h x 3w) cho nhanh."""
    h = out.shape[0]
    o1, x1 = out.reshape(h, -1), x.reshape(h, -1)
    knee = cv2.max(x1, 0.85)
    room = cv2.max(cv2.subtract(1.0, knee), 1e-4)
    t = cv2.divide(cv2.max(cv2.subtract(o1, knee), 0.0), room)
    sh = cv2.divide(t, cv2.add(t, 1.0))
    res = cv2.add(cv2.min(o1, knee), cv2.multiply(sh, room))
    return np.clip(res, 0.0, 1.0, out=res).reshape(out.shape)


def apply_gain(x: np.ndarray, gain: Gain, amount: float = 1.0, background: float = 0.0,
               fg: np.ndarray | None = None, alpha: np.ndarray | None = None) -> np.ndarray:
    """Áp ánh sáng mới lên ảnh x (float32 sRGB 0..1, HxWx3, mọi độ phân giải) -> float32 mới (0..1).

    amount: 0 = gốc, 1 = đúng IC-Light, >1 mạnh hơn. background 0..1: mức ánh sáng tràn ra nền (0 = giữ nền).
    fg (tuỳ chọn, khuyên dùng): màu tiền cảnh đã khử nền F (float32 HxWx3, vd từ background.estimate_foreground,
       cùng alpha của nó truyền vào `alpha`). Khi có, pixel viền tóc được tính đúng vật lý
       out = x + alpha·(gain-1)·F  -> chỉ phần tóc được chiếu sáng, phần nền lẫn trong pixel giữ nguyên
       (tránh viền sáng/tối khi tóc nằm trên nền rất sáng hoặc rất tối).
    alpha (tuỳ chọn): alpha float 0..1 hoặc uint8 thay cho alpha lưu trong gain.
    ~0.15–0.3 s cho ảnh 24MP."""
    amount = float(amount)
    if amount == 0:
        return x.copy()
    x = np.ascontiguousarray(x[..., :3], dtype=np.float32)
    h, w = x.shape[:2]
    lum = cv2.resize(gain.lum.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    ch = cv2.resize(gain.chroma.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    al = gain.alpha if alpha is None else alpha
    al = al.astype(np.float32) * (1 / 255.0 if al.dtype == np.uint8 else 1.0)
    if al.ndim == 3:
        al = al[..., 0]
    if al.shape[:2] != (h, w):
        al = cv2.resize(al, (w, h), interpolation=cv2.INTER_LINEAR)
    bg = float(np.clip(background, 0, 1))
    s = amount / 2.2  # gain tuyến tính -> miền sRGB (gamma ~2.2)
    if fg is None:
        # trộn theo alpha từng sợi tóc trong số mũ: out = x · gain^(alpha)
        m = al * (s * (1.0 - bg))
        if bg:
            m += s * bg
        lum = cv2.multiply(lum, m)
        f = cv2.exp(cv2.add(cv2.multiply(ch, cv2.merge([m, m, m])), cv2.merge([lum, lum, lum])))
        return _shoulder(cv2.multiply(x, f), x)
    # có F: out = x + alpha·(f-1)·F  (+ background·(f-1)·(x - alpha·F) cho nền)
    F = np.ascontiguousarray(fg[..., :3], dtype=np.float32)
    if F.shape[:2] != (h, w):
        F = cv2.resize(F, (w, h), interpolation=cv2.INTER_LINEAR)
    # (lưu ý: phép toán OpenCV với số vô hướng chỉ áp kênh 0 của ảnh 3 kênh -> dùng numpy tại chỗ)
    lum *= s
    ch *= s
    f1 = cv2.exp(cv2.add(ch, cv2.merge([lum, lum, lum])))
    f1 -= 1.0  # f - 1
    aF = cv2.multiply(F, cv2.merge([al, al, al]))
    out = cv2.add(x, cv2.multiply(f1, aF))
    if bg:
        t = cv2.multiply(f1, cv2.subtract(x, aF))
        t *= bg
        out = cv2.add(out, t)
    return _shoulder(out, x)
