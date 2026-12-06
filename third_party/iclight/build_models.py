"""Build models/relight/ for engine/relight.py (run once, by the developer, not by the app).

Sources (download them first, e.g. with huggingface_hub.hf_hub_download):
  SD1.5 base : stablediffusionapi/realistic-vision-v51 @ 19e3643d7d963c156d01537188ec08f0b79a514a
               (CreativeML OpenRAIL-M)  -> unet/, vae/, text_encoder/, tokenizer/
  IC-Light fc: lllyasviel/ic-light @ 9cad1878695f546a7fb9eaca14e2a89131ba5ffe
               iclight_sd15_fc.safetensors (Apache-2.0)

What it does (same maths as IC-Light gradio_demo.py):
  * widens UNet conv_in from 4 to 8 input channels (extra 4 = VAE latent of the foreground, zero-init),
  * adds the IC-Light offset to every UNet weight (merged = base + offset), saves fp16,
  * copies VAE / text encoder (already fp16) + tokenizer, writes a DPM++ 2M SDE Karras scheduler config.

Usage:
  python third_party/iclight/build_models.py <rv51_dir> <iclight_sd15_fc.safetensors> <out_dir=models/relight>
"""
from __future__ import annotations

import json
import os
import shutil
import sys

import torch
from safetensors.torch import load_file, save_file


def main(src: str, offset_path: str, out: str):
    os.makedirs(out, exist_ok=True)
    # ---- UNet: widen conv_in + merge offset
    base = load_file(os.path.join(src, "unet", "diffusion_pytorch_model.safetensors"))
    off = load_file(offset_path)
    w = base["conv_in.weight"]
    wide = torch.zeros((w.shape[0], 8) + tuple(w.shape[2:]), dtype=w.dtype)
    wide[:, :4] = w
    base["conv_in.weight"] = wide
    assert set(base) == set(off), (set(base) ^ set(off))
    merged = {}
    for k, v in base.items():
        o = off[k]
        assert v.shape == o.shape, (k, v.shape, o.shape)
        merged[k] = (v.float() + o.float()).to(torch.float16).contiguous()
    os.makedirs(os.path.join(out, "unet"), exist_ok=True)
    save_file(merged, os.path.join(out, "unet", "diffusion_pytorch_model.safetensors"), metadata={"format": "pt"})
    cfg = json.load(open(os.path.join(src, "unet", "config.json")))
    cfg["in_channels"] = 8
    json.dump(cfg, open(os.path.join(out, "unet", "config.json"), "w"), indent=2)
    del base, off, merged

    # ---- VAE (fp16 kept), text encoder (fp16), tokenizer: plain copies (cast to fp16 if needed)
    for sub, fn in (("vae", "diffusion_pytorch_model.safetensors"), ("text_encoder", "model.safetensors")):
        os.makedirs(os.path.join(out, sub), exist_ok=True)
        sd = load_file(os.path.join(src, sub, fn))
        if any(v.dtype == torch.float32 for v in sd.values()):
            sd = {k: (v.half() if v.is_floating_point() else v).contiguous() for k, v in sd.items()}
            save_file(sd, os.path.join(out, sub, fn), metadata={"format": "pt"})
        else:
            shutil.copyfile(os.path.join(src, sub, fn), os.path.join(out, sub, fn))
        shutil.copyfile(os.path.join(src, sub, "config.json"), os.path.join(out, sub, "config.json"))
    os.makedirs(os.path.join(out, "tokenizer"), exist_ok=True)
    for fn in ("merges.txt", "special_tokens_map.json", "tokenizer_config.json", "vocab.json"):
        shutil.copyfile(os.path.join(src, "tokenizer", fn), os.path.join(out, "tokenizer", fn))

    # ---- scheduler (IC-Light demo: DPM++ 2M SDE Karras)
    os.makedirs(os.path.join(out, "scheduler"), exist_ok=True)
    json.dump({
        "_class_name": "DPMSolverMultistepScheduler",
        "num_train_timesteps": 1000, "beta_start": 0.00085, "beta_end": 0.012,
        "beta_schedule": "scaled_linear", "algorithm_type": "sde-dpmsolver++",
        "use_karras_sigmas": True, "steps_offset": 1, "prediction_type": "epsilon",
        "solver_order": 2,
    }, open(os.path.join(out, "scheduler", "scheduler_config.json"), "w"), indent=2)

    json.dump({
        "_class_name": "StableDiffusionPipeline",
        "feature_extractor": [None, None], "safety_checker": [None, None], "requires_safety_checker": False,
        "scheduler": ["diffusers", "DPMSolverMultistepScheduler"],
        "text_encoder": ["transformers", "CLIPTextModel"], "tokenizer": ["transformers", "CLIPTokenizer"],
        "unet": ["diffusers", "UNet2DConditionModel"], "vae": ["diffusers", "AutoencoderKL"],
    }, open(os.path.join(out, "model_index.json"), "w"), indent=2)
    print("done ->", out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "models/relight")
