"""Core generation logic.

CogVideoX-2B uses a *two-stage low-RAM path* (the fix for free Colab T4 crashes):
  1) load only the T5 text encoder, straight onto the GPU, encode the prompt, free it;
  2) load the pipeline WITHOUT the text encoder and denoise using the saved embeddings.
This keeps system RAM around ~5 GB instead of ~14 GB.
"""
from __future__ import annotations

import gc
import os
import time
from pathlib import Path

import torch
from diffusers.utils import export_to_video

from .models import MODELS, DEFAULT_NEGATIVE
from .voice import synthesize, finalize

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)


def _log(msg: str) -> None:
    """Print a status line with RAM/VRAM usage (shows up in the Colab cell output)."""
    ram = vram = ""
    try:
        import psutil

        vm = psutil.virtual_memory()
        ram = f" | RAM {vm.used / 1e9:.1f}/{vm.total / 1e9:.1f} GB"
    except Exception:
        pass
    if torch.cuda.is_available():
        vram = f" | VRAM {torch.cuda.memory_allocated() / 1e9:.1f} GB"
    print(f"[Salah Ai] {msg}{ram}{vram}", flush=True)


def _free() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _require_cuda() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "مفيش كارت شاشة NVIDIA (CUDA) متاح. جرّب Google Colab المجاني "
            "(شوف colab/SalahAi_Colab.ipynb) أو شغّل البرنامج على جهاز فيه GPU."
        )


class VideoGenerator:
    def __init__(self) -> None:
        self.pipe = None
        self.current = None

    # ---------- loading ----------
    def _unload(self) -> None:
        self.pipe = None
        self.current = None
        _free()

    def _load_cogvideox(self) -> None:
        from diffusers import CogVideoXPipeline

        _log("تحميل CogVideoX (من غير مشفّر النص)")
        pipe = CogVideoXPipeline.from_pretrained(
            MODELS["cogvideox-2b"]["repo"],
            text_encoder=None,
            tokenizer=None,
            torch_dtype=torch.float16,
        )
        pipe.enable_model_cpu_offload()
        pipe.vae.enable_tiling()
        pipe.vae.enable_slicing()
        self.pipe, self.current = pipe, "cogvideox-2b"
        _log("CogVideoX جاهز")

    def _load_other(self, key: str) -> None:
        """Wan / LTX: single-stage load. Needs a modern GPU (bf16) and lots of system RAM."""
        if self.current == key and self.pipe is not None:
            return
        self._unload()
        repo = MODELS[key]["repo"]
        if key == "wan-1.3b":
            from diffusers import AutoencoderKLWan, WanPipeline

            vae = AutoencoderKLWan.from_pretrained(repo, subfolder="vae", torch_dtype=torch.float32)
            pipe = WanPipeline.from_pretrained(repo, vae=vae, torch_dtype=torch.bfloat16)
        elif key == "ltx-video":
            from diffusers import LTXPipeline

            pipe = LTXPipeline.from_pretrained(repo, torch_dtype=torch.bfloat16)
        else:
            raise ValueError(f"Unknown model: {key}")
        pipe.enable_model_cpu_offload()
        self.pipe, self.current = pipe, key

    # ---------- CogVideoX stage 1: text encoding ----------
    def _encode_cogvideox(self, prompt: str, negative: str):
        from transformers import T5EncoderModel, T5Tokenizer

        repo = MODELS["cogvideox-2b"]["repo"]
        _free()
        _log("تحميل مشفّر النص T5 مباشرة على الـ GPU")
        tok = T5Tokenizer.from_pretrained(repo, subfolder="tokenizer")
        te = T5EncoderModel.from_pretrained(
            repo,
            subfolder="text_encoder",
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
            device_map={"": 0},  # weights go to the GPU shard by shard, not into system RAM
        )
        te.eval()

        def enc(text: str):
            ids = tok(
                text,
                padding="max_length",
                max_length=226,
                truncation=True,
                add_special_tokens=True,
                return_tensors="pt",
            ).input_ids.to("cuda:0")
            with torch.no_grad():
                return te(ids)[0].to(dtype=torch.float16).cpu()

        pe, ne = enc(prompt), enc(negative or "")
        del te, tok
        _free()
        _log("تم تشفير الوصف وتفريغ مشفّر النص")
        return pe, ne

    # ---------- generation ----------
    def generate(
        self,
        model_key: str,
        prompt: str,
        negative_prompt: str = DEFAULT_NEGATIVE,
        steps: int | None = None,
        frames: int | None = None,
        seed: int = -1,
        orientation: str = "landscape",
        speech: str = "",
        voice: str | None = None,
        rate: int = 0,
        pitch: int = 0,
        progress=None,
    ) -> str:
        if not prompt or not prompt.strip():
            raise ValueError("اكتب وصف للفيديو الأول.")
        _require_cuda()

        cfg = MODELS[model_key]
        width, height = cfg["sizes"].get(orientation, cfg["sizes"]["landscape"])

        # Voice first: it takes seconds, so a failure here doesn't waste a long video render.
        audio_path = None
        if speech and speech.strip():
            if progress:
                progress(0.02, desc="تسجيل الصوت العربي...")
            audio_path = synthesize(speech, voice or "ar-SA-HamedNeural", rate, pitch)

        if model_key == "cogvideox-2b":
            if self.current not in (None, model_key):
                self._unload()
            if progress:
                progress(0.04, desc="تشفير الوصف (أول مرة بيحمّل مشفّر النص، ممكن ياخد دقايق)...")
            pe, ne = self._encode_cogvideox(prompt, negative_prompt)
            if self.pipe is None or self.current != model_key:
                if progress:
                    progress(0.08, desc="تحميل موديل الفيديو (أول مرة ممكن ياخد وقت)...")
                self._load_cogvideox()
            call_kwargs = dict(prompt_embeds=pe.to("cuda"), negative_prompt_embeds=ne.to("cuda"))
        else:
            if progress:
                progress(0.05, desc="تحميل الموديل (أول مرة ممكن ياخد وقت)...")
            self._load_other(model_key)
            call_kwargs = dict(prompt=prompt, negative_prompt=negative_prompt)

        steps = int(steps or cfg["steps"])
        frames = int(frames or cfg["frames"])
        frames = min(frames, cfg.get("max_frames", frames))
        if seed is None or seed < 0:
            seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
        generator = torch.Generator(device="cpu").manual_seed(int(seed))

        def _cb(pipe, step, timestep, kwargs):
            if progress:
                progress(0.12 + 0.78 * (step + 1) / steps, desc=f"توليد الفيديو {step + 1}/{steps}")
            if step % 5 == 0:
                _log(f"step {step + 1}/{steps}")
            return kwargs

        _log("بدء التوليد")
        result = self.pipe(
            width=width,
            height=height,
            num_frames=frames,
            num_inference_steps=steps,
            guidance_scale=cfg["guidance"],
            generator=generator,
            callback_on_step_end=_cb,
            **call_kwargs,
        ).frames[0]

        stamp = f"{model_key}_{int(time.time())}_s{seed}"
        raw = str(OUTPUT_DIR / f"raw_{stamp}.mp4")
        final = str(OUTPUT_DIR / f"salahai_{stamp}.mp4")
        export_to_video(result, raw, fps=cfg["fps"])

        if progress:
            progress(0.95, desc="تجهيز الفيديو النهائي...")
        finalize(raw, final, audio_path)
        os.remove(raw)
        _free()
        _log("خلص")
        if progress:
            progress(1.0, desc="خلص!")
        return final
