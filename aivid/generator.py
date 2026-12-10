"""Core generation logic: load a model once, generate videos from text (+ optional Arabic voice)."""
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


class VideoGenerator:
    def __init__(self) -> None:
        self.pipe = None
        self.current = None

    # ---------- loading ----------
    def _unload(self) -> None:
        self.pipe = None
        self.current = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _load(self, key: str) -> None:
        if self.current == key and self.pipe is not None:
            return
        self._unload()
        cfg = MODELS[key]
        repo = cfg["repo"]

        if key == "wan-1.3b":
            from diffusers import AutoencoderKLWan, WanPipeline

            vae = AutoencoderKLWan.from_pretrained(repo, subfolder="vae", torch_dtype=torch.float32)
            pipe = WanPipeline.from_pretrained(repo, vae=vae, torch_dtype=torch.bfloat16)
        elif key == "ltx-video":
            from diffusers import LTXPipeline

            pipe = LTXPipeline.from_pretrained(repo, torch_dtype=torch.bfloat16)
        elif key == "cogvideox-2b":
            from diffusers import CogVideoXPipeline

            pipe = CogVideoXPipeline.from_pretrained(repo, torch_dtype=torch.float16)
            pipe.vae.enable_tiling()
            pipe.vae.enable_slicing()
        else:
            raise ValueError(f"Unknown model: {key}")

        if not torch.cuda.is_available():
            raise RuntimeError(
                "مفيش كارت شاشة NVIDIA (CUDA) متاح. جرّب Google Colab المجاني "
                "(شوف colab/SalahAi_Colab.ipynb) أو شغّل البرنامج على جهاز فيه GPU."
            )
        # Keeps VRAM usage low by moving parts of the model to GPU only when needed.
        pipe.enable_model_cpu_offload()
        self.pipe = pipe
        self.current = key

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

        cfg = MODELS[model_key]
        width, height = cfg["sizes"].get(orientation, cfg["sizes"]["landscape"])

        # Voice first: it takes seconds, so a failure here doesn't waste a long video render.
        audio_path = None
        if speech and speech.strip():
            if progress:
                progress(0.02, desc="تسجيل الصوت العربي...")
            audio_path = synthesize(speech, voice or "ar-SA-HamedNeural", rate, pitch)

        if progress:
            progress(0.05, desc="تحميل الموديل (أول مرة ممكن ياخد وقت)...")
        self._load(model_key)

        steps = int(steps or cfg["steps"])
        frames = int(frames or cfg["frames"])
        frames = min(frames, cfg.get("max_frames", frames))
        if seed is None or seed < 0:
            seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
        generator = torch.Generator(device="cpu").manual_seed(int(seed))

        def _cb(pipe, step, timestep, kwargs):
            if progress:
                progress(0.1 + 0.8 * (step + 1) / steps, desc=f"توليد الفيديو {step + 1}/{steps}")
            return kwargs

        result = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=width,
            height=height,
            num_frames=frames,
            num_inference_steps=steps,
            guidance_scale=cfg["guidance"],
            generator=generator,
            callback_on_step_end=_cb,
        ).frames[0]

        stamp = f"{model_key}_{int(time.time())}_s{seed}"
        raw = str(OUTPUT_DIR / f"raw_{stamp}.mp4")
        final = str(OUTPUT_DIR / f"salahai_{stamp}.mp4")
        export_to_video(result, raw, fps=cfg["fps"])

        if progress:
            progress(0.95, desc="تجهيز الفيديو النهائي...")
        finalize(raw, final, audio_path)
        os.remove(raw)
        if progress:
            progress(1.0, desc="خلص!")
        return final
