"""Core generation logic: load a model once, generate videos from text."""
from __future__ import annotations

import gc
import time
from pathlib import Path

import torch
from diffusers.utils import export_to_video

from .models import MODELS, DEFAULT_NEGATIVE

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

        if torch.cuda.is_available():
            # Keeps VRAM usage low by moving parts of the model to GPU only when needed.
            pipe.enable_model_cpu_offload()
        else:
            raise RuntimeError(
                "مفيش كارت شاشة NVIDIA (CUDA) متاح. جرّب Google Colab المجاني "
                "(شوف colab/AiVid_Colab.ipynb) أو شغّل البرنامج على جهاز فيه GPU."
            )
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
        progress=None,
    ) -> str:
        if not prompt or not prompt.strip():
            raise ValueError("اكتب وصف للفيديو الأول.")

        cfg = MODELS[model_key]
        if progress:
            progress(0.05, desc="تحميل الموديل (أول مرة ممكن ياخد وقت)...")
        self._load(model_key)

        steps = steps or cfg["steps"]
        frames = frames or cfg["frames"]
        if seed is None or seed < 0:
            seed = int(torch.randint(0, 2**31 - 1, (1,)).item())
        generator = torch.Generator(device="cpu").manual_seed(int(seed))

        def _cb(pipe, step, timestep, kwargs):
            if progress:
                progress(0.1 + 0.85 * (step + 1) / steps, desc=f"توليد الفيديو {step + 1}/{steps}")
            return kwargs

        kwargs = dict(
            prompt=prompt,
            negative_prompt=negative_prompt,
            width=cfg["width"],
            height=cfg["height"],
            num_frames=int(frames),
            num_inference_steps=int(steps),
            guidance_scale=cfg["guidance"],
            generator=generator,
            callback_on_step_end=_cb,
        )
        result = self.pipe(**kwargs).frames[0]

        path = OUTPUT_DIR / f"aivid_{model_key}_{int(time.time())}_s{seed}.mp4"
        export_to_video(result, str(path), fps=cfg["fps"])
        if progress:
            progress(1.0, desc="خلص!")
        return str(path)
