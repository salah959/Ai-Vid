"""Model registry. All models are open-source and free to download from Hugging Face.

sizes: (width, height) per orientation. Wan needs multiples of 16, LTX multiples of 32.
CogVideoX-2B is trained on 720x480 only, so only landscape is offered for it.
"""

MODELS = {
    "wan-1.3b": {
        "label": "Wan 2.1 (1.3B) - جودة أعلى (محتاج كارت حديث ورامات كبيرة)",
        "repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "sizes": {"landscape": (832, 480), "portrait": (480, 832), "square": (576, 576)},
        "frames": 49,
        "fps": 15,
        "steps": 30,
        "guidance": 5.0,
    },
    "ltx-video": {
        "label": "LTX-Video - سريع (محتاج كارت حديث ورامات كبيرة)",
        "repo": "Lightricks/LTX-Video",
        "sizes": {"landscape": (704, 480), "portrait": (480, 704), "square": (512, 512)},
        "frames": 97,
        "fps": 24,
        "steps": 40,
        "guidance": 3.0,
    },
    "cogvideox-2b": {
        "label": "CogVideoX (2B) - الموصى به لكارت T4 / Colab (عرضي بس)",
        "repo": "THUDM/CogVideoX-2b",
        "sizes": {"landscape": (720, 480)},
        "frames": 49,
        "max_frames": 49,
        "fps": 8,
        "steps": 30,
        "guidance": 6.0,
    },
}

DEFAULT_NEGATIVE = (
    "worst quality, inconsistent motion, blurry, jittery, distorted, "
    "low resolution, watermark, text"
)
