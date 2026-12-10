"""Model registry. All models are open-source and free to download from Hugging Face."""

MODELS = {
    "wan-1.3b": {
        "label": "Wan 2.1 (1.3B) - الأفضل جودة/سرعة، يشتغل على ~8GB VRAM",
        "repo": "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "width": 832,
        "height": 480,
        "frames": 49,
        "fps": 15,
        "steps": 30,
        "guidance": 5.0,
    },
    "ltx-video": {
        "label": "LTX-Video - سريع جدًا، فيديو بجودة كويسة",
        "repo": "Lightricks/LTX-Video",
        "width": 704,
        "height": 480,
        "frames": 97,
        "fps": 24,
        "steps": 40,
        "guidance": 3.0,
    },
    "cogvideox-2b": {
        "label": "CogVideoX (2B) - أخف موديل، مناسب للكروت الضعيفة",
        "repo": "THUDM/CogVideoX-2b",
        "width": 720,
        "height": 480,
        "frames": 49,
        "fps": 8,
        "steps": 40,
        "guidance": 6.0,
    },
}

DEFAULT_NEGATIVE = (
    "worst quality, inconsistent motion, blurry, jittery, distorted, "
    "low resolution, watermark, text"
)
