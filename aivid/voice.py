"""Arabic text-to-speech (free, via Microsoft Edge neural voices) + audio/video muxing."""
from __future__ import annotations

import asyncio
import re
import shutil
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# key -> label shown in the UI
VOICES = {
    "ar-SA-HamedNeural": "🇸🇦 حامد - رجل، صوت رخيم (فصحى)",
    "ar-EG-ShakirNeural": "🇪🇬 شاكر - رجل، مصري",
    "ar-AE-HamdanNeural": "🇦🇪 حمدان - رجل، إماراتي",
    "ar-KW-FahedNeural": "🇰🇼 فهد - رجل، كويتي",
    "ar-MA-JamalNeural": "🇲🇦 جمال - رجل، مغربي",
    "ar-LB-RamiNeural": "🇱🇧 رامي - رجل، لبناني",
    "ar-SA-ZariyahNeural": "🇸🇦 زارية - سيدة (فصحى)",
    "ar-EG-SalmaNeural": "🇪🇬 سلمى - سيدة، مصرية",
    "ar-AE-FatimaNeural": "🇦🇪 فاطمة - سيدة، إماراتية",
    "ar-KW-NouraNeural": "🇰🇼 نورة - سيدة، كويتية",
    "ar-MA-MounaNeural": "🇲🇦 منى - سيدة، مغربية",
    "ar-LB-LaylaNeural": "🇱🇧 ليلى - سيدة، لبنانية",
}


def _ffmpeg() -> str:
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        exe = shutil.which("ffmpeg")
        if not exe:
            raise RuntimeError("ffmpeg مش موجود. ثبّت المكتبات: pip install -r requirements.txt")
        return exe


def _duration(path: str) -> float:
    p = subprocess.run([_ffmpeg(), "-i", path], capture_output=True, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", p.stderr)
    if not m:
        raise RuntimeError(f"مقدرتش أقرا مدة الملف: {path}")
    h, mn, s = m.groups()
    return int(h) * 3600 + int(mn) * 60 + float(s)


async def _save(text: str, voice: str, rate: int, pitch: int, path: str) -> None:
    import edge_tts

    comm = edge_tts.Communicate(text, voice, rate=f"{int(rate):+d}%", pitch=f"{int(pitch):+d}Hz")
    await comm.save(path)


def synthesize(text: str, voice: str, rate: int = 0, pitch: int = 0) -> str:
    """Return the path of an .mp3 with the spoken text."""
    text = (text or "").strip()
    if not text:
        raise ValueError("اكتب النص اللي عايز الصوت يقوله.")
    path = str(OUTPUT_DIR / f"voice_{int(time.time() * 1000)}.mp3")
    try:
        with ThreadPoolExecutor(1) as ex:
            ex.submit(asyncio.run, _save(text, voice, rate, pitch, path)).result()
    except Exception as e:
        raise RuntimeError(
            "تعذّر توليد الصوت. الخدمة محتاجة إنترنت، وممكن الصوت ده يكون مش متاح دلوقتي - "
            f"جرّب صوت تاني. ({type(e).__name__})"
        )
    return path


def finalize(video_path: str, out_path: str, audio_path: str | None = None) -> str:
    """Re-encode to browser-friendly H.264; optionally add audio (video is extended by
    freezing the last frame if the voice is longer than the clip)."""
    exe = _ffmpeg()
    if audio_path:
        vd, ad = _duration(video_path), _duration(audio_path)
        pad = max(0.0, ad - vd + 0.3)
        vf = f"tpad=stop_mode=clone:stop_duration={pad:.2f}" if pad > 0 else "null"
        cmd = [
            exe, "-y", "-i", video_path, "-i", audio_path,
            "-filter_complex", f"[0:v]{vf}[v];[1:a]apad[a]",
            "-map", "[v]", "-map", "[a]",
            "-t", f"{vd + pad:.2f}",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
            out_path,
        ]
    else:
        cmd = [exe, "-y", "-i", video_path, "-c:v", "libx264", "-pix_fmt", "yuv420p", "-an", out_path]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError("فشل دمج الصوت مع الفيديو:\n" + p.stderr[-600:])
    return out_path
