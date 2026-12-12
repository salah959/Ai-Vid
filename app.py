"""Salah Ai - مولّد فيديوهات بالذكاء الاصطناعي. مجاني 100% وبيشتغل على جهازك."""
import argparse

import gradio as gr

from aivid.generator import VideoGenerator
from aivid.models import MODELS, DEFAULT_NEGATIVE
from aivid.voice import VOICES, synthesize

gen = VideoGenerator()

EXAMPLES = [
    "A cinematic aerial shot of the pyramids of Giza at golden hour, drifting dust, warm light, ultra detailed",
    "A futuristic city at night, neon reflections on wet streets, flying cars, slow camera push-in",
    "A fluffy white cat chasing a butterfly through a sunlit garden, shallow depth of field, soft bokeh",
    "Ocean waves crashing on dark rocks at sunrise, dramatic clouds, slow motion, 4k nature documentary",
]

# ---------------------------------------------------------------- theme
_light_dark = dict(
    body_background_fill="#07070f",
    body_text_color="#e8e8f5",
    background_fill_primary="#0e0e1b",
    background_fill_secondary="#0b0b16",
    block_background_fill="rgba(20,20,38,0.72)",
    block_border_color="rgba(255,255,255,0.08)",
    block_border_width="1px",
    block_label_text_color="#a5a7c4",
    block_title_text_color="#f3f3ff",
    input_background_fill="#0a0a14",
    input_border_color="rgba(255,255,255,0.10)",
    input_border_color_focus="#8b5cf6",
    border_color_primary="rgba(255,255,255,0.08)",
    button_primary_background_fill="linear-gradient(90deg,#7c3aed 0%,#06b6d4 100%)",
    button_primary_background_fill_hover="linear-gradient(90deg,#8b5cf6 0%,#22d3ee 100%)",
    button_primary_text_color="#ffffff",
    button_secondary_background_fill="rgba(255,255,255,0.06)",
    button_secondary_text_color="#e8e8f5",
    slider_color="#8b5cf6",
)
THEME = gr.themes.Base(
    primary_hue="violet",
    secondary_hue="cyan",
    neutral_hue="slate",
    radius_size=gr.themes.sizes.radius_lg,
    font=[gr.themes.GoogleFont("Cairo"), gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
).set(**_light_dark, **{k + "_dark": v for k, v in _light_dark.items()})

CSS = """
.gradio-container{
  max-width:1180px !important; margin:auto !important;
  background:
    radial-gradient(900px 480px at 85% -10%, rgba(124,58,237,.28), transparent 60%),
    radial-gradient(800px 460px at -5% 10%, rgba(6,182,212,.20), transparent 55%),
    #07070f !important;
}
footer{display:none !important}

/* ---------- hero ---------- */
.hero{text-align:center; padding:46px 16px 26px}
.brand{display:inline-flex; align-items:center; gap:12px; font-size:1.5rem; font-weight:800; letter-spacing:.3px}
.logo{
  width:46px; height:46px; border-radius:14px; display:grid; place-items:center; font-size:1.5rem; color:#fff;
  background:linear-gradient(135deg,#7c3aed,#06b6d4); box-shadow:0 8px 30px rgba(124,58,237,.55);
}
.brand b{background:linear-gradient(90deg,#a78bfa,#22d3ee); -webkit-background-clip:text; background-clip:text; color:transparent}
.badge{
  font-size:.78rem; font-weight:700; padding:5px 12px; border-radius:999px; color:#a7f3d0;
  background:rgba(16,185,129,.14); border:1px solid rgba(16,185,129,.4);
}
.hero h1{
  margin:22px 0 10px; font-size:clamp(1.9rem,4.4vw,3.2rem); line-height:1.25; font-weight:800;
  background:linear-gradient(90deg,#ffffff 0%,#c4b5fd 50%,#67e8f9 100%);
  -webkit-background-clip:text; background-clip:text; color:transparent;
}
.hero p{color:#a5a7c4; font-size:1.05rem; max-width:680px; margin:0 auto 20px}
.chips{display:flex; flex-wrap:wrap; gap:10px; justify-content:center}
.chips span{
  padding:8px 16px; border-radius:999px; font-size:.9rem; color:#d6d6ee;
  background:rgba(255,255,255,.05); border:1px solid rgba(255,255,255,.09); backdrop-filter:blur(6px);
}

/* ---------- cards ---------- */
.card{
  border-radius:20px !important; padding:6px !important;
  background:rgba(20,20,38,.62) !important; backdrop-filter:blur(14px);
  border:1px solid rgba(255,255,255,.08) !important;
  box-shadow:0 20px 60px rgba(0,0,0,.35);
}
.card-title{font-weight:700; font-size:1.05rem; color:#f3f3ff; margin:6px 4px 2px}

/* inputs: let the browser pick LTR/RTL per text */
textarea, input[type=text]{unicode-bidi:plaintext; text-align:start}
textarea:focus, input:focus{box-shadow:0 0 0 3px rgba(139,92,246,.28) !important}

/* ---------- generate button ---------- */
#go{
  height:56px; font-size:1.1rem; font-weight:800; border:none !important; border-radius:16px !important;
  box-shadow:0 10px 34px rgba(124,58,237,.45); transition:transform .15s, box-shadow .15s;
}
#go:hover{transform:translateY(-2px); box-shadow:0 14px 42px rgba(6,182,212,.45)}

/* ---------- output ---------- */
#out{border-radius:18px !important; overflow:hidden; min-height:320px}
.tips{color:#a5a7c4; font-size:.92rem; line-height:1.9; padding:4px 10px 10px}
.tips b{color:#c4b5fd}

.foot{text-align:center; color:#6f7191; font-size:.85rem; padding:26px 0 10px}
.foot a{color:#a78bfa; text-decoration:none}
"""

HERO = """
<div class="hero">
  <div class="brand">
    <span class="logo">✦</span>
    <span>Salah <b>Ai</b></span>
    <span class="badge">مجاني 100%</span>
  </div>
  <h1>حوّل كلامك لفيديو بالذكاء الاصطناعي</h1>
  <p>اكتب وصف المشهد وسيب الباقي علينا. من غير اشتراك، من غير حدود، وكل حاجة بتشتغل على جهازك.</p>
  <div class="chips">
    <span>🔓 مفتوح المصدر</span>
    <span>💻 بيشتغل على جهازك</span>
    <span>🚫 من غير اشتراكات</span>
    <span>🎞️ 3 موديلات للاختيار</span>
  </div>
</div>
"""

TIPS = """
<div class="tips">
  <b>إزاي تطلع أحسن فيديو؟</b><br>
  • اكتب الوصف بالإنجليزي وكون تفصيلي: <b>الشخصية + الحركة + الإضاءة + زاوية الكاميرا</b>.<br>
  • أضف كلمات زي <b>cinematic, 4k, slow motion, golden hour</b> لجودة أعلى.<br>
  • لو الذاكرة خلصت: قلل عدد الفريمات أو اختار موديل <b>CogVideoX</b>.<br>
  • اختار <b>طولي</b> للريلز/تيك توك و<b>عرضي</b> لليوتيوب.<br>
  • فعّل <b>التعليق الصوتي العربي</b> واكتب الكلام اللي الصوت هيقوله.<br>
  • أول مرة بتحمّل الموديل من الإنترنت (مرة واحدة بس).
</div>
"""

FOOT = """
<div class="foot">
  Salah Ai · مجاني للأبد · مبني على موديلات مفتوحة المصدر
  (<a href="https://huggingface.co/Wan-AI" target="_blank">Wan</a> ·
  <a href="https://huggingface.co/Lightricks" target="_blank">LTX-Video</a> ·
  <a href="https://huggingface.co/THUDM" target="_blank">CogVideoX</a>)
</div>
"""

FORCE_DARK = "() => { document.body.classList.add('dark'); }"

ORIENTATIONS = [("🖥️ عرضي (16:9)", "landscape"), ("📱 طولي (9:16)", "portrait"), ("⬛ مربع (1:1)", "square")]
VOICE_CHOICES = [(label, key) for key, label in VOICES.items()]


def _gpu_major():
    try:
        import torch

        if torch.cuda.is_available():
            return torch.cuda.get_device_capability()[0]
    except Exception:
        pass
    return None


# T4-class GPUs (compute capability < 8) don't do bf16 well and Colab free has ~12 GB RAM:
# only CogVideoX-2B (fp16, low-RAM path) is reliable there, so it is the only one offered.
_major = _gpu_major()
AVAILABLE = ["cogvideox-2b"] if (_major is not None and _major < 8) else list(MODELS)
DEFAULT = AVAILABLE[0] if len(AVAILABLE) == 1 else "wan-1.3b"
CHOICES = [(MODELS[k]["label"], k) for k in AVAILABLE]
MODEL_INFO = (
    "على كارت T4 بيظهر موديل واحد بس لأنه الوحيد اللي بيشتغل بثبات عليه."
    if len(AVAILABLE) == 1 else None
)


def run(model_key, orientation, prompt, negative, steps, frames, seed,
        speech, voice, rate, pitch, progress=gr.Progress()):
    if orientation not in MODELS[model_key]["sizes"]:
        gr.Warning("الموديل ده بيدعم الشكل العرضي بس، فالفيديو هيتولّد عرضي.")
        orientation = "landscape"
    try:
        return gen.generate(
            model_key, prompt, negative, steps, frames, seed,
            orientation=orientation, speech=speech, voice=voice,
            rate=rate, pitch=pitch, progress=progress,
        )
    except Exception as e:  # show a friendly error in the UI
        raise gr.Error(str(e))


def preview(speech, voice, rate, pitch):
    try:
        return synthesize(speech, voice, rate, pitch)
    except Exception as e:
        raise gr.Error(str(e))


def on_model_change(key):
    c = MODELS[key]
    return c["steps"], c["frames"]


with gr.Blocks(title="Salah Ai", theme=THEME, css=CSS, js=FORCE_DARK) as demo:
    gr.HTML(HERO)

    with gr.Row(equal_height=False):
        with gr.Column(scale=5, elem_classes="card"):
            gr.HTML('<div class="card-title">✍️ اوصف الفيديو</div>')
            prompt = gr.Textbox(
                lines=5,
                show_label=False,
                placeholder="A cinematic shot of a camel walking by the pyramids at sunset, golden light, dust in the air...",
            )
            gr.Examples(EXAMPLES, inputs=prompt, label="جرّب أمثلة جاهزة")
            model = gr.Dropdown(CHOICES, value=DEFAULT, label="الموديل", info=MODEL_INFO)
            orientation = gr.Radio(ORIENTATIONS, value="landscape", label="شكل الفيديو")

            with gr.Accordion("🎙️ تعليق صوتي عربي (اختياري)", open=False):
                speech = gr.Textbox(
                    lines=3,
                    label="الكلام اللي الصوت هيقوله (سيبه فاضي لو مش عايز صوت)",
                    placeholder="أهلاً بيك في موقع صلاح، هنا تقدر تحوّل أفكارك لفيديو.",
                )
                voice = gr.Dropdown(VOICE_CHOICES, value="ar-SA-HamedNeural", label="الصوت")
                with gr.Row():
                    rate = gr.Slider(-50, 50, value=0, step=5, label="السرعة (%)")
                    pitch = gr.Slider(-30, 30, value=0, step=2, label="درجة الصوت (Hz)")
                prev_btn = gr.Button("🔊 جرّب الصوت", size="sm")
                prev_audio = gr.Audio(label="معاينة الصوت", interactive=False)

            with gr.Accordion("⚙️ إعدادات متقدمة", open=False):
                negative = gr.Textbox(lines=2, label="Negative prompt (اللي مش عايزه)", value=DEFAULT_NEGATIVE)
                steps = gr.Slider(10, 60, value=MODELS[DEFAULT]["steps"], step=1, label="Steps (جودة أعلى = وقت أطول)")
                frames = gr.Slider(17, 121, value=MODELS[DEFAULT]["frames"], step=8, label="عدد الفريمات (طول الفيديو)")
                seed = gr.Number(value=-1, precision=0, label="Seed (-1 = عشوائي)")
            btn = gr.Button("✨ ولّد الفيديو", variant="primary", elem_id="go")

        with gr.Column(scale=6, elem_classes="card"):
            gr.HTML('<div class="card-title">🎬 النتيجة</div>')
            out = gr.Video(show_label=False, elem_id="out", autoplay=True)
            gr.HTML(TIPS)

    gr.HTML(FOOT)

    model.change(on_model_change, model, [steps, frames])
    prev_btn.click(preview, [speech, voice, rate, pitch], prev_audio)
    btn.click(
        run,
        [model, orientation, prompt, negative, steps, frames, seed, speech, voice, rate, pitch],
        out,
    )

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="رابط عام مؤقت (مفيد في Colab)")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    demo.queue().launch(share=args.share, server_port=args.port)
