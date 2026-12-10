"""Ai Vid - واجهة ويب بسيطة لتوليد فيديوهات بالذكاء الاصطناعي (مجانًا وعلى جهازك)."""
import argparse

import gradio as gr

from aivid.generator import VideoGenerator
from aivid.models import MODELS, DEFAULT_NEGATIVE

gen = VideoGenerator()
CHOICES = [(v["label"], k) for k, v in MODELS.items()]


def run(model_key, prompt, negative, steps, frames, seed, progress=gr.Progress()):
    try:
        return gen.generate(model_key, prompt, negative, steps, frames, seed, progress)
    except Exception as e:  # show friendly error in the UI
        raise gr.Error(str(e))


def on_model_change(key):
    c = MODELS[key]
    return c["steps"], c["frames"]


with gr.Blocks(title="Ai Vid") as demo:
    gr.Markdown("# 🎬 Ai Vid\nاكتب وصف المشهد (يفضل بالإنجليزي) وهيتحول لفيديو. مجاني 100% وبيشتغل على جهازك.")
    with gr.Row():
        with gr.Column():
            model = gr.Dropdown(CHOICES, value="wan-1.3b", label="الموديل")
            prompt = gr.Textbox(
                lines=4,
                label="وصف الفيديو (Prompt)",
                placeholder="A cinematic shot of a camel walking by the pyramids at sunset, golden light, dust in the air",
            )
            negative = gr.Textbox(lines=2, label="Negative prompt", value=DEFAULT_NEGATIVE)
            with gr.Accordion("إعدادات متقدمة", open=False):
                steps = gr.Slider(10, 60, value=MODELS["wan-1.3b"]["steps"], step=1, label="Steps")
                frames = gr.Slider(17, 121, value=MODELS["wan-1.3b"]["frames"], step=8, label="عدد الفريمات")
                seed = gr.Number(value=-1, precision=0, label="Seed (-1 = عشوائي)")
            btn = gr.Button("ولّد الفيديو 🚀", variant="primary")
        with gr.Column():
            out = gr.Video(label="النتيجة")

    model.change(on_model_change, model, [steps, frames])
    btn.click(run, [model, prompt, negative, steps, frames, seed], out)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--share", action="store_true", help="رابط عام مؤقت (مفيد في Colab)")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    demo.queue().launch(share=args.share, server_port=args.port)
