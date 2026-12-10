# ✦ Salah Ai

**Salah Ai** — برنامج مجاني 100% لتوليد فيديوهات بالذكاء الاصطناعي من وصف نصي، للاستخدام الشخصي.
بيستخدم موديلات مفتوحة المصدر (Wan 2.1 / LTX-Video / CogVideoX) من Hugging Face، من غير API ولا اشتراكات.

## المتطلبات
- كارت شاشة NVIDIA فيه 8GB VRAM على الأقل (يفضل 12GB+)، **أو** استخدم Google Colab المجاني (من غير جهاز قوي).
- Python 3.10+
- مساحة فاضية ~10-30GB للموديلات (بتتحمل أول مرة بس).

## التشغيل على جهازك
```bash
git clone https://github.com/salah959/Ai-Vid.git
cd Ai-Vid
python -m venv .venv
# Windows: .venv\Scripts\activate    |   Linux/Mac: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
python app.py
```
افتح الرابط اللي هيظهر (غالبًا http://127.0.0.1:7860).

## التشغيل على Google Colab (مجاني، من غير GPU عندك)
افتح `colab/SalahAi_Colab.ipynb` في Colab، اختار Runtime → T4 GPU، وشغّل الخلايا بالترتيب.
ملحوظة: في Colab استخدم موديل `cogvideox-2b` أو `wan-1.3b` (الـ T4 فيه 16GB).

## نصايح
- اكتب الوصف بالإنجليزي، وكون تفصيلي: الشخصية، الحركة، الإضاءة، زاوية الكاميرا.
- لو الذاكرة خلصت: قلل عدد الفريمات أو جرّب `cogvideox-2b`.
- الفيديوهات بتتحفظ في فولدر `outputs/`.

## الخطوات الجاية (أفكار)
- تحويل صورة لفيديو (Image-to-Video)
- ربط عدة مشاهد في فيديو واحد + صوت/موسيقى
- ترجمة الوصف العربي للإنجليزي تلقائيًا
