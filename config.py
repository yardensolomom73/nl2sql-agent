"""
הגדרות הספקים והמודלים.
החלפת מודל = שינוי כאן (או בחירה בסרגל הצד), בלי לגעת בקוד הסוכן.
כל הספקים כאן תואמים ל-API של OpenAI, ולכן אותו קוד עובד מול כולם.

לפני שמשתמשים במודל: בודקים בעמוד ה-Rate limits של הספק שהוא חינמי ותומך ב-tool calling,
וכותבים בדוח את תאריך הבדיקה. שמות המודלים למטה הם דוגמה בלבד, ויש לעדכן אותם.
"""
import os

from dotenv import load_dotenv

load_dotenv()

PROVIDERS = {
    "openrouter": {"base_url": "https://openrouter.ai/api/v1", "key_env": "OPENROUTER_API_KEY"},
    "groq": {"base_url": "https://api.groq.com/openai/v1", "key_env": "GROQ_API_KEY"},
    "nvidia": {"base_url": "https://integrate.api.nvidia.com/v1", "key_env": "NVIDIA_API_KEY"},
    "google": {
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GOOGLE_API_KEY",
    },
}

# שם תצוגה -> (ספק, מזהה המודל אצל הספק).
# נבדק ב-19.12.2026 מול console.groq.com/docs/models (llama-3.3-70b-versatile כובה ב-16.8.2026)
# ומול ai.google.dev/gemini-api/docs/models (gemini-2.5 זמין רק למשתמשים ותיקים)
MODELS = {
    "Gemini 3.8 Flash (Google)": ("google", "gemini-3.8-flash"),
    "Gemini 3.5 Flash-Lite (Google)": ("google", "gemini-3.5-flash-lite"),
    "GPT-OSS 120B (Groq)": ("groq", "openai/gpt-oss-120b"),
    "GPT-OSS 20B (Groq)": ("groq", "openai/gpt-oss-20b"),
    "Qwen 3.6 27B (Groq)": ("groq", "qwen/qwen3.6-27b"),
}

MAX_STEPS = 8          # כמה סבבים של קריאות כלים לכל היותר בשאלה אחת
TEMPERATURE = 0.0      # דטרמיניסטי ככל האפשר, חשוב להערכה


def get_client_and_model(display_name: str):
    from openai import OpenAI

    provider, model_id = MODELS[display_name]
    p = PROVIDERS[provider]
    key = os.getenv(p["key_env"])
    if not key:
        raise RuntimeError(f"חסר משתנה הסביבה {p['key_env']} (בקובץ .env או ב-Secrets).")
    return OpenAI(base_url=p["base_url"], api_key=key), model_id
