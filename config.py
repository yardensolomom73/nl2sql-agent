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
# נבדק ב-19.12.2026 עם check_api.py מול Google AI Studio (שכבה חינמית):
#   עובדים וקוראים לכלים: gemini-3.5-flash-lite, gemini-3.1-flash-lite, gemini-3-flash-preview
#   לא זמינים (503 / timeout): gemini-3.5-flash, 3.6-flash, 3.7-flash, 3.8-flash
# Groq: llama-3.3-70b-versatile כובה ב-16.8.2026; ההרשמה ל-Groq נכשלה אצלנו, המודלים נשארים כגיבוי.
# מגבלת בקשות לדקה (RPM) בשכבה החינמית, נבדק ב-25.12.2026 ב-aistudio.google.com/rate-limit:
#   gemini-3.1-flash-lite: 15 · gemini-3.5-flash-lite: 5 · gemini-3-flash-preview: 5
# לכן 3.1 Flash-Lite ראשון (ברירת המחדל בממשק). המגבלה היא לכל מודל בנפרד, ולכן הממשק
# יכול לעבור למודל הבא ברשימה כשמודל אחד הגיע למגבלה.
MODELS = {
    "Gemini 3.1 Flash-Lite (Google)": ("google", "gemini-3.1-flash-lite"),
    "Gemini 3.5 Flash-Lite (Google)": ("google", "gemini-3.5-flash-lite"),
    "Gemini 3 Flash Preview (Google)": ("google", "gemini-3-flash-preview"),
    "GPT-OSS 120B (Groq)": ("groq", "openai/gpt-oss-120b"),
    "GPT-OSS 20B (Groq)": ("groq", "openai/gpt-oss-20b"),
}

MAX_STEPS = 8          # כמה סבבים של קריאות כלים לכל היותר בשאלה אחת
REQUEST_TIMEOUT = 30   # שניות לכל בקשה למודל, כדי שהאפליקציה לא תיתקע
TEMPERATURE = 0.0      # דטרמיניסטי ככל האפשר, חשוב להערכה


def has_key(display_name: str) -> bool:
    """האם יש מפתח לספק של המודל (כדי לא לעבור למודל שאין לנו גישה אליו)."""
    return bool(os.getenv(PROVIDERS[MODELS[display_name][0]]["key_env"]))


def get_client_and_model(display_name: str):
    from openai import OpenAI

    provider, model_id = MODELS[display_name]
    p = PROVIDERS[provider]
    key = os.getenv(p["key_env"])
    if not key:
        raise RuntimeError(f"חסר משתנה הסביבה {p['key_env']} (בקובץ .env או ב-Secrets).")
    return OpenAI(base_url=p["base_url"], api_key=key, timeout=REQUEST_TIMEOUT,
                  # max_retries=0: הספרייה לא תחכה בשקט על 429. agent.py מחליט אם לעבור מודל או לחכות
                  max_retries=0), model_id
