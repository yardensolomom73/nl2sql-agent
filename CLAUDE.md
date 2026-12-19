# הנחיות לכלי ה-AI בפרויקט

## מה הפרויקט
סוכן NL→SQL מול Northwind (SQLite) עם 3 כלים: list_tables, describe_table, run_select_query.
ממשק Streamlit, ספקי API תואמי OpenAI (Groq, Google AI Studio, OpenRouter).

## כללים
- כל חישוב נעשה בכלי (SQL), לא במודל. כלי מחזיר dict, ובשגיאה `{"error": "..."}`. כלי לא זורק חריגה.
- אסור לשנות את הגנת הקריאה-בלבד ב-tools.py (mode=ro ובדיקת SELECT בקוד).
- לא מכניסים מפתחות API לקוד. המפתחות נקראים רק מ-env דרך config.py.
- החלפת מודל או ספק נעשית רק ב-config.py.
- הממשק בעברית ומימין לשמאל. SQL וטבלאות משמאל לימין.
- לא מציגים traceback למשתמש. מטפלים ב-RateLimitError (429) בהודעה ברורה.
- כל שינוי ב-SYSTEM_PROMPT ב-agent.py מחייב הרצה מחדש של ההערכה (eval/run_eval.py).

## git
- לא עושים commit ל-main. עובדים ב-branch (feature/..., fix/...) ומגישים PR עם תיאור: מה השתנה ולמה.
- הודעות commit מפורטות.
