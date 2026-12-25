"""
ממשק Streamlit. הרצה: py -m streamlit run app.py
עונה על 8 הדרישות שבסעיף 6 בהנחיות (מסומנות בהערות [1] עד [8]).
"""
import pandas as pd
import streamlit as st
from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

from agent import run_agent
from config import MODELS
from tools import list_tables

st.set_page_config(page_title="שאל את המסד", page_icon="📊", layout="wide")

# ---------- עיצוב ----------
# [8] כל הממשק בעברית ומימין לשמאל. קוד SQL וטבלאות נשארים משמאל לימין.
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Heebo:wght@400;500;700;800&display=swap');

html, body, [data-testid="stAppViewContainer"], [data-testid="stSidebar"],
[data-testid="stChatInput"] textarea, button, input, textarea {
    font-family: 'Heebo', sans-serif !important;
}
[data-testid="stAppViewContainer"], [data-testid="stSidebar"],
[data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] * ,
[data-testid="stHeading"], [data-testid="stCaptionContainer"] { direction: rtl; text-align: right; }
[data-testid="stChatInput"] textarea { direction: rtl; text-align: right; }
code, pre, [data-testid="stCode"], [data-testid="stDataFrame"], [data-testid="stJson"] {
    direction: ltr !important; text-align: left !important;
}
.block-container { padding-top: 3.5rem; max-width: 1200px; }

/* כותרת עליונה */
.hero {
    background: linear-gradient(120deg, #1e3a8a 0%, #2563eb 55%, #0d9488 100%);
    border-radius: 20px; padding: 28px 32px; color: white; margin-bottom: 22px;
    box-shadow: 0 10px 30px rgba(30, 58, 138, .18); direction: rtl; text-align: right !important;
}
.hero * { text-align: right !important; }
.hero h1 { color: white; font-size: 2.2rem; font-weight: 800; margin: 0 0 6px 0; padding: 0; }
.hero p  { color: rgba(255,255,255,.88); font-size: 1.05rem; margin: 0 0 14px 0; }
.badge {
    display: inline-block; background: rgba(255,255,255,.16); border: 1px solid rgba(255,255,255,.28);
    border-radius: 999px; padding: 3px 12px; margin-left: 6px; font-size: .85rem;
}

/* כרטיסי שאלות לדוגמה */
.examples-title { font-weight: 700; color: #334155; margin: 4px 0 10px 0; text-align: right !important; }
.stButton > button {
    border-radius: 14px; border: 1px solid #e2e8f0; background: white; color: #1e293b;
    min-height: 78px; text-align: right; justify-content: flex-start; white-space: normal;
    box-shadow: 0 1px 3px rgba(15, 23, 42, .06); transition: all .15s ease;
}
.stButton > button p, .stButton > button div {
    white-space: normal !important; overflow: visible !important; text-overflow: clip !important; line-height: 1.45;
}
.stButton > button:hover {
    border-color: #2563eb; color: #1e3a8a; background: #eff6ff;
    transform: translateY(-2px); box-shadow: 0 6px 16px rgba(37, 99, 235, .15);
}

/* הודעות בצ'אט */
[data-testid="stChatMessage"] {
    background: white; border: 1px solid #e2e8f0; border-radius: 16px; padding: 14px 18px;
    box-shadow: 0 1px 3px rgba(15, 23, 42, .05);
}
[data-testid="stExpander"] { border-radius: 12px; }

/* סרגל צד */
[data-testid="stSidebar"] { background: #f8fafc; border-left: 1px solid #e2e8f0; }
[data-testid="stSidebar"] .stButton > button { min-height: 42px; justify-content: center; }
.chips { direction: rtl; text-align: right; }
.chip {
    display: inline-block; background: white; border: 1px solid #e2e8f0; border-radius: 8px;
    padding: 2px 8px; margin: 3px 0 3px 4px; font-size: .8rem; color: #475569; direction: ltr;
}
.note { font-size: .82rem; color: #64748b; margin-top: 10px; }
</style>
""",
    unsafe_allow_html=True,
)

EXAMPLES = [
    ("🚚", "כמה הזמנות שלח כל משלח?"),
    ("🏆", "איזו קטגוריית מוצרים מכרה הכי הרבה?"),
    ("💰", "מי חמשת הלקוחות עם הכי הרבה הכנסות בשנה האחרונה שיש במסד?"),
    ("🚫", "מה שולי הרווח לכל מוצר?"),
]
AVATARS = {"user": "🧑‍💼", "assistant": "🤖"}

# ---------- סרגל צד ----------
with st.sidebar:
    st.markdown("### ⚙️ הגדרות")
    model_name = st.selectbox("מודל שפה", list(MODELS.keys()))          # [6] בחירת מודל
    if st.button("🗑️ שיחה חדשה", width="stretch"):                    # [1] איפוס שיחה
        st.session_state.chat = []
        st.rerun()

    st.divider()
    st.markdown("### 🗂️ טבלאות במסד")
    st.markdown('<div class="chips">' + "".join(f'<span class="chip">{t}</span>' for t in list_tables()["tables"]) + '</div>',
                unsafe_allow_html=True)

    st.divider()
    st.markdown("### ℹ️ על הפרויקט")
    st.markdown(
        "סוכן שמתרגם שאלות עסקיות לשאילתות SQL מול מסד Northwind, מריץ אותן ומחזיר תשובה.  \n"
        "**צוות:** ירדן, שחף, מרלן"
    )
    st.markdown('<div class="note">בשכבה החינמית האפליקציה "נרדמת", והטעינה הראשונה '
                'יכולה לקחת עשרות שניות.</div>', unsafe_allow_html=True)

# ---------- כותרת ----------
st.markdown(
    """
<div class="hero">
  <h1>📊 שאל את המסד</h1>
  <p>שאלו שאלה עסקית בעברית, והסוכן יכתוב שאילתת SQL, יריץ אותה ויחזיר תשובה.</p>
  <span class="badge">🔒 קריאה בלבד</span>
  <span class="badge">🛠️ 3 כלים</span>
  <span class="badge">🗄️ Northwind · 16K הזמנות</span>
</div>
""",
    unsafe_allow_html=True,
)

if "chat" not in st.session_state:
    st.session_state.chat = []   # כל פריט: role, content, ואופציונלית result


def render_result(res, key):
    """[3] צעדי הסוכן, [4] טבלת תוצאה, SQL שהורץ, הורדה כ-CSV."""
    if res.last_table and res.last_table["rows"]:
        df = pd.DataFrame(res.last_table["rows"], columns=res.last_table["columns"])
        st.dataframe(df, width="stretch", hide_index=True)
        if res.last_table.get("truncated"):
            st.caption("מוצגות 50 השורות הראשונות.")
        st.download_button("⬇️ הורדה כ-CSV", df.to_csv(index=False).encode("utf-8-sig"),
                           file_name="result.csv", mime="text/csv", key=f"dl{key}")
    if res.last_sql:
        with st.expander("🧾 SQL שהורץ"):
            st.code(res.last_sql, language="sql")
    if res.steps:
        with st.expander(f"🔍 צעדי הסוכן ({len(res.steps)})"):
            for i, s in enumerate(res.steps, 1):
                st.markdown(f"**{i}. `{s['tool']}`**")
                st.json({"args": s["args"], "result": s["result"]}, expanded=False)


# ---------- הצגת השיחה ----------
for i, m in enumerate(st.session_state.chat):
    with st.chat_message(m["role"], avatar=AVATARS[m["role"]]):
        st.markdown(m["content"])
        if m.get("result"):
            render_result(m["result"], i)

# [2] כפתורי שאלות לדוגמה (נעלמים ברגע שנבחרה שאלה)
clicked = st.session_state.pop("pending", None)
if not st.session_state.chat and not clicked:
    st.markdown('<div class="examples-title">💡 נסו שאלה לדוגמה</div>', unsafe_allow_html=True)
    cols = st.columns(len(EXAMPLES))
    for c, (icon, q) in zip(cols, EXAMPLES):
        c.button(f"{icon}  {q}", width="stretch", on_click=st.session_state.__setitem__, args=("pending", q))

question = st.chat_input("כתבו שאלה על המכירות, הלקוחות או המוצרים...") or clicked   # [1]
if question:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat]
    st.session_state.chat.append({"role": "user", "content": question})
    with st.chat_message("user", avatar=AVATARS["user"]):
        st.markdown(question)
    with st.chat_message("assistant", avatar=AVATARS["assistant"]):
        try:
            with st.spinner("הסוכן עובד על זה..."):                    # [7] מחוון טעינה
                res = run_agent(question, model_name, history, fallback=True, max_wait=20)
            st.markdown(res.answer)
            if res.model_used != model_name:
                st.caption(f"↪️ {model_name} הגיע למגבלת הבקשות לדקה, ולכן ענה {res.model_used}.")
            render_result(res, len(st.session_state.chat))
            st.session_state.chat.append({"role": "assistant", "content": res.answer, "result": res})
        except RateLimitError:                                         # [7] שגיאה 429
            st.warning("⏳ הגענו למגבלת הקצב של הספק. חכו דקה ונסו שוב, או בחרו מודל אחר בסרגל הצד.")
        except (APITimeoutError, InternalServerError, APIConnectionError):   # 503 / timeout
            st.warning("🔌 המודל לא הגיב או שהשרת שלו עמוס כרגע. נסו שוב בעוד רגע, או בחרו מודל אחר בסרגל הצד.")
        except RuntimeError as e:                                      # הגדרה חסרה, למשל מפתח
            st.error(f"⚙️ {e}")
        except Exception as e:                                         # [7] בלי traceback
            st.error(f"משהו השתבש בפנייה למודל. נסו שוב או בחרו מודל אחר. ({type(e).__name__})")

# [5] אישור לפני פעולה: בפרויקט הזה הסוכן קורא בלבד, אין פעולות כתיבה ולכן אין צורך בכפתור "אשר".
