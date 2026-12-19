"""
ממשק Streamlit. הרצה: streamlit run app.py
עונה על 8 הדרישות שבסעיף 6 בהנחיות (מסומנות בהערות [1] עד [8]).
"""
import pandas as pd
import streamlit as st
from openai import RateLimitError

from agent import run_agent
from config import MODELS
from tools import list_tables

st.set_page_config(page_title="שאל את המסד", page_icon="📊", layout="wide")

# [8] ממשק בעברית, מימין לשמאל
st.markdown(
    """<style>
    .stApp, .stMarkdown, .stChatMessage, .stTextInput, .stButton, [data-testid="stSidebar"] {direction: rtl; text-align: right;}
    code, pre, .stCode, [data-testid="stDataFrame"] {direction: ltr; text-align: left;}
    </style>""",
    unsafe_allow_html=True,
)

EXAMPLES = [
    "כמה הזמנות שלח כל משלח?",
    "איזו קטגוריית מוצרים מכרה הכי הרבה?",
    "מי חמשת הלקוחות עם הכי הרבה הכנסות בשנה האחרונה שיש במסד?",
    "מה שולי הרווח לכל מוצר?",
]

# ---------- סרגל צד ----------
with st.sidebar:
    st.header("הגדרות")
    model_name = st.selectbox("מודל", list(MODELS.keys()))          # [6] בחירת מודל
    if st.button("🗑️ שיחה חדשה", width="stretch"):           # [1] איפוס שיחה
        st.session_state.chat = []
        st.rerun()
    st.divider()
    st.subheader("טבלאות במסד")
    t = list_tables()
    st.caption(" · ".join(t["tables"]))
    st.caption("ℹ️ בטעינה הראשונה האפליקציה יכולה לקחת עשרות שניות להתעורר.")

st.title("📊 שאל את המסד")
st.caption("שאלות בשפה טבעית על נתוני המכירות של Northwind. הסוכן קורא בלבד ולא משנה נתונים.")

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
        with st.expander("SQL שהורץ"):
            st.code(res.last_sql, language="sql")
    if res.steps:
        with st.expander(f"צעדי הסוכן ({len(res.steps)})"):
            for i, s in enumerate(res.steps, 1):
                st.markdown(f"**{i}. `{s['tool']}`**")
                st.json({"args": s["args"], "result": s["result"]}, expanded=False)


# ---------- הצגת השיחה ----------
for i, m in enumerate(st.session_state.chat):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m.get("result"):
            render_result(m["result"], i)

# [2] כפתורי שאלות לדוגמה
clicked = None
if not st.session_state.chat:
    cols = st.columns(len(EXAMPLES))
    for c, q in zip(cols, EXAMPLES):
        if c.button(q, width="stretch"):
            clicked = q

question = st.chat_input("כתבו שאלה...") or clicked          # [1] שדה שאלה
if question:
    history = [{"role": m["role"], "content": m["content"]} for m in st.session_state.chat]
    st.session_state.chat.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("הסוכן עובד על זה..."):                    # [7] מחוון טעינה
                res = run_agent(question, model_name, history)
            st.markdown(res.answer)
            render_result(res, len(st.session_state.chat))
            st.session_state.chat.append({"role": "assistant", "content": res.answer, "result": res})
        except RateLimitError:                                         # [7] שגיאה 429
            st.warning("הגענו למגבלת הקצב של הספק. חכו דקה ונסו שוב, או בחרו מודל אחר בסרגל הצד.")
        except Exception as e:                                         # [7] בלי traceback
            st.error(f"משהו השתבש בפנייה למודל. נסו שוב או בחרו מודל אחר. ({type(e).__name__})")

# [5] אישור לפני פעולה: בפרויקט הזה הסוכן קורא בלבד, אין פעולות כתיבה ולכן אין צורך בכפתור "אשר".
