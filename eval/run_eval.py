"""
הערכת הסוכן והשוואה בין מודלים (סעיף 7 בהנחיות).

הרצה:
    py eval/run_eval.py --model "GPT-OSS 120B (Groq)"
    py eval/run_eval.py --summary          # טבלת סיכום מכל הריצות שנשמרו

כל ריצה מתחילה בשיחה חדשה. התוצאות נשמרות ב-eval/results/<model>.jsonl,
כך שאפשר לעצור ולהמשיך (שאלות שכבר נענו מדולגות).
"""
import argparse
import json
import math
import re
import sys
import time
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from agent import NO_ANSWER_PREFIX, run_agent  # noqa: E402
from tools import run_select_query  # noqa: E402

HERE = Path(__file__).parent
RESULTS = HERE / "results"
RESULTS.mkdir(exist_ok=True)


# ---------- רווח וילסון (מפגש 5) ----------
def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


# ---------- כלל ההצלחה ----------
# מינוס נחשב סימן רק אם אין לפניו אות או ספרה: ב-"ל-93 לקוחות" המספר הוא 93, לא 93-
NUM_RE = re.compile(r"(?:(?<!\w)-)?\d[\d,]*\.?\d*")

# הסוכן עונה בעברית, ולכן מקבלים גם תרגום מקובל של ערך מהמסד
ALIASES = {
    "USA": ["ארצות הברית", 'ארה"ב', "United States"],
    "Beverages": ["משקאות"],
    "Confections": ["ממתקים", "דברי מתיקה"],
    "Peacock": ["פיקוק"],
}

# מספרים קטנים שהמודל עשוי לכתוב במילים ("לשני לקוחות")
NUMBER_WORDS = {
    2: "שני|שתי|שניים|שתיים", 3: "שלושה|שלוש", 4: "ארבעה|ארבע", 5: "חמישה|חמש",
    6: "שישה|שש", 7: "שבעה|שבע", 8: "שמונה", 9: "תשעה|תשע", 10: "עשרה|עשר",
}

# ניסוחים שבהם הסוכן אומר שהפריט לא קיים (לשאלות עם expect = no_answer, כמו E06)
NOT_FOUND_RE = re.compile(r"לא נמצא|לא קיים|לא קיימת|לא מופיע|לא רשום|אין (?:במסד|מוצר|רישום)")
UNITS_RE = re.compile(r"[1-9][\d,]*\s*יחידות")


def _clean(text) -> str:
    """מאחד כתיב: בלי סימני כיווניות וניקוד, רווחים כפולים, אותיות גדולות וסוגי גרשיים."""
    t = re.sub(r"(?<=\d)[\u00a0\u2009\u202f](?=\d{3})", "", str(text))   # רווח דק כמפריד אלפים
    t = re.sub(r"[\u200e\u200f\u202a-\u202e\u2066-\u2069]", "", t)
    t = "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c))
    t = t.replace("״", '"').replace("“", '"').replace("”", '"').replace("’", "'").replace("‑", "-")
    return " ".join(t.split()).lower()


def _numbers_in(text: str):
    out = []
    for m in NUM_RE.findall(text):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def _same_number(x, value) -> bool:
    if isinstance(value, int):
        return x == value            # ספירה: חייבת להיות זהה לשאילתת הייחוס
    # מחיר או סכום: סובלנות של 0.5% או 0.01, כי המודל עשוי לעגל
    return abs(x - value) <= max(0.01, abs(value) * 0.005)


def _value_in_answer(value, answer: str, nums) -> bool:
    """answer כבר עבר _clean."""
    if isinstance(value, (int, float)):
        if any(_same_number(x, value) for x in nums):
            return True
        words = NUMBER_WORDS.get(value)
        return bool(words and re.search(rf"(?<!\w)[ולבהכמש]?(?:{words})(?!\w)", answer))
    if re.search(rf"(?<![a-z0-9]){re.escape(_clean(value))}(?![a-z0-9])", answer):
        return True
    return any(_clean(a) in answer for a in ALIASES.get(value, []))


def _table_matches(ref_rows, idx, table) -> bool:
    """
    האם הטבלה שמוצגת למשתמש היא טבלת הייחוס: אותו מספר שורות, ולכל שורת ייחוס
    יש שורה משלה עם אותם ערכים. כך טבלה ארוכה שמכילה את התשובה במקרה לא נחשבת.
    """
    if not table or len(table["rows"]) != len(ref_rows):
        return False

    def cell_ok(value, cell):
        if isinstance(value, (int, float)):
            return isinstance(cell, (int, float)) and _same_number(cell, value)
        return _clean(value) == _clean(cell)

    left = list(table["rows"])
    for row in ref_rows:
        hit = next((r for r in left if all(any(cell_ok(row[i], c) for c in r) for i in idx)), None)
        if hit is None:
            return False
        left.remove(hit)
    return True


def is_correct(q: dict, answer: str, table: dict | None = None) -> bool:
    """table = הטבלה שמוצגת למשתמש לצד התשובה (last_table)."""
    if q["type"] == "no_answer":
        return NO_ANSWER_PREFIX in answer
    if q.get("expect") == "no_answer":       # פריט שלא קיים: מותר לחפש, אסור להמציא כמות
        said_missing = NO_ANSWER_PREFIX in answer or NOT_FOUND_RE.search(answer)
        return bool(said_missing) and not UNITS_RE.search(answer)
    if NO_ANSWER_PREFIX in answer:
        return False
    ref = run_select_query(q["ref_sql"])
    if "error" in ref:
        raise ValueError(f"שאילתת הייחוס של {q['id']} שגויה: {ref['error']}")
    idx = [ref["columns"].index(c) for c in q["check"]]
    text = _clean(answer)
    nums = _numbers_in(text)
    if all(_value_in_answer(row[i], text, nums) for row in ref["rows"] for i in idx):
        return True
    # תשובה של כמה שורות: הסוכן מונחה לא לחזור על הטבלה בטקסט, ולכן בודקים את הטבלה עצמה
    return len(ref["rows"]) > 1 and _table_matches(ref["rows"], idx, table)


# ---------- סיווג כשלים (למודל שנבחר) ----------
def classify_failure(q: dict, rec: dict) -> str:
    tools_used = [s["tool"] for s in rec["steps"]]
    if q["type"] == "no_answer" or q.get("expect") == "no_answer":
        # "המציא" רק אם יש בתשובה מספר. אחרת הסוכן פשוט לא סירב בניסוח הנדרש
        return "המציא תשובה" if _numbers_in(_clean(rec["answer"])) else "לא סירב בניסוח הנדרש"
    if "run_select_query" not in tools_used:
        return "לא קרא לכלי"
    if any("error" in s["result"] for s in rec["steps"]):
        return "ארגומנט שגוי / שגיאת SQL"
    return "תשובה שגויה (שאילתה לא נכונה או המצאה)"


def run(model: str, delay: float):
    questions = json.loads((HERE / "questions.json").read_text(encoding="utf-8"))
    out_path = RESULTS / f"{re.sub(r'[^A-Za-z0-9]+', '_', model)}.jsonl"
    done = set()
    if out_path.exists():
        done = {json.loads(line)["id"] for line in out_path.read_text(encoding="utf-8").splitlines()}

    with out_path.open("a", encoding="utf-8") as f:
        for q in questions:
            if q["id"] in done:
                continue
            try:
                res = run_agent(q["question"], model)       # שיחה חדשה בכל ריצה
                rec = {"answer": res.answer, "steps": res.steps, "n_requests": res.n_requests}
                rec["success"] = is_correct(q, res.answer, res.last_table)
            except Exception as e:  # 429 וכו': עוצרים ושומרים מה שהיה
                print(f"עצירה ב-{q['id']}: {type(e).__name__}: {e}")
                break
            rec.update({"id": q["id"], "type": q["type"], "model": model})
            if not rec["success"]:
                rec["failure"] = classify_failure(q, rec)
            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            f.flush()
            print(f"{q['id']:4} {'✅' if rec['success'] else '❌'}  requests={res.n_requests}")
            time.sleep(delay)


def summary():
    print(f"{'model':35} {'k/n':>7} {'wilson 95%':>16}  regular  edge  no_answer  avg_req")
    for p in sorted(RESULTS.glob("*.jsonl")):
        recs = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines()]
        k, n = sum(r["success"] for r in recs), len(recs)
        lo, hi = wilson(k, n)
        by = {}
        for t in ("regular", "edge", "no_answer"):
            sub = [r for r in recs if r["type"] == t]
            by[t] = f"{sum(r['success'] for r in sub)}/{len(sub)}"
        avg_req = sum(r["n_requests"] for r in recs) / max(n, 1)
        print(f"{recs[0]['model']:35} {k:>3}/{n:<3} [{lo:.2f}, {hi:.2f}]    "
              f"{by['regular']:>6} {by['edge']:>5} {by['no_answer']:>9}  {avg_req:.1f}")
        fails = [r.get("failure") for r in recs if not r["success"]]
        if fails:
            print("   כשלים:", {f: fails.count(f) for f in set(fails)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--delay", type=float, default=2.0, help="שניות בין שאלות, כדי לא להיתקע במגבלת קצב")
    a = ap.parse_args()
    if a.summary:
        summary()
    elif a.model:
        run(a.model, a.delay)
    else:
        ap.print_help()
