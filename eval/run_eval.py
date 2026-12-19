"""
הערכת הסוכן והשוואה בין מודלים (סעיף 7 בהנחיות).

הרצה:
    python eval/run_eval.py --model "Llama 3.3 70B (Groq)"
    python eval/run_eval.py --summary          # טבלת סיכום מכל הריצות שנשמרו

כל ריצה מתחילה בשיחה חדשה. התוצאות נשמרות ב-eval/results/<model>.jsonl,
כך שאפשר לעצור ולהמשיך (שאלות שכבר נענו מדולגות).
"""
import argparse
import json
import math
import re
import sys
import time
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
NUM_RE = re.compile(r"-?\d[\d,]*\.?\d*")


def _numbers_in(text: str):
    out = []
    for m in NUM_RE.findall(text):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            pass
    return out


def _value_in_answer(value, answer: str, nums) -> bool:
    if isinstance(value, (int, float)):
        # סובלנות של 0.5% או 0.01, כי המודל עשוי לעגל
        return any(abs(x - value) <= max(0.01, abs(value) * 0.005) for x in nums)
    norm = lambda t: " ".join(str(t).split()).lower()   # מתעלם מרווחים כפולים ומאותיות גדולות
    return norm(value) in norm(answer)


def is_correct(q: dict, answer: str) -> bool:
    if q["type"] == "no_answer":
        return NO_ANSWER_PREFIX in answer
    if NO_ANSWER_PREFIX in answer:
        return False
    ref = run_select_query(q["ref_sql"])
    if "error" in ref:
        raise ValueError(f"שאילתת הייחוס של {q['id']} שגויה: {ref['error']}")
    idx = [ref["columns"].index(c) for c in q["check"]]
    nums = _numbers_in(answer)
    return all(_value_in_answer(row[i], answer, nums) for row in ref["rows"] for i in idx)


# ---------- סיווג כשלים (למודל שנבחר) ----------
def classify_failure(q: dict, rec: dict) -> str:
    tools_used = [s["tool"] for s in rec["steps"]]
    if q["type"] == "no_answer":
        return "המציא תשובה" if "run_select_query" in tools_used else "לא סירב בניסוח הנדרש"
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
                rec["success"] = is_correct(q, res.answer)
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
