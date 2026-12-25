"""
מסכם את תוצאות ההערכה לדוח ולעמוד הנחיתה (סעיף 7 בהנחיות).

הרצה (אחרי שהרצתן את run_eval.py על כל המודלים):
    py -m pip install matplotlib
    py eval/make_report.py

יוצר:
    eval/results/summary.md   טבלת k/n, רווח וילסון 95%, פירוק לפי סוג שאלה, בקשות לריצה, וסוגי כשלים
    eval/results/wilson.png   גרף שיעור הצלחה לכל מודל עם רווח וילסון כקו שגיאה
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from run_eval import RESULTS, wilson  # noqa: E402

TYPES = [("regular", "רגילות"), ("edge", "מקרי קצה"), ("no_answer", "בלי תשובה")]


def load():
    runs = {}
    for p in sorted(RESULTS.glob("*.jsonl")):
        recs = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
        if recs:
            runs[recs[0]["model"]] = recs
    return runs


def main():
    runs = load()
    if not runs:
        sys.exit("אין תוצאות ב-eval/results. קודם מריצים את run_eval.py.")

    rows, lines = [], []
    lines.append("| מודל | k/n | שיעור הצלחה | רווח וילסון 95% | " + " | ".join(t[1] for t in TYPES) + " | בקשות לריצה (ממוצע) |")
    lines.append("|---|---|---|---|" + "---|" * len(TYPES) + "---|")
    for model, recs in runs.items():
        k, n = sum(r["success"] for r in recs), len(recs)
        lo, hi = wilson(k, n)
        by = []
        for t, _ in TYPES:
            sub = [r for r in recs if r["type"] == t]
            by.append(f"{sum(r['success'] for r in sub)}/{len(sub)}")
        avg_req = sum(r["n_requests"] for r in recs) / n
        rows.append((model, k, n, lo, hi, avg_req))
        lines.append(f"| {model} | {k}/{n} | {k / n:.0%} | [{lo:.2f}, {hi:.2f}] | " + " | ".join(by) + f" | {avg_req:.1f} |")

    # האם הרווחים חופפים? (מה שקובע מה מותר לכתוב בדוח)
    lines.append("")
    best = max(rows, key=lambda r: r[1] / r[2])
    for r in rows:
        if r is best:
            continue
        overlap = not (r[4] < best[3] or best[4] < r[3])
        verdict = ("הרווחים חופפים: אי אפשר לקבוע בסט בגודל הזה שמודל אחד טוב יותר"
                   if overlap else "הרווחים לא חופפים: ההבדל ברור")
        lines.append(f"- {best[0]} מול {r[0]}: {verdict}")

    # סוגי כשלים לכל מודל
    lines.append("")
    lines.append("### סוגי כשלים")
    for model, recs in runs.items():
        fails = [r.get("failure", "לא סווג") for r in recs if not r["success"]]
        counts = {f: fails.count(f) for f in sorted(set(fails))}
        ids = [r["id"] for r in recs if not r["success"]]
        lines.append(f"- **{model}**: {counts or 'אין כשלים'}" + (f" (שאלות: {', '.join(ids)})" if ids else ""))

    # תקציב: R × N
    lines.append("")
    lines.append("### תקציב")
    for model, _, n, _, _, avg_req in rows:
        lines.append(f"- {model}: בערך {avg_req:.1f} בקשות לשאלה × {n} שאלות = כ-{avg_req * n:.0f} בקשות לריצה מלאה. "
                     "להשוות למכסה היומית בעמוד Usage של Google AI Studio, ולכתוב את תאריך הבדיקה.")

    out = RESULTS / "summary.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nנשמר: {out}")

    # גרף וילסון
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker
    except ImportError:
        print("לגרף צריך matplotlib:  py -m pip install matplotlib")
        return
    names = [r[0].replace(" (Google)", "").replace(" (Groq)", "") for r in rows]
    rates = [r[1] / r[2] for r in rows]
    err = [[p - r[3] for p, r in zip(rates, rows)], [r[4] - p for p, r in zip(rates, rows)]]
    fig, ax = plt.subplots(figsize=(7, 3.8), dpi=150)
    bars = ax.bar(names, rates, color="#2563eb", width=0.55, yerr=err, capsize=8,
                  error_kw={"ecolor": "#1e293b", "elinewidth": 1.4})
    for b, r in zip(bars, rows):
        ax.text(b.get_x() + b.get_width() / 2, 0.03, f"{r[1]}/{r[2]}", ha="center", color="white", fontsize=10, weight="bold")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Success rate")
    ax.set_title(f"Success rate per model (95% Wilson interval), n = {rows[0][2]}")
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    png = RESULTS / "wilson.png"
    fig.savefig(png)
    print(f"נשמר: {png}")


if __name__ == "__main__":
    main()
