"""
שלושת הכלים של הסוכן.
כל כלי הוא פונקציה דטרמיניסטית שמחזירה dict (שנשלח למודל כ-JSON).
בשגיאה מחזירים {"error": "..."} ולא זורקים חריגה.
"""
import re
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).parent / "data" / "northwind.db"
MAX_ROWS = 50

# מילים שאסור שיופיעו בשאילתה. הבדיקה נעשית בקוד, לא בפרומפט (מפגש 10).
FORBIDDEN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|vacuum|reindex)\b",
    re.IGNORECASE,
)


def _connect():
    # mode=ro: החיבור עצמו לקריאה בלבד, גם אם הבדיקה למעלה תפספס משהו
    return sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True)


def list_tables() -> dict:
    with _connect() as con:
        rows = con.execute(
            "SELECT name, type FROM sqlite_master "
            "WHERE type IN ('table','view') AND name NOT LIKE 'sqlite_%' ORDER BY type, name"
        ).fetchall()
    return {
        "tables": [r[0] for r in rows if r[1] == "table"],
        "views": [r[0] for r in rows if r[1] == "view"],
    }


def describe_table(table: str) -> dict:
    names = list_tables()
    if table not in names["tables"] + names["views"]:
        return {"error": f"הטבלה '{table}' לא קיימת. השתמש ב-list_tables כדי לראות את השמות."}
    with _connect() as con:
        cols = con.execute(f'PRAGMA table_info("{table}")').fetchall()
        cur = con.execute(f'SELECT * FROM "{table}" LIMIT 3')
        sample = [dict(zip([d[0] for d in cur.description], r)) for r in cur.fetchall()]
    return {
        "table": table,
        "columns": [{"name": c[1], "type": c[2]} for c in cols],
        "sample_rows": sample,
    }


def schema_summary() -> str:
    """מבנה המסד בשורה לכל טבלה: Table(col1, col2, ...). נכנס ל-system prompt כדי לחסוך בקשות."""
    lines = []
    with _connect() as con:
        for t in list_tables()["tables"]:
            cols = ", ".join(c[1] for c in con.execute(f'PRAGMA table_info("{t}")'))
            lines.append(f'"{t}"({cols})' if " " in t else f"{t}({cols})")
    return "\n".join(lines)


def run_select_query(sql: str) -> dict:
    sql = sql.strip().rstrip(";")
    if ";" in sql:
        return {"error": "מותרת שאילתה אחת בלבד."}
    if not re.match(r"^\s*(select|with)\b", sql, re.IGNORECASE):
        return {"error": "מותרות רק שאילתות SELECT. אין לשנות את המסד."}
    if FORBIDDEN.search(sql):
        return {"error": "השאילתה מכילה פקודה שמשנה נתונים, ולכן נדחתה."}
    try:
        with _connect() as con:
            cur = con.execute(sql)
            columns = [d[0] for d in cur.description]
            rows = cur.fetchmany(MAX_ROWS + 1)
    except sqlite3.Error as e:
        return {"error": f"שגיאת SQL: {e}"}
    truncated = len(rows) > MAX_ROWS
    rows = rows[:MAX_ROWS]
    return {
        "columns": columns,
        "rows": [list(r) for r in rows],
        "row_count": len(rows),
        "truncated": truncated,
    }


# ---- ההגדרות שנשלחות למודל (פורמט OpenAI tool calling) ----
TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "list_tables",
            "description": "מחזיר את שמות כל הטבלאות וה-views במסד.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "describe_table",
            "description": "מחזיר את העמודות של טבלה, הסוגים שלהן ו-3 שורות לדוגמה. "
                           "יש להפעיל לפני כתיבת שאילתה על הטבלה.",
            "parameters": {
                "type": "object",
                "properties": {"table": {"type": "string", "description": "שם הטבלה המדויק"}},
                "required": ["table"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_select_query",
            "description": f"מריץ שאילתת SELECT אחת (SQLite) ומחזיר עד {MAX_ROWS} שורות, או שגיאה.",
            "parameters": {
                "type": "object",
                "properties": {"sql": {"type": "string", "description": "שאילתת SELECT ב-SQLite"}},
                "required": ["sql"],
            },
        },
    },
]

TOOL_FUNCTIONS = {
    "list_tables": list_tables,
    "describe_table": describe_table,
    "run_select_query": run_select_query,
}
