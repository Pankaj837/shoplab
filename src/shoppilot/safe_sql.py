"""Read-only SQL for the agent. Three layers, because an LLM writes the query:
1. only SELECT / WITH text is accepted, one statement only;
2. SQLite's authorizer refuses everything except reading the allowed tables;
3. a row cap, a value-size cap, an operation budget and a time limit stop huge or endless queries.
"""
import re
import sqlite3
import time

from src.common.paths import DB_PATH

ALLOWED_TABLES = {"sales", "returns", "products", "customers", "customer_segments", "segment_summary"}
MAX_ROWS = 50
MAX_STEPS = 50_000_000          # SQLite virtual machine steps
MAX_CELL = 1_000_000            # bytes in one value: zeroblob(1000000000) would otherwise take a gigabyte in a single step
MAX_SECONDS = 8.0               # steps alone let a sorting join run for half a minute on a laptop
_FORBIDDEN = re.compile(r"\b(attach|detach|pragma|insert|update|delete|drop|alter|create|replace|vacuum|reindex|load_extension)\b", re.I)


class UnsafeSQL(ValueError):
    pass


def _strip_strings(sql: str) -> str:
    return re.sub(r"'(?:[^']|'')*'", "''", sql)


def check_text(sql: str) -> str:
    text = sql.strip().rstrip(";").strip()
    if not text:
        raise UnsafeSQL("Empty query.")
    plain = _strip_strings(text)
    if ";" in plain:
        raise UnsafeSQL("Only one statement is allowed.")
    if "--" in plain or "/*" in plain:
        raise UnsafeSQL("Comments are not allowed.")
    if not re.match(r"^(select|with)\b", plain, re.I):
        raise UnsafeSQL("Only SELECT queries are allowed.")
    bad = _FORBIDDEN.search(plain)
    if bad:
        raise UnsafeSQL(f"The word '{bad.group(0)}' is not allowed.")
    return text


def _authorizer(action, arg1, arg2, db, source):
    if action == sqlite3.SQLITE_SELECT:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION:
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_READ:
        return sqlite3.SQLITE_OK if arg1 in ALLOWED_TABLES else sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_DENY


def run_readonly_sql(sql: str, limit: int = MAX_ROWS, path=DB_PATH) -> dict:
    """Returns {'columns': [...], 'rows': [[...]], 'truncated': bool} or raises UnsafeSQL / sqlite3.Error."""
    text = check_text(sql)
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        steps = {"n": 0}

        stop_at = time.monotonic() + MAX_SECONDS

        def budget():
            steps["n"] += 1
            return 1 if steps["n"] > MAX_STEPS // 1000 or time.monotonic() > stop_at else 0
        con.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, MAX_CELL)
        con.set_authorizer(_authorizer)
        con.set_progress_handler(budget, 1000)
        cur = con.execute(text)
        rows = cur.fetchmany(limit + 1)
        cols = [d[0] for d in cur.description]
        return {"columns": cols, "rows": [list(r) for r in rows[:limit]], "truncated": len(rows) > limit}
    except sqlite3.DatabaseError as e:
        if "not authorized" in str(e) or "prohibited" in str(e):
            raise UnsafeSQL("That table or action is not allowed.") from e
        raise
    finally:
        con.close()
