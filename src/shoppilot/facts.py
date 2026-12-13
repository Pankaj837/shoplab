"""Facts for the weekly report, computed in code (never by a language model). Standard library only,
so the CrewAI version (its own environment) can use it too.
"""
import re
import sqlite3
from datetime import date, timedelta

from src.common.paths import DB_PATH

DEFAULT_END = date(2011, 12, 4)          # the last full week (Mon 28 Nov - Sun 4 Dec 2011) in the data


def _rows(sql, *args):
    con = sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)
    try:
        return con.execute(sql, args).fetchall()
    finally:
        con.close()


def _window(end: date, days: int = 7):
    start = end - timedelta(days=days - 1)
    return start.isoformat(), (end + timedelta(days=1)).isoformat()      # [start, end+1)


def _change(now, before):
    return None if not before else round(100 * (now - before) / before, 1)


def sales_facts(end: date = DEFAULT_END) -> dict:
    def totals(e):
        a, b = _window(e)
        rev, orders, units = _rows("SELECT COALESCE(SUM(revenue),0), COUNT(DISTINCT invoice), COALESCE(SUM(quantity),0) "
                                   "FROM sales WHERE invoice_date >= ? AND invoice_date < ?", a, b)[0]
        return {"revenue_gbp": round(rev), "orders": orders, "units": units}
    now, prev, year = totals(end), totals(end - timedelta(days=7)), totals(end - timedelta(days=364))
    a, b = _window(end)
    countries = _rows("SELECT country, ROUND(SUM(revenue)) FROM sales WHERE invoice_date >= ? AND invoice_date < ? "
                      "GROUP BY country ORDER BY 2 DESC LIMIT 4", a, b)
    return {"week_start": a, "week_end": end.isoformat(), "this_week": now, "last_week": prev, "same_week_last_year": year,
            "revenue_change_vs_last_week_pct": _change(now["revenue_gbp"], prev["revenue_gbp"]),
            "revenue_change_vs_last_year_pct": _change(now["revenue_gbp"], year["revenue_gbp"]),
            "top_countries": [{"country": c, "revenue_gbp": int(r)} for c, r in countries]}


def product_facts(end: date = DEFAULT_END) -> dict:
    a, b = _window(end)
    # Totals are worked out on the week's rows first (using the date index), then joined to the names.
    # "+stock_code" stops SQLite choosing the product-code index, which means a random read for every sale ever made.
    top = _rows("SELECT p.description, ROUND(t.rev), t.units FROM (SELECT +stock_code AS code, SUM(revenue) AS rev, SUM(quantity) AS units "
                "FROM sales WHERE invoice_date >= ? AND invoice_date < ? GROUP BY +stock_code ORDER BY rev DESC LIMIT 5) t "
                "JOIN products p ON p.stock_code = t.code ORDER BY t.rev DESC", a, b)
    returned = _rows("SELECT p.description, ROUND(t.value) FROM (SELECT +stock_code AS code, -SUM(revenue) AS value FROM returns "
                     "WHERE invoice_date >= ? AND invoice_date < ? GROUP BY +stock_code ORDER BY value DESC LIMIT 3) t "
                     "JOIN products p ON p.stock_code = t.code ORDER BY t.value DESC", a, b)
    return {"top_products": [{"product": d, "revenue_gbp": int(r), "units": u} for d, r, u in top],
            "most_returned": [{"product": d, "value_gbp": int(v)} for d, v in returned]}


def customer_facts(end: date = DEFAULT_END) -> dict:
    a, b = _window(end)
    buyers = _rows("SELECT COUNT(DISTINCT customer_id) FROM sales WHERE invoice_date >= ? AND invoice_date < ? AND customer_id IS NOT NULL", a, b)[0][0]
    new = _rows("SELECT COUNT(*) FROM customers WHERE first_order >= ? AND first_order < ?", a, b)[0][0]
    segs = []
    if _rows("SELECT COUNT(*) FROM sqlite_master WHERE name='customer_segments'")[0][0]:
        segs = _rows("SELECT g.segment_name, COUNT(DISTINCT s.customer_id), ROUND(SUM(s.revenue)) FROM sales s "
                     "JOIN customer_segments g USING (customer_id) WHERE s.invoice_date >= ? AND s.invoice_date < ? "
                     "GROUP BY g.segment_name ORDER BY 3 DESC", a, b)
    return {"buying_customers": buyers, "new_customers": new,
            "by_segment": [{"segment": n, "customers": c, "revenue_gbp": int(r)} for n, c, r in segs]}


def numbers_in(text: str) -> set:
    return {n.replace(",", "").rstrip(".") for n in re.findall(r"\d[\d,]*(?:\.\d+)?", text)}


def unsupported_numbers(narrative: str, facts) -> list:
    """Numbers written by the model that are not in the facts (after rounding to thousands is also allowed)."""
    allowed = set()

    def walk(x):
        if isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, (int, float)) and not isinstance(x, bool):
            for v in (x, abs(x), round(x), round(abs(x))):
                allowed.add(f"{v:g}" if isinstance(v, float) else str(v))
            if abs(x) >= 1000:
                allowed.add(f"{abs(x) / 1000:.0f}")
                allowed.add(f"{abs(x) / 1000:.1f}")
        elif isinstance(x, str):
            allowed.update(numbers_in(x))
            allowed.update(str(int(n)) for n in re.findall(r"\d+", x))
    walk(facts)
    return sorted(n for n in numbers_in(narrative) if n not in allowed)
