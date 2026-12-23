"""Order lookup and the refund ledger.

The store data is read-only. Refunds are written to a separate small database (refunds.db), only after
a person approved them. The same checks run before asking for approval and again before writing.
"""
import sqlite3
import time

from src.common.paths import DB_PATH, STATE

LEDGER = STATE / "refunds.db"


class RefundError(ValueError):
    pass


def _store():
    return sqlite3.connect(f"file:{DB_PATH.as_posix()}?mode=ro", uri=True)


def _ledger(path):
    con = sqlite3.connect(path)
    con.execute("CREATE TABLE IF NOT EXISTS refunds (id INTEGER PRIMARY KEY, invoice TEXT, customer_id INTEGER, "
                "amount_gbp REAL, reason TEXT, approved_by TEXT, created TEXT)")
    return con


def get_order(invoice: str, customer_id: int | None = None) -> dict:
    """One order with its lines. If customer_id is given, other people's orders are reported as not found."""
    invoice = str(invoice).strip().upper()
    con = _store()
    try:
        rows = con.execute(
            "SELECT s.stock_code, p.description, s.quantity, s.price, s.revenue, s.invoice_date, s.customer_id, s.country "
            "FROM sales s LEFT JOIN products p ON p.stock_code = s.stock_code WHERE s.invoice = ?", (invoice,)).fetchall()
    finally:
        con.close()
    if not rows or (customer_id is not None and rows[0][6] != customer_id):
        return {"error": f"No order {invoice} was found on this account."}
    return {"invoice": invoice, "customer_id": rows[0][6], "country": rows[0][7], "date": rows[0][5],
            "total_gbp": round(sum(r[4] for r in rows), 2), "line_count": len(rows),
            "lines": [{"stock_code": r[0], "description": r[1], "quantity": r[2], "unit_price_gbp": r[3]} for r in rows[:15]]}


def returned_since(invoice: str) -> float:
    """Value of this order's products that the same customer has sent back since (at most what the order had of each).
    The shop's return records do not say which order they belong to, so this is a warning for the approver, not a rule:
    the money may already have been given back."""
    con = _store()
    try:
        rows = con.execute(
            "SELECT o.value, (SELECT -SUM(r.revenue) FROM returns r WHERE r.customer_id = o.customer_id AND r.stock_code = o.stock_code "
            "AND r.invoice_date >= o.bought) FROM (SELECT customer_id, stock_code, MIN(invoice_date) AS bought, SUM(revenue) AS value "
            "FROM sales WHERE invoice = ? GROUP BY customer_id, stock_code) o", (str(invoice).strip().upper(),)).fetchall()
    finally:
        con.close()
    return round(sum(min(value, back) for value, back in rows if back), 2)


def refunded_so_far(invoice: str, path=LEDGER) -> float:
    con = _ledger(path)
    try:
        return float(con.execute("SELECT COALESCE(SUM(amount_gbp), 0) FROM refunds WHERE invoice = ?",
                                 (str(invoice).strip().upper(),)).fetchone()[0])
    finally:
        con.close()


def check_refund(invoice: str, amount_gbp: float, customer_id: int | None = None, path=LEDGER) -> dict:
    """Raises RefundError if the refund must not even be offered to the approver; returns the order otherwise."""
    order = get_order(invoice, customer_id)
    if "error" in order:
        raise RefundError(order["error"])
    if not round(float(amount_gbp), 2) >= 0.01:          # 0.001 would be recorded as GBP 0.00
        raise RefundError("The refund amount must be at least GBP 0.01.")
    left = order["total_gbp"] - refunded_so_far(order["invoice"], path)
    if amount_gbp > left + 0.005:
        raise RefundError(f"Only GBP {left:.2f} of order {order['invoice']} can still be refunded.")
    return order


def record_refund(invoice: str, amount_gbp: float, reason: str, approved_by: str,
                  customer_id: int | None = None, path=LEDGER) -> int:
    order = check_refund(invoice, amount_gbp, customer_id, path)
    if not approved_by:
        raise RefundError("A refund needs the name of the person who approved it.")
    con = _ledger(path)
    try:
        with con:
            con.execute("BEGIN IMMEDIATE")          # one writer at a time: "how much is left" and the write are one step
            done = con.execute("SELECT COALESCE(SUM(amount_gbp), 0) FROM refunds WHERE invoice = ?", (order["invoice"],)).fetchone()[0]
            if amount_gbp > order["total_gbp"] - done + 0.005:
                raise RefundError(f"Only GBP {order['total_gbp'] - done:.2f} of order {order['invoice']} can still be refunded.")
            cur = con.execute("INSERT INTO refunds (invoice, customer_id, amount_gbp, reason, approved_by, created) VALUES (?,?,?,?,?,?)",
                              (order["invoice"], order["customer_id"], round(float(amount_gbp), 2), reason[:300], approved_by,
                               time.strftime("%Y-%m-%d %H:%M:%S")))
        return int(cur.lastrowid)
    finally:
        con.close()
