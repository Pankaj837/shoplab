"""Graph database of customers and products (Kuzu, Cypher), and questions answered with Cypher.

(Customer)-[:BOUGHT {times, spent}]->(Product)-[:SIMILAR {score}]->(Product)
The 500 best-selling products are loaded. A language model may write Cypher; only read queries are run.

Run:  setup/py.sh -m src.shoppilot.product_graph ["which products do buyers of the regency cakestand also buy?"]
"""
import re
import shutil
import sys
import tempfile
from pathlib import Path

import joblib
import pandas as pd

from src.common.paths import MODELS, PROCESSED
from src.storebrain.data import connect

GRAPH_PATH = PROCESSED / "product_graph.kuzu"
TOP_PRODUCTS = 500
SCHEMA = """Nodes: Product(code STRING, name STRING, price DOUBLE), Customer(id INT64, country STRING).
Relationships: (Customer)-[:BOUGHT {times INT64, spent DOUBLE}]->(Product), (Product)-[:SIMILAR {score DOUBLE}]->(Product).
Product names are UPPER CASE. Use  p.name CONTAINS 'WORD'  to find products.
Give a relationship a variable to read its properties (b.times); never write properties inside the pattern.
Example: MATCH (c:Customer {country: 'Spain'})-[b:BOUGHT]->(p:Product) RETURN p.name, sum(b.times) AS bought ORDER BY bought DESC LIMIT 5"""
_WRITE = re.compile(r"\b(create|delete|detach|set|merge|drop|alter|copy|load|install|attach|export|import|call|begin|commit|rollback|use)\b", re.I)


def build(path=GRAPH_PATH, top=TOP_PRODUCTS):
    import kuzu
    for p in path.parent.glob(path.name + "*"):
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    with connect() as con:
        # only an int is put into this query, so nothing can be injected
        products = pd.read_sql(f"SELECT stock_code AS code, description AS name, median_price AS price FROM products "  # nosec B608
                               f"ORDER BY units_sold DESC LIMIT {int(top)}", con).drop_duplicates("code")
        bought = pd.read_sql("SELECT customer_id, stock_code AS code, COUNT(DISTINCT invoice) AS times, SUM(revenue) AS spent "
                             "FROM sales NOT INDEXED WHERE customer_id IS NOT NULL GROUP BY customer_id, stock_code", con)   # straight scan
        customers = pd.read_sql("SELECT customer_id AS id, country FROM customers", con)
    bought = bought[bought["code"].isin(set(products["code"]))].astype({"customer_id": "int64", "times": "int64"})
    customers = customers[customers["id"].isin(set(bought["customer_id"]))].astype({"id": "int64"})
    neighbours = joblib.load(MODELS / "recommender.joblib")["neighbours"]
    codes = set(products["code"])
    similar = pd.DataFrame([(a, b, float(s)) for a in products["code"] for b, s in neighbours.get(a, [])[:5] if b in codes],
                           columns=["a", "b", "score"])
    db = kuzu.Database(str(path))
    con = kuzu.Connection(db)
    con.execute("CREATE NODE TABLE Product(code STRING, name STRING, price DOUBLE, PRIMARY KEY(code))")
    con.execute("CREATE NODE TABLE Customer(id INT64, country STRING, PRIMARY KEY(id))")
    con.execute("CREATE REL TABLE BOUGHT(FROM Customer TO Product, times INT64, spent DOUBLE)")
    con.execute("CREATE REL TABLE SIMILAR(FROM Product TO Product, score DOUBLE)")
    with tempfile.TemporaryDirectory() as tmp:                 # via parquet files: Kuzu cannot read pandas 3 string columns directly
        for table, frame in (("Product", products), ("Customer", customers), ("BOUGHT", bought), ("SIMILAR", similar)):
            file = Path(tmp) / f"{table}.parquet"
            frame.to_parquet(file, index=False)
            con.execute(f"COPY {table} FROM '{file.as_posix()}'")
    con.close()
    db.close()
    con = kuzu.Connection(kuzu.Database(str(path), read_only=True))      # questions can never change the graph
    return con, {"products": len(products), "customers": len(customers), "bought": len(bought), "similar": len(similar)}


def check_cypher(query: str) -> str:
    """First line of defence against a write query; the second is that the database is opened read-only (build)."""
    text = query.strip().strip("`").rstrip(";").strip()
    if text.lower().startswith("cypher"):
        text = text[6:].strip()
    if re.search(r"/\*|//|`", text):          # a quote inside a comment or `name` once hid a CREATE from the checks below
        raise ValueError("Comments and backquoted names are not allowed.")
    plain = re.sub(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"", "''", text)
    if not re.match(r"^match\b", plain, re.I) or ";" in plain or _WRITE.search(plain) or not re.search(r"\breturn\b", plain, re.I):
        raise ValueError("Only a single read query (MATCH ... RETURN) is allowed.")
    return text if re.search(r"\blimit\b", plain, re.I) else text + " LIMIT 25"


def run(con, query: str) -> list:
    res = con.execute(check_cypher(query))
    cols = res.get_column_names()
    rows = []
    while res.has_next() and len(rows) < 25:
        rows.append(dict(zip(cols, res.get_next())))
    return rows


ALSO_BOUGHT = """MATCH (p:Product)<-[:BOUGHT]-(c:Customer)-[:BOUGHT]->(other:Product)
WHERE p.name CONTAINS $word AND NOT other.name CONTAINS $word
RETURN other.name AS product, count(DISTINCT c) AS shared_buyers ORDER BY shared_buyers DESC LIMIT 5"""


def ask(con, llm, question: str) -> dict:
    """Question -> Cypher (written by the model) -> rows. One repair attempt if the query fails."""
    prompt = f"Write ONE Kuzu Cypher read query (MATCH ... RETURN) for the question. Reply with the query only.\n{SCHEMA}\nQuestion: {question}"
    note, query = "", ""
    for _ in range(2):
        query = llm.invoke(prompt + note).content.strip()
        try:
            return {"cypher": check_cypher(query), "rows": run(con, query)}
        except Exception as e:
            note = f"\nYour previous query:\n{query}\nfailed: {e}\nReply with a corrected query only."
    return {"cypher": query, "error": "Could not produce a working query."}


def main():
    con, size = build()
    print("graph:", size)
    res = con.execute(ALSO_BOUGHT, {"word": "REGENCY CAKESTAND"})
    while res.has_next():
        print("  also bought:", res.get_next())
    if len(sys.argv) > 1:
        from src.shoppilot.llm import get_model
        print(ask(con, get_model(), sys.argv[1]))


if __name__ == "__main__":
    main()
