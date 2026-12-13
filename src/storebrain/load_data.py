"""Step 1.1 - load the raw Online Retail II sheets, clean them, store them in SQLite.

Run:  setup/py.sh -m src.storebrain.load_data
Cleaning rules are in clean() so tests can check them on tiny examples.
"""
import json
import sqlite3
import time

import pandas as pd

from src.common.paths import DB_PATH, RAW_XLSX, REPORT_DIRS

# Codes that are fees, postage, samples, tests: they are not products.
PRODUCT_CODE = r"^\d{5}"


def read_raw(path=RAW_XLSX) -> pd.DataFrame:
    """Both sheets of the workbook (Dec 2009 - Dec 2010 and Dec 2010 - Dec 2011)."""
    sheets = pd.read_excel(path, sheet_name=None, dtype={"Invoice": str, "StockCode": str})
    return pd.concat(sheets.values(), ignore_index=True)


def clean(raw: pd.DataFrame):
    """Returns (tables, stats). Nothing is dropped silently: every rule is counted."""
    df = raw.rename(columns={
        "Invoice": "invoice", "StockCode": "stock_code", "Description": "description",
        "Quantity": "quantity", "InvoiceDate": "invoice_date", "Price": "price",
        "Customer ID": "customer_id", "Country": "country"})
    stats = {"raw_rows": len(df)}

    dup = df.duplicated()
    stats["exact_duplicate_rows_dropped"] = int(dup.sum())
    df = df[~dup].copy()

    df["invoice"] = df["invoice"].astype(str)
    df["stock_code"] = df["stock_code"].astype(str).str.strip().str.upper()
    df["invoice_date"] = pd.to_datetime(df["invoice_date"])
    df["customer_id"] = df["customer_id"].astype("Int64")
    df["is_cancel"] = df["invoice"].str.startswith("C")
    df["is_product"] = df["stock_code"].str.match(PRODUCT_CODE)

    stats["non_product_rows_dropped"] = int((~df["is_product"]).sum())
    df = df[df["is_product"]]

    df["revenue"] = df["quantity"] * df["price"]
    returns = df[df["is_cancel"] & (df["quantity"] < 0)].copy()
    sales = df[~df["is_cancel"] & (df["quantity"] > 0) & (df["price"] > 0)].copy()
    stats["sales_rows"] = len(sales)
    stats["return_rows"] = len(returns)
    stats["other_rows_dropped"] = len(df) - len(sales) - len(returns)  # zero price, negative stock fixes
    stats["sales_rows_without_customer"] = int(sales["customer_id"].isna().sum())

    names = (df.dropna(subset=["description"])
               .assign(description=lambda d: d["description"].astype(str).str.strip().str.upper())
               .groupby("stock_code")["description"]
               .agg(lambda s: s.value_counts().index[0]))
    products = (sales.groupby("stock_code")
                     .agg(median_price=("price", "median"), units_sold=("quantity", "sum"),
                          first_sold=("invoice_date", "min")).reset_index())
    products["description"] = products["stock_code"].map(names)
    products = products.dropna(subset=["description"])

    known = sales.dropna(subset=["customer_id"])
    customers = (known.groupby("customer_id")
                      .agg(country=("country", lambda s: s.value_counts().index[0]),
                           first_order=("invoice_date", "min"), last_order=("invoice_date", "max"))
                      .reset_index())
    stats.update(products=len(products), customers=len(customers),
                 date_from=str(sales["invoice_date"].min()), date_to=str(sales["invoice_date"].max()))
    keep = ["invoice", "stock_code", "quantity", "invoice_date", "price", "customer_id", "country", "revenue"]
    return {"sales": sales[keep], "returns": returns[keep],
            "products": products, "customers": customers}, stats


def write_db(tables, path=DB_PATH):
    if path.exists():
        path.unlink()
    with sqlite3.connect(path) as con:
        for name, frame in tables.items():
            out = frame.copy()
            for col in out.columns:
                if pd.api.types.is_datetime64_any_dtype(out[col]):
                    out[col] = out[col].dt.strftime("%Y-%m-%d %H:%M:%S")
            out.to_sql(name, con, index=False)
        con.executescript("""
            CREATE INDEX idx_sales_invoice ON sales(invoice);
            CREATE INDEX idx_sales_customer ON sales(customer_id);
            CREATE INDEX idx_sales_stock ON sales(stock_code);
            CREATE INDEX idx_sales_date ON sales(invoice_date);
            CREATE INDEX idx_returns_customer ON returns(customer_id);
            CREATE INDEX idx_returns_date ON returns(invoice_date);
            CREATE INDEX idx_products_stock ON products(stock_code);""")


def main():
    t0 = time.time()
    raw = read_raw()
    tables, stats = clean(raw)
    write_db(tables)
    stats["seconds"] = round(time.time() - t0)
    (REPORT_DIRS["storebrain"] / "cleaning_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
