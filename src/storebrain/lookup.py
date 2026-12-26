"""Product search and "bought together", shared by the full app (serving.py) and the small online demo (bundle.py)."""
import numpy as np

from src.storebrain.words import word_forms


def search(products, text: str, n: int = 5) -> list:
    """Look a product up by words in its description; "teacups" also finds "teacup", "boxes" also "box"."""
    words = text.upper().split()
    mask = np.ones(len(products), dtype=bool)
    for w in words:
        mask &= np.any([products["description"].str.contains(f, regex=False).values for f in word_forms(w)], axis=0)
    hits = products[mask].sort_values("units_sold", ascending=False).head(n)
    return [{"stock_code": r.stock_code, "description": r.description, "median_price_gbp": round(r.median_price, 2)}
            for r in hits.itertuples()]


def together(rec: dict, stock_code: str, n: int = 5) -> list:
    """Products customers also bought together with this one."""
    code = str(stock_code).strip().upper()
    return [{"stock_code": c, "description": rec["names"].get(c, "?"), "similarity": round(s, 3)}
            for c, s in rec["neighbours"].get(code, [])[:n]]
