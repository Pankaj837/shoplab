"""A small copy of what the online demo needs (demo/bundle), so it runs without the shop database and the trained models.

The full app works a customer's scores out live. Here the same answers were worked out beforehand, for every customer in
the data. Data: UCI Online Retail II (CC BY 4.0); customers are numbers, there are no names or addresses in it.

Run:  setup/py.sh -m src.storebrain.bundle          (needs the database and the trained models)
"""
import gzip
import json
from functools import lru_cache

import pandas as pd

from src.common.paths import ROOT
from src.storebrain import lookup

FOLDER = ROOT / "demo" / "bundle"
FILE = FOLDER / "storebrain.json.gz"
RISK_ROWS, NEIGHBOURS = 25, 8


@lru_cache(maxsize=1)
def _state():
    d = json.loads(gzip.decompress(FILE.read_bytes()))
    d["products"] = pd.DataFrame(d["products"])
    return d


def customer_profile(customer_id: int) -> dict:
    return _state()["customers"].get(str(int(customer_id))) or {"error": f"No customer with id {int(customer_id)} in the store data."}


def top_churn_risk(n: int = RISK_ROWS) -> pd.DataFrame:
    return pd.DataFrame(_state()["risk"]).set_index("customer_id").head(n)


def find_product(text: str, n: int = 5) -> list:
    return lookup.search(_state()["products"], text, n)


def recommend(stock_code: str, n: int = 5) -> list:
    return lookup.together(_state(), stock_code, n)


def main():
    from src.storebrain import serving
    st = serving._state()
    rec, products = st["rec"], st["products"]
    out = {"customers": {str(c): serving.customer_profile(c) for c in sorted(int(c) for c in st["sales"]["customer_id"].dropna().unique())},
           "risk": serving.top_churn_risk(RISK_ROWS).reset_index().to_dict("records"),
           "products": products[["stock_code", "description", "units_sold", "median_price"]].to_dict("list"),
           "neighbours": {k: [(c, round(s, 3)) for c, s in v[:NEIGHBOURS]] for k, v in rec["neighbours"].items()},
           "names": rec["names"]}
    FOLDER.mkdir(parents=True, exist_ok=True)
    FILE.write_bytes(gzip.compress(json.dumps(out, separators=(",", ":")).encode(), 9, mtime=0))
    print(f"{len(out['customers'])} customers, {len(products)} products, {FILE.stat().st_size / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
