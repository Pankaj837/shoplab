"""Functions other parts of the project call: the dashboard (P1), the agent (P3) and the API (P4).

Everything is read-only. Models are loaded once.
"""
from functools import lru_cache

import joblib
import numpy as np
import pandas as pd
import shap

from src.common.paths import MODELS
from src.storebrain.clv_probabilistic import predict_table, purchase_days
from src.storebrain.data import FEATURES, connect, latest_features, load_tables

HIGH_RISK_TOP = 0.20           # "high" = the riskiest 20% of active customers. The score is for ranking, not a probability.


@lru_cache(maxsize=1)
def _state():
    sales, returns, products = load_tables()
    feats = latest_features(sales, returns).set_index("customer_id")
    churn = joblib.load(MODELS / "churned_lightgbm.joblib")
    ret = joblib.load(MODELS / "will_return_lightgbm.joblib")
    spend = joblib.load(MODELS / "clv_lightgbm.joblib")
    with connect() as con:
        segment_names = pd.read_sql("SELECT customer_id, segment_name FROM customer_segments", con).set_index("customer_id")["segment_name"].to_dict()
    rec = joblib.load(MODELS / "recommender.joblib")
    bg = None                                  # the second opinion on spend (BG/NBD + Gamma-Gamma), if it was built
    if (MODELS / "bgnbd.joblib").exists():
        today = sales["invoice_date"].max().normalize() + pd.Timedelta(days=1)
        bg = predict_table(purchase_days(sales), today, joblib.load(MODELS / "bgnbd.joblib")).set_index("customer_id")
    churn_score = pd.Series(churn["model"].predict_proba(feats[FEATURES])[:, 1], index=feats.index)
    return {"sales": sales, "returns": returns, "products": products, "feats": feats, "churn": churn,
            "ret": ret, "spend": spend, "bg": bg, "segment_names": segment_names, "rec": rec, "churn_score": churn_score,
            "churn_rank": churn_score.rank(pct=True), "explainer": shap.TreeExplainer(churn["model"])}


def customer_profile(customer_id: int) -> dict:
    """Plain facts and model scores for one customer. Returns {'error': ...} if unknown."""
    st = _state()
    cid = int(customer_id)
    sales = st["sales"]
    mine = sales[sales["customer_id"] == cid]
    if mine.empty:
        return {"error": f"No customer with id {cid} in the store data."}
    out = {
        "customer_id": cid,
        "country": mine["country"].iloc[0],
        "orders": int(mine["invoice"].nunique()),
        "revenue_gbp": round(float(mine["revenue"].sum()), 2),
        "first_order": str(mine["invoice_date"].min().date()),
        "last_order": str(mine["invoice_date"].max().date()),
    }
    if cid in st["feats"].index:
        row = st["feats"].loc[[cid]]
        score = float(st["churn_score"].loc[cid])
        out["active_last_180_days"] = True
        out["churn_score"] = round(score, 3)
        out["churn_risk_percentile"] = round(float(st["churn_rank"].loc[cid]), 3)
        out["churn_risk_band"] = "high" if st["churn_rank"].loc[cid] > 1 - HIGH_RISK_TOP else "normal"
        raw = float(st["spend"]["model"].predict(row[FEATURES])[0])
        boosted = max(0.0, raw if st["spend"]["scale"] == "gbp" else float(np.expm1(raw)))
        bg = st["bg"]
        if bg is not None and cid in bg.index:
            # chosen on the validation month: the lowest pound error of the methods compared in section 3b, by a small margin
            # (some section 3 models were lower there but were not compared). On the test month it beats gradient boosting
            # alone, though BG/NBD alone was lower still (1-storebrain/RESULTS.md, section 3b)
            stat = float(bg.loc[cid, "bg_expected_spend"])
            out["predicted_spend_next_90_days_gbp"] = round((boosted + stat) / 2, 2)
            out["spend_parts_gbp"] = {"gradient boosting": round(boosted, 2), "BG/NBD + Gamma-Gamma": round(stat, 2)}
            out["expected_orders_next_90_days"] = round(float(bg.loc[cid, "bg_expected_orders"]), 2)
        else:
            out["predicted_spend_next_90_days_gbp"] = round(boosted, 2)
        out["will_return_score"] = round(float(st["ret"]["model"].predict_proba(row[FEATURES])[:, 1][0]), 3)
        sv = st["explainer"].shap_values(row[FEATURES])
        sv = sv[1] if isinstance(sv, list) else sv
        # the season is the same for everybody today, so it says nothing about this customer
        order = [i for i in np.argsort(-np.abs(sv[0])) if not FEATURES[i].startswith("season_")][:3]
        out["churn_drivers"] = [{"feature": FEATURES[i], "value": float(row[FEATURES].iloc[0, i]),
                                 "pushes": "towards leaving" if sv[0][i] > 0 else "towards staying"} for i in order]
    else:
        out["active_last_180_days"] = False
        out["note"] = "No order in the last 180 days, so the churn model does not score this customer."
    names = st["segment_names"]
    out["segment"] = names.get(cid, "not assigned")
    return out


def recommend(stock_code: str, n: int = 5) -> list:
    """Products customers also bought together with this one."""
    rec = _state()["rec"]
    code = str(stock_code).strip().upper()
    if code not in rec["neighbours"]:
        return []
    return [{"stock_code": c, "description": rec["names"].get(c, "?"), "similarity": round(s, 3)}
            for c, s in rec["neighbours"][code][:n]]


def find_product(text: str, n: int = 5) -> list:
    """Look a product up by words in its description; "teacups" also finds "teacup", "boxes" also "box"."""
    products = _state()["products"]
    words = text.upper().split()
    mask = np.ones(len(products), dtype=bool)
    for w in words:
        forms = {w} | {w[:-len(end)] for end in ("S", "ES") if w.endswith(end) and not w.endswith("SS") and len(w) - len(end) >= 3}
        mask &= np.any([products["description"].str.contains(f, regex=False).values for f in forms], axis=0)
    hits = products[mask].sort_values("units_sold", ascending=False).head(n)
    return [{"stock_code": r.stock_code, "description": r.description, "median_price_gbp": round(r.median_price, 2)}
            for r in hits.itertuples()]


def top_churn_risk(n: int = 20) -> pd.DataFrame:
    st = _state()
    f = st["feats"].copy()
    f["churn_score"] = st["churn_score"]
    return f.sort_values("churn_score", ascending=False).head(n)[["churn_score", "recency_days", "orders_total", "revenue_total"]]
