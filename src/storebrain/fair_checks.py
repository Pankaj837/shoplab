"""Two harder comparisons for the front page: the churn model against a simple three-number model (not only one number), and
the recommender the way a product page uses it (one product in, not a whole basket).

Run:  setup/py.sh -m src.storebrain.fair_checks
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline

from src.common.paths import MODELS
from src.common.report import save_json
from src.storebrain.basket import SPLIT_DATE, baskets_from_sales, build_recommenders
from src.storebrain.data import FEATURES, build_split, load_tables
from src.storebrain.modeling import log_scaled

SIMPLE = ["recency_days", "orders_total", "revenue_total"]         # the classic recency, frequency, money


def churn(sales, returns) -> dict:
    train, val, test = build_split(sales, returns)
    seen, y = pd.concat([train, val]), test["churned"].to_numpy()            # the deployed model learned from both, too
    simple = make_pipeline(log_scaled(), LogisticRegression(max_iter=2000)).fit(seen[SIMPLE], seen["churned"])
    s = simple.predict_proba(test[SIMPLE])[:, 1]
    m = joblib.load(MODELS / "churned_lightgbm.joblib")["model"].predict_proba(test[FEATURES])[:, 1]
    rng, gaps = np.random.default_rng(0), []
    for _ in range(1000):
        i = rng.integers(0, len(y), len(y))                                  # the same customers for both models
        gaps.append(roc_auc_score(y[i], m[i]) - roc_auc_score(y[i], s[i]))
    top = np.argsort(-m)[:len(y) // 5]
    return {"simple_model": "logistic regression on " + ", ".join(SIMPLE), "simple_auc": roc_auc_score(y, s),
            "deployed_auc": roc_auc_score(y, m), "deployed_minus_simple_95": np.quantile(gaps, [0.025, 0.975]).tolist(),
            "share_who_left_in_riskiest_fifth": float(y[top].mean()), "share_who_left_overall": float(y.mean())}


def one_product(sales, n=3000, seed=0) -> dict:
    """Same test baskets and hidden items as basket.hit_rate_at_k, but the recommender sees one random other product."""
    baskets = baskets_from_sales(sales)
    first = sales.groupby("invoice")["invoice_date"].min().reindex(baskets.index)
    pool = [b for b in baskets[first >= SPLIT_DATE] if len(b) >= 3]
    out = {}
    for name, suggest in build_recommenders(baskets[first < SPLIT_DATE]).items():
        rng, pick = np.random.default_rng(seed), np.random.default_rng(seed + 1)
        chosen = rng.choice(len(pool), min(n, len(pool)), replace=False)
        ranks = []
        for i in chosen:
            basket = sorted(pool[i])
            hidden = basket[int(rng.integers(len(basket)))]
            rest = [x for x in basket if x != hidden]
            top = suggest([rest[int(pick.integers(len(rest)))]], 10)
            ranks.append(top.index(hidden) + 1 if hidden in top else 99)
        out[name] = {"hit_rate_top_10": float(np.mean(np.array(ranks) <= 10)), "hit_rate_top_5": float(np.mean(np.array(ranks) <= 5)),
                     "baskets_tested": len(chosen)}
    return out


def main():
    sales, returns, _ = load_tables()
    out = {"churn": churn(sales, returns), "recommend_from_one_product": one_product(sales)}
    save_json("storebrain", "fair_checks", out)
    print(out)


if __name__ == "__main__":
    main()
