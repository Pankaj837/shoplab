"""How sure can we be of each headline number?  Writes 4-shipit/reports/uncertainty.json and .md.

A score measured on a test set would come out a little differently on another set of the same size. The 95% range says by
how much: for a share of right answers it is the Wilson interval; for ROC-AUC, which is not a simple share, the test
customers are resampled 2,000 times (bootstrap). These ranges cover the luck of the test sample only: not a different
shop, a later year or a different training run.

Run:  setup/py.sh -m src.shipit.uncertainty          (after the StoreBrain, ReviewLens and ShopPilot steps)
"""
import joblib
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

from src.common.markdown import table
from src.common.paths import MODELS, REPORT_DIRS
from src.common.report import load_json, save_json


def share_range(share: float, n: int) -> list:
    """95% Wilson interval for "right in `share` of `n` cases"."""
    ci = binomtest(round(share * n), n).proportion_ci(confidence_level=0.95, method="wilson")
    return [float(ci.low), float(ci.high)]


def bootstrap_range(score, *arrays, n_boot=2000, seed=0) -> list:
    """95% range of score(*arrays) when the rows are resampled with replacement."""
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    values = []
    while len(values) < n_boot:
        pick = rng.integers(0, n, n)
        sample = [a[pick] for a in arrays]
        if sample[0].min() != sample[0].max():            # AUC needs both classes
            values.append(score(*sample))
    lo, hi = np.percentile(values, [2.5, 97.5])
    return [float(lo), float(hi)]


def churn_ranges() -> dict:
    from src.storebrain.data import FEATURES, build_split, load_tables
    sales, returns, _ = load_tables()
    test = build_split(sales, returns)[2]
    model = joblib.load(MODELS / "churned_lightgbm.joblib")["model"]
    y = test["churned"].to_numpy()
    ours = model.predict_proba(test[FEATURES])[:, 1]
    rule = test["recency_days"].to_numpy(dtype=float)
    return {"customers": int(len(y)),
            "model": [float(roc_auc_score(y, ours)), bootstrap_range(roc_auc_score, y, ours)],
            "rule": [float(roc_auc_score(y, rule)), bootstrap_range(roc_auc_score, y, rule)],
            "model_minus_rule": [float(roc_auc_score(y, ours) - roc_auc_score(y, rule)),
                                 bootstrap_range(lambda t, a, b: roc_auc_score(t, a) - roc_auc_score(t, b), y, ours, rule)]}


def rows() -> list:
    churn = churn_ranges()
    out = []

    def add(task, value, rng, n, kind="share"):
        fmt = (lambda v: f"{v:.3f}") if kind == "auc" else (lambda v: f"{v:.1%}")
        out.append({"task": task, "measured": fmt(value), "95% range": f"{fmt(rng[0])} to {fmt(rng[1])}", "test cases": n})

    add("churn: deployed model, ROC-AUC", *churn["model"], churn["customers"], "auc")
    add("churn: days since last order, ROC-AUC", *churn["rule"], churn["customers"], "auc")
    add("churn: model minus that rule (same customers)", *churn["model_minus_rule"], churn["customers"], "auc")

    baskets = load_json("storebrain", "basket")["recommender_hit_rate_at_10"]["item-item cosine"]
    add("recommendations: hidden item in top 10", baskets["hit_rate"],
        share_range(baskets["hit_rate"], baskets["baskets_tested"]), baskets["baskets_tested"])

    n_reviews = load_json("reviewlens", "rnn_models")["n"]["test"]
    acc = load_json("reviewlens", "transformer_sentiment")["accuracy"]
    add("reviews: DistilBERT accuracy", acc, share_range(acc, n_reviews), n_reviews)

    vision = load_json("reviewlens", "vision")
    best = max(r["test_accuracy"] for r in vision["results"])
    add("clothing photos: best accuracy", best, share_range(best, vision["n_test"]), vision["n_test"])

    search = load_json("shoppilot", "rag_eval")
    hit = search["results"]["vector (Chroma)"]["hit@1"]
    add("help-page search: right page first", hit, share_range(hit, search["questions"]), search["questions"])

    tools = load_json("shoppilot", "tool_eval")
    add("agent: right tool", tools["accuracy"], share_range(tools["accuracy"], tools["n"]), tools["n"])
    answers = load_json("shoppilot", "answer_eval")
    add("search-then-answer chain: answer holds the key fact", answers["key_fact_rate"], share_range(answers["key_fact_rate"], answers["n"]), answers["n"])

    unseen, chat = load_json("shoppilot", "unseen_eval"), load_json("shoppilot", "chat_eval")["with the rule"]
    for task, share, n in (("unseen questions: right page first", unseen["search"]["vector (Chroma)"]["hit@1"], unseen["answers"]["n"]),
                           ("unseen questions: right tool", unseen["tools"]["accuracy"], unseen["tools"]["n"]),
                           ("unseen questions: search-then-answer chain holds the key fact", unseen["answers"]["key_fact_rate"], unseen["answers"]["n"]),
                           ("unseen casual messages: agent answer holds the key fact", chat["key_fact_rate"], chat["n"])):
        add(task, share, share_range(share, n), n)

    spend = load_json("storebrain", "clv_probabilistic")["mae_difference"]["test"]["average minus rule"]
    out.append({"task": "spend: average error, ours minus 'same as last 90 days'",
                "measured": f"GBP {spend['mean_difference_gbp']:+.0f}",
                "95% range": f"GBP {spend['low']:+.0f} to {spend['high']:+.0f}", "test cases": churn["customers"]})
    return out


def main():
    result = rows()
    save_json("shipit", "uncertainty", {"rows": result})
    text = ["# How sure are the headline numbers?", "",
            "Generated by `src/shipit/uncertainty.py`. The range is what luck in the choice of test cases alone could give "
            "(95%); it says nothing about another shop or a later year.", "", table(result), "",
            "What to take from it:",
            "- The churn model is clearly better than the one-line rule: the whole range of the difference is above zero.",
            "- The spend model is **not** clearly better than the simple rule: its range includes zero.",
            "- The agent numbers rest on 32 to 50 questions, so they are only rough: a few points either way mean nothing.", ""]
    (REPORT_DIRS["shipit"] / "uncertainty.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
