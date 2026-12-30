"""Writes 4-shipit/MODEL_CARDS.md: what each served model is for, how good it is, and when not to trust it.
Numbers come from the JSON reports.  Run: setup/py.sh -m src.shipit.model_cards
"""
import joblib
from sklearn.metrics import roc_auc_score

from src.common.paths import MODELS, ROOT
from src.common.report import load_json
from src.storebrain.data import FEATURES, build_split, load_tables


def card(name, use, data, score, limits, not_for):
    return [f"## {name}", "", f"- **Use:** {use}", f"- **Trained on:** {data}", f"- **Measured:** {score}",
            f"- **Limits:** {limits}", f"- **Do not use for:** {not_for}", ""]


def main():
    cls = load_json("storebrain", "classification")
    fair = load_json("storebrain", "fair_checks")
    one = fair["recommend_from_one_product"]
    basket, bert = load_json("storebrain", "basket"), load_json("reviewlens", "transformer_sentiment")
    auto = load_json("reviewlens", "autocomplete")

    # Measure the models that are really served (the leaderboard's test score belongs to the ensemble winner).
    sales, returns, _ = load_tables()
    _, _, test = build_split(sales, returns)

    def deployed_auc(target):
        model = joblib.load(MODELS / f"{target}_lightgbm.joblib")["model"]
        return roc_auc_score(test[target], model.predict_proba(test[FEATURES])[:, 1])

    clv = load_json("storebrain", "clv_probabilistic")
    spend_test, gap = clv["spend"]["test"], clv["mae_difference"]["test"]["average minus rule"]
    store = "UCI Online Retail II, one UK gift retailer, 2009-2011 (monthly customer snapshots, split by time)"
    best_auto = next(r for r in auto["results"] if r["model"].lower().startswith(auto["best"]))
    text = ["# Model cards", "", "Historical demo data: none of these models should drive real decisions.", ""]
    text += card("Churn score", "rank customers who may not order in the next 90 days", store,
                 f"test ROC-AUC {deployed_auc('churned'):.3f} for the deployed model, which is refit on train + validation; the train-only "
                 f"ensemble chosen on validation scores {cls['churned']['test_metrics_winner']['roc_auc']:.3f} on the same test month "
                 f"(recency alone: {cls['churned']['test_auc_of_one_feature_baseline']:.3f}; simple three-number model: {fair['churn']['simple_auc']:.3f})",
                 "the base rate changes with the season, so use the ranking, not a fixed cut-off (\"high\" in the dashboard means the riskiest fifth); weaker for small spenders, and one "
                 "shared list misses most big spenders who leave (see reports/fairness.md)", "refusing service or pricing")
    text += card("Return score", "rank customers likely to send goods back", store,
                 f"test ROC-AUC {deployed_auc('will_return'):.3f} (past return lines alone: {cls['will_return']['test_auc_of_one_feature_baseline']:.3f})",
                 "mostly driven by past returns", "blocking or penalising a customer")
    text += card("Spend in the next 90 days", "rough value of a customer", store,
                 f"test mean absolute error GBP {spend_test['average of those two']['mae_gbp']:.0f} "
                 f"(simple 'same as last 90 days' rule: GBP {spend_test['rule: next 90 days = last 90 days']['mae_gbp']:.0f}; "
                 f"difference GBP {gap['mean_difference_gbp']:.0f}, 95% range {gap['low']:.0f} to {gap['high']:.0f}). "
                 "It is the average of a gradient-boosting model and a BG/NBD + Gamma-Gamma model",
                 "very large buyers are badly estimated; the test month is the Christmas peak and the total is under-predicted",
                 "budgets or credit limits")
    text += card("Bought-together recommender", "suggest products on a product page",
                 "all of the shop's invoices; the scores below come from a copy trained only on invoices before September 2011",
                 f"hit-rate@10 {basket['recommender_hit_rate_at_10']['item-item cosine']['hit_rate']:.3f} against "
                 f"{basket['recommender_hit_rate_at_10']['most popular items']['hit_rate']:.3f} for most popular when the rest of the basket is known; from a single product, "
                 f"as on a product page, {one['item-item cosine']['hit_rate_top_10']:.3f} against {one['most popular items']['hit_rate_top_10']:.3f}",
                 "new products have no history, so no suggestions", "anything beyond suggestions")
    text += card("Review sentiment (DistilBERT)", "positive or negative", f"{bert['train_reviews']:,} Amazon product reviews (English)",
                 f"accuracy {bert['accuracy']:.1%} on 6,000 held-out reviews", "no neutral class; sarcasm and other languages are weak",
                 "judging a person; moderation without a human")
    text += card("Search autocomplete", "next word in the search box", "the shop's own product names",
                 f"the real next word is in the top 3 suggestions {best_auto['top3']:.1%} of the time", "only knows words from past product names", "free text writing")
    (ROOT / "4-shipit" / "MODEL_CARDS.md").write_text("\n".join(text), encoding="utf-8")
    print("wrote 4-shipit/MODEL_CARDS.md")


if __name__ == "__main__":
    main()
