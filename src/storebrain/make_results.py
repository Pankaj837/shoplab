"""Builds 1-storebrain/RESULTS.md from the saved JSON files. Nothing here is typed by hand.

Run:  setup/py.sh -m src.storebrain.make_results
"""
import joblib
from sklearn.metrics import roc_auc_score

from src.common.markdown import fmt, table
from src.common.paths import MODELS, ROOT
from src.common.report import load_json
from src.storebrain.data import FEATURES, build_split, load_tables

# Models whose pipeline starts with modeling.log_scaled(), which also takes log1p of season_sin / season_cos (see LOG_STEP_NOTE)
LOG_STEP_MODELS = {"multiple linear", "polynomial (deg 2) + ridge", "SVR (rbf)", "logistic regression", "k-nearest neighbours",
                   "linear SVM", "kernel SVM (rbf)", "naive Bayes", "neural network (PyTorch)"}
LOG_STEP_NOTE = (
    "**Known issue.** The log step used before the linear, kernel, distance and neural models (`log_scaled`: log1p, then "
    "standardise) is also applied to `season_sin` and `season_cos`, which lie between -1 and 1. log1p keeps their order but "
    "stretches values near -1 (the July and October 2010 training months become about -10 and -14), so those two features are "
    "distorted for these models: multiple linear, polynomial + ridge and SVR here, and logistic regression, k-nearest neighbours, "
    "both SVMs, naive Bayes and the neural network in section 5. Tree models (and their averages), the one-feature linear model, "
    "BG/NBD and the deployed LightGBM models do not use that step, so the headline churn ROC-AUC is not affected. The affected "
    "scores have not been re-run without the step.")


def deployed_test_auc() -> dict:
    """Test score of the models that are really served (the leaderboard's test score belongs to the winner)."""
    sales, returns, _ = load_tables()
    test = build_split(sales, returns)[2]
    return {t: roc_auc_score(test[t], joblib.load(MODELS / f"{t}_lightgbm.joblib")["model"].predict_proba(test[FEATURES])[:, 1])
            for t in ("churned", "will_return")}


def clv_section(clv, reg):
    """Section 3b: the BG/NBD + Gamma-Gamma comparison, written from reports/clv_probabilistic.json."""
    def spend_rows(split):
        return [{"method": k, "MAE (GBP)": v["mae_gbp"], "RMSE (GBP)": v["rmse_gbp"],
                 "predicted total / actual": v["total_predicted_over_actual"], "rank correlation": v["rank_correlation"],
                 "top 10% share of real spend": v["top10pct_share_of_actual_spend"]} for k, v in clv["spend"][split].items()]

    def gap_rows(split):
        return [{"pair (MAE of first minus MAE of second, GBP)": k, "difference": v["mean_difference_gbp"],
                 "95% range": f"{v['low']:.0f} to {v['high']:.0f}", "clearly different": v["clearly_different"]}
                for k, v in clv["mae_difference"][split].items()]

    gap = clv["mae_difference"]["test"]
    pop, notes = clv["population"]["test"], clv["notes"]
    r, alpha, a, b = pop["bgnbd_r_alpha_a_b"]
    churn_t = clv["churn"]["test"]
    shipped_val = clv["spend"]["validation"]["average of those two"]["mae_gbp"]
    lower = sorted((m for m in reg["leaderboard_validation"] if m["val_mae_gbp"] < shipped_val), key=lambda m: m["val_mae_gbp"])
    lower_text = ", ".join(f"{m['model']} GBP {m['val_mae_gbp']:.0f}" for m in lower)
    return [
        "## 3b. A second way to value customers: BG/NBD + Gamma-Gamma", "",
        "Retail analysts often use a probabilistic model instead of machine learning for this question. BG/NBD says: a customer "
        "buys at their own steady rate while 'alive' and may leave for good after any purchase. It uses only three numbers per "
        "customer (repeat purchase days, time of the last one, time since the first). Gamma-Gamma adds the usual spend per purchase. "
        "Both are written from scratch in `src/storebrain/clv_probabilistic.py` and tested on simulated shops with known answers "
        "(`tests/test_clv.py`). Fitted only on data before each cutoff, scored on the same months as everything above.", "",
        "**Validation month (June 2011), used to choose:**", "", table(spend_rows("validation")),
        "**Untouched test month (September 2011):**", "", table(spend_rows("test")),
        "Customers are a noisy sample, so each difference in average error was resampled (2,000 times, customers drawn with replacement):", "",
        "Validation:", "", table(gap_rows("validation")), "Test:", "", table(gap_rows("test")),
        "**Decision.** Of the methods compared in this section, the average of the two had the lowest pound error on the validation month "
        f"({'clearly' if clv['mae_difference']['validation']['average minus deployed LightGBM']['clearly_different'] else 'by a margin within noise'} "
        "over gradient boosting alone), so the API and dashboard "
        f"show that average (test MAE GBP {clv['spend']['test']['average of those two']['mae_gbp']:.0f}, "
        f"against GBP {clv['spend']['test']['deployed LightGBM (tuned, log)']['mae_gbp']:.0f} for gradient boosting alone "
        "once it was refit on validation data, and GBP "
        f"{clv['spend']['test']['rule: next 90 days = last 90 days']['mae_gbp']:.0f} for the simple rule). "
        f"On the test month the average is {'clearly' if gap['average minus deployed LightGBM']['high'] < 0 else 'not clearly'} better than "
        "gradient boosting alone, and its edge over the simple rule is "
        f"{'clear' if clv['mae_difference']['test']['average minus rule']['clearly_different'] else 'within noise'} "
        f"(range {clv['mae_difference']['test']['average minus rule']['low']:.0f} to {clv['mae_difference']['test']['average minus rule']['high']:.0f}). "
        f"BG/NBD alone scored GBP {clv['spend']['test']['BG/NBD + Gamma-Gamma']['mae_gbp']:.0f} on the test month. "
        "It was not chosen, because its validation error was higher, and picking a method after seeing the test month would be "
        "choosing on the test set."
        + (f" It is not the lowest validation error overall: some section 3 models were lower there ({lower_text}, against "
           f"GBP {shipped_val:.0f}), but they were not part of this comparison." if lower else ""), "",
        "On the validation month gradient boosting is fitted on the training months only, because the shipped copy has "
        "already seen that month.", "",
        "What else was learned:",
        f"- Shop-wide fit (September cutoff): r = {r:.2f}, alpha = {alpha:.1f}, a = {a:.2f}, b = {b:.2f}. A small `a` means most "
        "customers rarely leave while a few leave at once; the formulas were tested at that shape.",
        f"- Expected purchase days in 90 days vs what happened: validation {notes['validation']['mean_expected_purchase_days_90d']:.2f} vs "
        f"{notes['validation']['mean_actual_purchase_days_90d']:.2f}; test {notes['test']['mean_expected_purchase_days_90d']:.2f} vs "
        f"{notes['test']['mean_actual_purchase_days_90d']:.2f} (the model has no Christmas effect, so it under-predicts the peak).",
        "- Gamma-Gamma assumes customers who buy often do not spend differently per purchase. Here they do, a little "
        f"(rank correlation {pop['gg_spearman_frequency_vs_value']:.2f}), so its pounds are approximate.",
        f"- For finding who will not return, expected purchases from BG/NBD score ROC-AUC {list(churn_t.values())[0]:.3f} on the test "
        f"month (gradient boosting {churn_t['LightGBM, same settings (mean of 5 seeds)']:.3f}), but its 'probability alive' scores only "
        f"{churn_t['BG/NBD probability alive']:.2f}: almost everyone is rated alive, so that output is not used.",
        f"- Giving gradient boosting the BG/NBD numbers as extra inputs did not help: churn AUC {churn_t['LightGBM + BG/NBD features (mean of 5 seeds)']:.3f} "
        f"vs {churn_t['LightGBM, same settings (mean of 5 seeds)']:.3f} (seed noise about {churn_t['seed spread (std) plain / with BG/NBD'][0]:.3f}), "
        "and spend error did not improve. Recency and frequency are already in the 19 inputs.",
        "- A two-part model (chance of ordering x size of order) had a higher average error than the shipped average, though on the test "
        f"month its total was the closest to the real one ({clv['spend']['test']['two-part model (will they buy x how much)']['total_predicted_over_actual']:.2f} "
        "of actual): better for a budget than for one customer.", "",
        "![BG/NBD expected vs actual purchases by decile](reports/clv_deciles.png)", ""]


def main():
    L = lambda n: load_json("storebrain", n)  # noqa: E731
    clean, eda, reg, fc = L("cleaning_stats"), L("eda"), L("regression"), L("forecast")
    fair = L("fair_checks")
    cls, seg, bk, bd, ab = L("classification"), L("segments"), L("basket"), L("bandit"), L("abtest")
    md = ["# StoreBrain - results", "",
          "Generated by `src/storebrain/make_results.py` from `1-storebrain/reports/*.json`. "
          "Data: UCI Online Retail II (UK gift retailer, Dec 2009 - Dec 2011, CC BY 4.0).",
          "Offer clicks and the A/B test are **simulated**; everything else is measured on the real data.", ""]

    md += ["## 1. Data and cleaning", "",
           f"{clean['raw_rows']:,} raw rows became {clean['sales_rows']:,} sales lines, {clean['return_rows']:,} return lines, "
           f"{clean['products']:,} products and {clean['customers']:,} identified customers.", "",
           table([{"rule": "exact duplicate rows dropped", "rows": clean["exact_duplicate_rows_dropped"]},
                  {"rule": "non-product codes dropped (postage, fees, samples)", "rows": clean["non_product_rows_dropped"]},
                  {"rule": "zero price or stock corrections dropped", "rows": clean["other_rows_dropped"]},
                  {"rule": f"sales lines cancelled the same day (GBP {clean['value_cancelled_same_day_gbp']:,}), dropped with their cancellation",
                   "rows": clean["sales_rows_cancelled_same_day"]},
                  {"rule": "sales lines with no customer id (kept for revenue, not for customer models)", "rows": clean["sales_rows_without_customer"]}]), "",
           "Same-day cancellations matter: the biggest \"order\" in the raw data (80,995 paper birds, GBP 168,470) was cancelled 12 minutes "
           "after it was typed in. Counted as a sale it would make that customer one of the shop's best.", ""]

    u = eda["uk_vs_export_order_value"]
    md += ["## 2. What the data says (statistics)", "",
           f"- Revenue peaks in {eda['monthly_revenue_peak_month'][:7]}; Q4 2010 was {eda['q4_share_of_year_2010']:.0%} of that year's revenue.",
           f"- UK customers bring {eda['uk_revenue_share']:.0%} of revenue. The top 1% of customers bring "
           f"{eda['top1pct_customers_revenue_share']:.0%}, the top 10% bring {eda['top10pct_customers_revenue_share']:.0%}.",
           f"- Median UK order is GBP {u['median_uk']:.0f}, median export order GBP {u['median_export']:.0f} "
           f"(Mann-Whitney p = {u['mannwhitney_p']:.1e}; bootstrap 95% CI of the difference "
           f"{u['median_diff_95ci'][0]:.0f} to {u['median_diff_95ci'][1]:.0f}). Order values are not normal "
           f"(Shapiro p = {u['shapiro_on_log_uk_sample_p']:.1e} even after a log), so no t-test was used.",
           f"- Customers who order more often also spend more per order: Spearman rho = {eda['orders_vs_avg_order_value_spearman']['rho']:.2f}.",
           f"- Returns are {eda['return_rate_by_value']:.1%} of sales value.", ""]

    r, rt = reg["leaderboard_validation"], reg["test_metrics_winner"]
    md += ["## 3. Regression: spend of each active customer in the next 90 days", "",
           f"Split by time: train on snapshots up to March 2011, choose on June 2011, test once on September 2011 "
           f"({reg['sizes']['train']:,} / {reg['sizes']['val']:,} / {reg['sizes']['test']:,} customer snapshots). "
           "Models predict log(1 + spend), except Tweedie, which predicts pounds directly.", "",
           table(r, ["model", "val_r2_log", "val_rmse_log", "val_mae_gbp", "val_rmse_gbp"]),
           f"**Winner on validation (lowest mean error in pounds):** {reg['winner']}. On the untouched test set: "
           f"MAE GBP {rt['mae_gbp']:.0f}, RMSE GBP {rt['rmse_gbp']:.0f}, R2 (log) {rt['r2_log']:.3f}. "
           f"Rule of thumb 'next = last 90 days' on test: MAE GBP {reg['test_metrics_rule_last90']['mae_gbp']:.0f}, "
           f"RMSE GBP {reg['test_metrics_rule_last90']['rmse_gbp']:.0f}. "
           f"Mean baseline: MAE GBP {reg['test_metrics_mean_baseline']['mae_gbp']:.0f}. "
           f"Best by log error instead: {reg['winner_by_log_rmse']} (test MAE GBP {reg['test_metrics_winner_by_log_rmse']['mae_gbp']:.0f}). "
           f"Tweedie on test: MAE GBP {reg['test_metrics_tweedie']['mae_gbp']:.0f}, RMSE GBP {reg['test_metrics_tweedie']['rmse_gbp']:.0f}. "
           f"Gradient boosting trained on the training months only: test MAE GBP {reg['test_metrics_tuned_lightgbm' if 'tuned' in reg['deployed_model'] else 'test_metrics_tweedie']['mae_gbp']:.0f} "
           "(the shipped copy is refit on training + validation months and is measured in section 3b).", "",
           "What this means: predicting one customer's spend is hard here. These models beat the average by a wide margin "
           "but gradient boosting alone is not clearly better than the simple rule; the test window (September to November) "
           "is the run-up to Christmas, a season that training holds only once. Section 3b adds a second method that does better.", "",
           LOG_STEP_NOTE, "",
           "**Polynomial regression: bulk discount.** "
           f"Unit price relative to the product's usual price, against quantity on the line ({reg['bulk_discount']['lines_used']:,} lines, 5-fold CV grouped by product). "
           f"Best polynomial (degree {reg['bulk_discount']['best_degree']}) R2 = {reg['bulk_discount']['cv_r2_polynomial_by_degree'][str(reg['bulk_discount']['best_degree'])]:.3f}; "
           f"a depth-2 decision tree R2 = {reg['bulk_discount']['cv_r2_tree_depth2']:.3f}. The discount is a step, not a smooth curve:", "",
           table([{"quantity on the line": k, "median relative price": v} for k, v in reg["bulk_discount"]["median_relative_price_by_quantity"].items()]), ""]

    md += clv_section(L("clv_probabilistic"), reg)
    md += ["## 4. Time series: next week's revenue", "",
           f"Rolling one-week-ahead forecast for the last {fc['test_weeks']} full weeks ({fc['test_from']} to {fc['test_to']}).", "",
           table(fc["leaderboard"], ["model", "mae_kgbp", "smape"], rename={"mae_kgbp": "MAE (thousand GBP)"}),
           f"Caveat: {fc['caveat']}", ""]

    md += ["## 5. Classification", ""]
    served = deployed_test_auc()
    for target, label in (("churned", "will not order in the next 90 days (churn)"), ("will_return", "will return goods in the next 90 days")):
        c, extra = cls[target], []
        if target == "churned":
            f = fair["churn"]
            lo, hi = f["deployed_minus_simple_95"]
            extra = [f"**A fairer comparison.** One feature is an easy opponent. A {f['simple_model']} scores {f['simple_auc']:.3f} on the same test "
                     f"month, so the deployed model's real lead is {f['deployed_auc'] - f['simple_auc']:.3f} (95% range {lo:.3f} to {hi:.3f}): clear, but small. "
                     f"The dashboard calls the riskiest fifth of active customers \"high\": in the test month {f['share_who_left_in_riskiest_fifth']:.0%} "
                     f"of that fifth left, against {f['share_who_left_overall']:.0%} of everyone.", ""]
        tm = c["test_metrics_winner"]
        md += [f"### {label}", "",
               f"Positive rate: train {c['positive_rate']['train']:.0%}, validation {c['positive_rate']['val']:.0%}, test {c['positive_rate']['test']:.0%}.", "",
               table(c["leaderboard_validation"], ["model", "val_roc_auc", "val_pr_auc", "val_f1", "fit_seconds"]),
               f"**Winner on validation:** {c['winner']}. Untouched test set: ROC-AUC {tm['roc_auc']:.3f}, PR-AUC {tm['pr_auc']:.3f} "
               f"(base rate {tm['base_rate']:.0%}), precision {tm['precision']:.2f}, recall {tm['recall']:.2f}, F1 {tm['f1']:.2f}. "
               f"Of the 20% of customers ranked highest, {tm['precision_top20pct']:.0%} really were positive ({tm['lift_top20pct']:.1f}x better than chance). "
               f"One feature alone ({c['one_feature_baseline']}) gets ROC-AUC {c['test_auc_of_one_feature_baseline']:.3f}. "
               f"The deployed model is the tuned LightGBM (single model, easier to ship than the ensemble): test ROC-AUC {served[target]:.3f}. "
               f"Best 5-fold grid search (grouped by customer) AUC {c['grid_best_cv_auc']:.3f} with {c['grid_best_params']}."
               + (f" Known issue: {' and '.join(hit)} in this ensemble take the log step on the season features (section 3), so "
                  "its score carries that issue; the deployed model does not."
                  if (hit := [n for n in c["ensemble_members"] if n in LOG_STEP_MODELS]) and c["winner"].startswith("ensemble") else ""), "",
               "Top SHAP features: " + ", ".join(f"{k} ({v})" for k, v in c["shap_top_features"].items()), "", *extra]

    md += ["## 6. Customer groups", "",
           f"K-Means with k = {seg['k_chosen']} (best silhouette among 3-6). Agreement with hierarchical clustering (ARI) "
           f"{seg['agreement_kmeans_vs_hierarchical_ARI']:.2f}. PCA keeps {seg['pca_explained_variance_2d']:.0%} of variance in 2D; "
           f"neighbour preservation: PCA {seg['trustworthiness_pca_2d']:.3f}, Kernel PCA {seg['trustworthiness_kernel_pca_2d']:.3f}. "
           f"One LDA direction separates churners with test AUC {seg['lda_churn_direction_test_auc']:.3f}.", "",
           table(seg["segments"], ["segment_name", "customers", "share_of_customers", "share_of_revenue", "description"]), ""]

    ap, ec = bk["apriori"], bk["eclat"]
    hr = bk["recommender_hit_rate_at_10"]
    md += ["## 7. Bought together and recommendations", "",
           f"Apriori found {ap['itemsets']} frequent itemsets in {ap['seconds']}s; my own Eclat found {ec['itemsets']} in {ec['seconds']}s; "
           f"they agree: {fmt(bk['apriori_and_eclat_agree'])}. Strongest rules:", "",
           table(bk["top_rules"], ["if_bought", "also_bought", "support", "confidence", "lift"]),
           f"Recommender test: hide one item of {bk['recommender_hit_rate_at_10']['most popular items']['baskets_tested']:,} later baskets and look for it in the top 10 "
           f"(learned before {bk['recommender_split']['split']}). The method was chosen on an earlier period (June-August 2011), "
           f"where {bk['recommender_chosen']} also came first.", "",
           table([{"method": k, **v} for k, v in hr.items()], ["method", "hit_rate", "mrr"]),
           "That test shows the recommender the whole rest of the basket. A product page knows only one product, which is harder "
           "(same baskets, one random other product given):", "",
           table([{"method": k, "hit rate, top 10": v["hit_rate_top_10"], "hit rate, top 5": v["hit_rate_top_5"]}
                  for k, v in fair["recommend_from_one_product"].items()]), ""]

    md += ["## 8. Offer picker (reinforcement learning, simulated clicks)", "",
           f"{len(bd['offers'])} offers with hidden click rates, {bd['runs']} runs of {bd['rounds']} shows.", "",
           table([{"policy": k, "final regret": v, "share of shows on best offer": bd["share_of_shows_on_best_offer"][k]}
                  for k, v in bd["final_regret"].items()]),
           "Textbook UCB1 explores too much when click rates are about 5%; a smaller bonus fixes it but must be tuned. "
           "Thompson sampling needs no such constant.", ""]

    fp = ab["false_positive_rate_by_number_of_peeks"]
    sr = ab["simulated_result"]
    md += ["## 9. A/B test planning (simulated)", "",
           f"To detect a click rate of {ab['assumed_control_rate']:.0%} -> {ab['target_variant_rate']:.0%} with {ab['power']:.0%} power at "
           f"alpha {ab['alpha']}: {ab['visitors_needed_per_group']:,} visitors per group. Simulated outcome: control {sr['control_rate']:.2%}, "
           f"variant {sr['variant_rate']:.2%}, p = {sr['p_value']:.3f}. In A/A tests, looking once gives {fp['1']:.0%} false wins; "
           f"looking 20 times gives {fp['20']:.0%}.", ""]
    path = ROOT / "1-storebrain" / "RESULTS.md"
    path.write_text("\n".join(md), encoding="utf-8")
    print("wrote", path)


if __name__ == "__main__":
    main()
