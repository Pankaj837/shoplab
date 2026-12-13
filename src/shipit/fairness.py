"""Responsible-AI check: does the churn score work equally well for different groups of customers?

Groups: UK vs other countries, and smaller vs bigger past spenders. Measured on the test snapshot.
Run: setup/py.sh -m src.shipit.fairness
"""
import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

from src.common.markdown import table
from src.common.paths import MODELS, REPORT_DIRS
from src.common.report import save_json
from src.storebrain.data import FEATURES, build_split, load_tables

TOP_SHARE = 0.20


def group_report(y, score, groups) -> list:
    """For each group: how many are flagged (top 20% of everyone), and how right the flags are."""
    y, score = np.asarray(y), np.asarray(score)
    cut = np.quantile(score, 1 - TOP_SHARE)
    flagged = score > cut
    rows = []
    for name, mask in groups.items():
        mask = np.asarray(mask)
        actual, got = y[mask], flagged[mask]
        rows.append({"group": name, "customers": int(mask.sum()), "really_churned": round(float(actual.mean()), 3),
                     "roc_auc": round(float(roc_auc_score(actual, score[mask])), 3) if len(set(actual)) == 2 else None,
                     "share_flagged": round(float(got.mean()), 3),
                     "right_when_flagged": round(float(actual[got].mean()), 3) if got.any() else None,
                     "churners_found": round(float(got[actual == 1].mean()), 3) if actual.any() else None})
    return rows


def main():
    sales, returns, _ = load_tables()
    train, _, test = build_split(sales, returns)
    model = joblib.load(MODELS / "churned_lightgbm.joblib")["model"]
    score = model.predict_proba(test[FEATURES])[:, 1]
    median_spend = float(train["revenue_total"].median())
    groups = {"UK": test["is_uk"] == 1, "outside UK": test["is_uk"] == 0,
              "smaller spenders": test["revenue_total"] <= median_spend, "bigger spenders": test["revenue_total"] > median_spend}
    rows = group_report(test["churned"], score, groups)
    small, big = rows[2], rows[3]
    reading = (f"Smaller spenders are flagged {small['share_flagged']:.0%} of the time and bigger spenders {big['share_flagged']:.0%}. "
               f"They also really churn more ({small['really_churned']:.0%} against {big['really_churned']:.0%}), so part of that gap "
               "is true behaviour. The bigger problem: one shared list finds only "
               f"{big['churners_found']:.0%} of the bigger spenders who leave, so to keep valuable customers rank each group on its own. "
               "Use the score to offer something, never to withdraw something.")
    save_json("shipit", "fairness", {"rows": rows, "reading": reading, "median_spend_gbp": round(median_spend)})
    text = ["# Fairness check: churn score", "",
            f"Test snapshot. 'Flagged' = the {TOP_SHARE:.0%} with the highest score. Country is the only personal detail the data has.", "",
            table(rows), "", reading, ""]
    (REPORT_DIRS["shipit"] / "fairness.md").write_text("\n".join(text), encoding="utf-8")
    print(table(rows))
    print(reading)


if __name__ == "__main__":
    main()
