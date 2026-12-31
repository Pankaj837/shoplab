"""P4 - has the data moved since the models were trained?

PSI (population stability index): < 0.1 stable, 0.1 - 0.25 some change, > 0.25 big change.
KS statistic: the largest gap between the two cumulative distributions (0 = same, 1 = no overlap).
Reference = the training snapshots; current = customers active at the end of the data.

Run:  setup/py.sh -m src.shipit.drift          (writes 4-shipit/reports/drift.json and drift.md)
"""
import joblib
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from src.common.markdown import table
from src.common.paths import MODELS, REPORT_DIRS
from src.common.report import save_json


def psi(reference, current, bins: int = 10) -> float:
    reference, current = np.asarray(reference, float), np.asarray(current, float)
    values, counts = np.unique(reference, return_counts=True)
    inner = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))[1:-1]
    if len(values) <= bins or not len(inner):
        # Few values (yes/no, constant), or one value that fills almost every quantile: quantile bins would all merge into
        # one and hide any change. One bin per value instead (or for the commonest value), plus one for everything else.
        keep = values if len(values) <= bins else values[[counts.argmax()]]
        p, q = (np.array([*(np.mean(x == v) for v in keep), np.mean(~np.isin(x, keep))]) for x in (reference, current))
    else:
        p, q = (np.bincount(np.searchsorted(inner, x, side="right"), minlength=len(inner) + 1) / len(x) for x in (reference, current))
    p, q = np.clip(p, 1e-4, None), np.clip(q, 1e-4, None)
    return float(np.sum((q - p) * np.log(q / p)))


# Lifetime totals can only grow as the shop's history gets longer, so a shift in them is expected.
GROWS_WITH_HISTORY = {"tenure_days", "orders_total", "revenue_total", "units_total", "distinct_products", "return_lines"}


def status(value: float) -> str:
    return "stable" if value < 0.1 else "some change" if value < 0.25 else "BIG CHANGE"


def compare(reference: pd.DataFrame, current: pd.DataFrame, columns) -> list:
    rows = []
    for col in columns:
        v = psi(reference[col], current[col])
        rows.append({"column": col, "psi": round(v, 3), "ks": round(float(ks_2samp(reference[col], current[col]).statistic), 3),
                     "reference_mean": round(float(reference[col].mean()), 2), "current_mean": round(float(current[col].mean()), 2),
                     "status": status(v)})
    return sorted(rows, key=lambda r: -r["psi"])


def main():
    from src.storebrain.data import FEATURES, build_split, latest_features, load_tables
    sales, returns, _ = load_tables()
    train, _, _ = build_split(sales, returns)
    now = latest_features(sales, returns)
    columns = [c for c in FEATURES if not c.startswith("season_")]      # season is the calendar, it changes by design
    rows = compare(train, now, columns)
    model = joblib.load(MODELS / "churned_lightgbm.joblib")["model"]
    ref_score = model.predict_proba(train[FEATURES])[:, 1]
    cur_score = model.predict_proba(now[FEATURES])[:, 1]
    score = {"psi": round(psi(ref_score, cur_score), 3), "reference_mean": round(float(ref_score.mean()), 3),
             "current_mean": round(float(cur_score.mean()), 3)}
    score["status"] = status(score["psi"])
    for r in rows:
        r["expected"] = "yes (lifetime total)" if r["column"] in GROWS_WITH_HISTORY else ""
    big = [r["column"] for r in rows if r["status"] == "BIG CHANGE" and r["column"] not in GROWS_WITH_HISTORY]
    if score["status"] == "BIG CHANGE":
        action = "Retrain now: the model's scores have moved a lot."
    elif big:
        action = (f"Plan a retrain: {', '.join(big)} moved a lot (the churn scores themselves are {score['status']}). "
                  "At that retrain, test replacing lifetime totals with per-month rates, which would not drift with age.")
    else:
        action = "No action needed; check again next month."
    save_json("shipit", "drift", {"features": rows, "churn_score": score, "action": action,
                                  "reference_rows": len(train), "current_rows": len(now)})
    text = ["# Drift report", "", f"Reference: {len(train):,} training snapshots. Current: {len(now):,} active customers.", "",
            f"Churn score: PSI {score['psi']} ({score['status']}), mean {score['reference_mean']} -> {score['current_mean']}.", "",
            table(rows), "", f"**Action:** {action}", ""]
    (REPORT_DIRS["shipit"] / "drift.md").write_text("\n".join(text), encoding="utf-8")
    print(table(rows[:6]))
    print(score, action)


if __name__ == "__main__":
    main()
