"""Step 1.3 - classification: which active customers will stop buying (churn) or return goods?

Every method from the course, same time-based split, then boosting, ensembling, grid search with
k-fold validation, and SHAP to explain the winner.
Run:  setup/py.sh -m src.storebrain.classification
"""
import time

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import xgboost as xgb
from catboost import CatBoostClassifier
from scipy.stats import rankdata
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

from src.common.paths import MODELS
from src.common.report import save_fig, save_json
from src.storebrain.ann import TorchMLP
from src.storebrain.data import FEATURES, build_split, load_tables
from src.storebrain.modeling import log_scaled, subsample, xy

SEED = 42
TARGETS = ["churned", "will_return"]


def score_of(model, X):
    """Higher = more likely positive, for models with or without probabilities."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return model.decision_function(X)


def best_f1_threshold(y, s):
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p[:-1] * r[:-1] / np.clip(p[:-1] + r[:-1], 1e-9, None)
    return float(t[int(np.nanargmax(f))])


def zoo(pos_weight):
    return {
        "logistic regression": (make_pipeline(log_scaled(), LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)), None),
        "k-nearest neighbours": (make_pipeline(log_scaled(), KNeighborsClassifier(n_neighbors=35)), 8000),
        "linear SVM": (make_pipeline(log_scaled(), LinearSVC(C=0.1, class_weight="balanced", max_iter=5000)), None),
        "kernel SVM (rbf)": (make_pipeline(log_scaled(), SVC(C=1.0, kernel="rbf", class_weight="balanced")), 5000),
        "naive Bayes": (make_pipeline(log_scaled(), GaussianNB()), None),
        "decision tree": (DecisionTreeClassifier(max_depth=5, min_samples_leaf=40, class_weight="balanced", random_state=SEED), None),
        "random forest": (RandomForestClassifier(400, min_samples_leaf=15, class_weight="balanced_subsample", n_jobs=-1, random_state=SEED), None),
        "XGBoost": (xgb.XGBClassifier(n_estimators=400, learning_rate=0.04, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                                       scale_pos_weight=pos_weight, random_state=SEED, n_jobs=-1, eval_metric="logloss"), None),
        "LightGBM": (lgb.LGBMClassifier(n_estimators=400, learning_rate=0.04, num_leaves=15, subsample=0.8, subsample_freq=1,
                                         colsample_bytree=0.8, class_weight="balanced", random_state=SEED, n_jobs=-1, verbose=-1), None),
        "CatBoost": (CatBoostClassifier(iterations=500, learning_rate=0.05, depth=5, auto_class_weights="Balanced",
                                         random_seed=SEED, verbose=0, thread_count=-1), None),
        "neural network (PyTorch)": (make_pipeline(log_scaled(), TorchMLP(seed=SEED)), None),
    }


def top_share_precision(y, s, share=0.2):
    """Of the 20% of customers the model ranks highest, how many are really positive? And how much better than chance?"""
    k = max(1, int(len(y) * share))
    top = np.argsort(-s)[:k]
    p = float(np.mean(np.asarray(y)[top]))
    return p, p / max(1e-9, float(np.mean(y)))


def metrics_at(y, s, thr):
    pred = (s >= thr).astype(int)
    p20, lift20 = top_share_precision(y, s)
    return {"precision_top20pct": p20, "lift_top20pct": lift20, "roc_auc": float(roc_auc_score(y, s)), "pr_auc": float(average_precision_score(y, s)),
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred)), "f1": float(f1_score(y, pred)),
            "base_rate": float(np.mean(y))}


def run_target(target, train, val, test, products_unused=None):
    Xtr, ytr = xy(train, target)
    Xva, yva = xy(val, target)
    Xte, yte = xy(test, target)
    groups = train["customer_id"].values
    pos_weight = float((ytr == 0).sum() / max(1, (ytr == 1).sum()))
    print(f"\n=== {target}: train positives {ytr.mean():.1%}, val {yva.mean():.1%}, test {yte.mean():.1%}")

    fitted, rows = {}, []
    for name, (model, cap) in zoo(pos_weight).items():
        Xa, ya = subsample(Xtr, ytr, cap) if cap else (Xtr, ytr)
        t0 = time.time()
        model.fit(Xa, ya)
        secs = time.time() - t0
        s = score_of(model, Xva)
        thr = best_f1_threshold(yva, s)
        fitted[name] = (model, thr)
        rows.append({"model": name, "fit_seconds": round(secs, 1), "val_threshold": thr,
                     **{f"val_{k}": v for k, v in metrics_at(yva, s, thr).items()}})

    # grid search with 5-fold (grouped by customer) cross validation on LightGBM
    grid = GridSearchCV(
        lgb.LGBMClassifier(subsample=0.8, subsample_freq=1, colsample_bytree=0.8, class_weight="balanced",
                           random_state=SEED, n_jobs=-1, verbose=-1),
        {"n_estimators": [200, 400], "learning_rate": [0.03, 0.06], "num_leaves": [7, 15, 31], "min_child_samples": [20, 60]},
        cv=GroupKFold(5), scoring="roc_auc", n_jobs=1)
    grid.fit(Xtr, ytr, groups=groups)
    tuned = grid.best_estimator_
    s = score_of(tuned, Xva)
    thr = best_f1_threshold(yva, s)
    fitted["LightGBM tuned (5-fold grid search)"] = (tuned, thr)
    rows.append({"model": "LightGBM tuned (5-fold grid search)", "fit_seconds": 0, "val_threshold": thr,
                 **{f"val_{k}": v for k, v in metrics_at(yva, s, thr).items()}})

    # ensemble: average of the ranks of the 3 best single models (validation AUC)
    top3 = sorted([r for r in rows], key=lambda r: -r["val_roc_auc"])[:3]
    names3 = [r["model"] for r in top3]

    def ens_score(X):
        return np.mean([rankdata(score_of(fitted[n][0], X)) / len(X) for n in names3], axis=0)
    s = ens_score(Xva)
    thr = best_f1_threshold(yva, s)
    ens_name = "ensemble (rank average of top 3)"
    rows.append({"model": ens_name, "fit_seconds": 0, "val_threshold": thr,
                 **{f"val_{k}": v for k, v in metrics_at(yva, s, thr).items()}})

    board = pd.DataFrame(rows).sort_values("val_roc_auc", ascending=False).reset_index(drop=True)
    print(board[["model", "val_roc_auc", "val_pr_auc", "val_f1", "fit_seconds"]].to_string())
    winner = board.loc[0, "model"]

    # --- the test set is used once, for the winner and two simple baselines
    if winner == ens_name:
        s_val, s_test = ens_score(Xva), ens_score(Xte)
    else:
        m = fitted[winner][0]
        s_val, s_test = score_of(m, Xva), score_of(m, Xte)
    thr = best_f1_threshold(yva, s_val)
    # note: the ensemble uses rank scores inside each set, so its threshold is a rank cut-off
    test_metrics = metrics_at(yte, s_test, thr)
    cm = confusion_matrix(yte, (s_test >= thr).astype(int)).tolist()
    one_feature = {"churned": "recency_days", "will_return": "return_lines"}[target]
    simple = {"recency_rule": float(roc_auc_score(yte, Xte[one_feature].values.astype(float)))}
    out = {"target": target, "leaderboard_validation": board, "winner": winner,
           "test_metrics_winner": test_metrics, "test_confusion_matrix": cm,
           "one_feature_baseline": one_feature, "test_auc_of_one_feature_baseline": simple["recency_rule"],
           "grid_best_params": grid.best_params_, "grid_best_cv_auc": float(grid.best_score_),
           "ensemble_members": names3,
           "sizes": {"train": len(Xtr), "val": len(Xva), "test": len(Xte)},
           "positive_rate": {"train": float(ytr.mean()), "val": float(yva.mean()), "test": float(yte.mean())}}

    # --- charts: leaderboard, calibration of the tuned model, SHAP of the tuned model
    fig, ax = plt.subplots(figsize=(8, 4.2))
    show = board.sort_values("val_roc_auc")
    ax.barh(show["model"], show["val_roc_auc"])
    ax.set_xlim(max(0.5, show["val_roc_auc"].min() - 0.05), 1)
    ax.set_xlabel("validation ROC-AUC")
    ax.set_title(f"Classification leaderboard: {target}")
    save_fig("storebrain", f"cls_leaderboard_{target}", fig)

    frac, mean_pred = calibration_curve(yte, tuned.predict_proba(Xte)[:, 1], n_bins=8, strategy="quantile")
    fig, ax = plt.subplots(figsize=(4.4, 4.2))
    ax.plot([0, 1], [0, 1], "--", c="grey")
    ax.plot(mean_pred, frac, marker="o")
    ax.set_xlabel("predicted score (class-weighted, so it runs high)")
    ax.set_ylabel("share that really happened")
    ax.set_title(f"Reliability on test: {target}")
    save_fig("storebrain", f"cls_reliability_{target}", fig)

    explainer = shap.TreeExplainer(tuned)
    sample = Xte.sample(min(1500, len(Xte)), random_state=0)
    sv = explainer.shap_values(sample)
    sv = sv[1] if isinstance(sv, list) else sv
    plt.figure(figsize=(7, 4.6))
    shap.summary_plot(sv, sample, show=False, plot_size=None)
    save_fig("storebrain", f"cls_shap_{target}", plt.gcf())
    importance = pd.Series(np.abs(sv).mean(axis=0), index=FEATURES).sort_values(ascending=False)
    out["shap_top_features"] = importance.head(8).round(4).to_dict()

    deploy = clone(tuned).fit(pd.concat([Xtr, Xva]), np.concatenate([ytr, yva]))
    joblib.dump({"model": deploy, "features": FEATURES, "threshold": float(fitted["LightGBM tuned (5-fold grid search)"][1])},
                MODELS / f"{target}_lightgbm.joblib")
    return out


def main():
    sales, returns, _ = load_tables()
    train, val, test = build_split(sales, returns)
    results = {t: run_target(t, train, val, test) for t in TARGETS}
    save_json("storebrain", "classification", results)
    for t, r in results.items():
        print(t, "winner:", r["winner"], r["test_metrics_winner"])


if __name__ == "__main__":
    main()
