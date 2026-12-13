"""Step 1.2 - regression: how much will each active customer spend in the next 90 days?

Every method from the course is compared on the same time-based split.
Run:  setup/py.sh -m src.storebrain.regression
"""
import time

import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from src.common.paths import MODELS
from src.common.report import save_fig, save_json
from src.storebrain.data import FEATURES, build_split, load_tables
from src.storebrain.modeling import log_scaled, subsample, xy

SEED = 42


def metrics(y_log_true, y_log_pred):
    """Errors on the log scale (what the models learn) and in pounds (what the shop cares about)."""
    true_gbp, pred_gbp = np.expm1(y_log_true), np.expm1(np.clip(y_log_pred, 0, None))
    return {
        "r2_log": float(r2_score(y_log_true, y_log_pred)),
        "rmse_log": float(np.sqrt(mean_squared_error(y_log_true, y_log_pred))),
        "mae_gbp": float(mean_absolute_error(true_gbp, pred_gbp)),
        "rmse_gbp": float(np.sqrt(mean_squared_error(true_gbp, pred_gbp))),
    }


def model_zoo():
    """name -> (model, max training rows or None). Distance/kernel models are slow, so they get a subset."""
    one_feature = ["revenue_90"]
    zoo = {
        "mean baseline": (DummyRegressor(strategy="mean"), None),
        "simple linear (revenue_90 only)": (make_pipeline(log_scaled(), LinearRegression()), None),
        "multiple linear": (make_pipeline(log_scaled(), LinearRegression()), None),
        "polynomial (deg 2) + ridge": (make_pipeline(log_scaled(), PolynomialFeatures(2), Ridge(alpha=10)), None),
        "SVR (rbf)": (make_pipeline(log_scaled(), SVR(C=3.0, epsilon=0.2)), 4000),
        "decision tree": (DecisionTreeRegressor(max_depth=6, min_samples_leaf=30, random_state=SEED), None),
        "random forest": (RandomForestRegressor(300, min_samples_leaf=10, n_jobs=-1, random_state=SEED), None),
        "XGBoost": (xgb.XGBRegressor(n_estimators=400, learning_rate=0.04, max_depth=4, subsample=0.8,
                                      colsample_bytree=0.8, random_state=SEED, n_jobs=-1), None),
        "LightGBM": (lgb.LGBMRegressor(n_estimators=400, learning_rate=0.04, num_leaves=15, subsample=0.8,
                                        subsample_freq=1, colsample_bytree=0.8, random_state=SEED,
                                        n_jobs=-1, verbose=-1), None),
        "CatBoost": (CatBoostRegressor(iterations=500, learning_rate=0.05, depth=5, random_seed=SEED,
                                       verbose=0, thread_count=-1), None),
    }
    return zoo, one_feature


def run_bulk_discount(sales):
    """Polynomial regression vs a tiny tree: how does the unit price fall as the quantity per line grows?
    y = log10(price / the product's usual price). Scored with 5-fold CV grouped by product."""
    from sklearn.model_selection import cross_val_score
    med = sales.groupby("stock_code")["price"].transform("median")
    d = sales.assign(rel=(sales["price"] / med).clip(0.2, 3.0))
    d = d[d["quantity"] <= 2000]
    d = d.sample(min(250_000, len(d)), random_state=0)
    x = np.log10(d["quantity"].values).reshape(-1, 1)
    y = np.log10(d["rel"].values)
    groups = d["stock_code"].values
    cv = GroupKFold(5)
    poly = {deg: float(cross_val_score(make_pipeline(PolynomialFeatures(deg), Ridge(alpha=1e-6)), x, y, cv=cv,
                                       groups=groups, scoring="r2").mean()) for deg in range(1, 7)}
    tree = float(cross_val_score(DecisionTreeRegressor(max_depth=2, min_samples_leaf=500), x, y, cv=cv,
                                 groups=groups, scoring="r2").mean())
    best = max(poly, key=poly.get)
    buckets = pd.cut(d["quantity"], [0, 6, 12, 24, 47, 100, 300, 2000])
    med_by_bucket = d.groupby(buckets, observed=True)["rel"].median()
    fig, ax = plt.subplots(figsize=(7, 4))
    grid = np.linspace(x.min(), x.max(), 300).reshape(-1, 1)
    ax.scatter(x[::40], 10 ** y[::40], s=4, alpha=0.15, label="order lines (sample)")
    for deg, style in ((1, "--"), (best, "-")):
        m = make_pipeline(PolynomialFeatures(deg), Ridge(alpha=1e-6)).fit(x, y)
        ax.plot(grid, 10 ** m.predict(grid), style, lw=2, label=f"polynomial degree {deg}")
    t = DecisionTreeRegressor(max_depth=2, min_samples_leaf=500).fit(x, y)
    ax.plot(grid, 10 ** t.predict(grid), lw=2, c="green", label="decision tree (depth 2)")
    ax.set_ylim(0.4, 1.6)
    ax.set_xlabel("log10 quantity on the line")
    ax.set_ylabel("unit price / the product's usual price")
    ax.set_title("Bulk discount: a step, not a smooth curve")
    ax.legend(fontsize=8)
    save_fig("storebrain", "reg_bulk_discount", fig)
    return {"cv_r2_polynomial_by_degree": poly, "best_degree": best, "cv_r2_tree_depth2": tree,
            "median_relative_price_by_quantity": {str(k): float(v) for k, v in med_by_bucket.items()},
            "lines_used": len(d)}


def main():
    sales, returns, products = load_tables()
    train, val, test = build_split(sales, returns)
    print("rows  train/val/test:", len(train), len(val), len(test))
    Xtr, ytr = xy(train, "future_spend", log_target=True)
    Xva, yva = xy(val, "future_spend", log_target=True)
    Xte, yte = xy(test, "future_spend", log_target=True)
    groups = train["customer_id"].values

    zoo, one_feature = model_zoo()
    rows, fitted = [], {}
    for name, (model, cap) in zoo.items():
        cols = one_feature if name.startswith("simple linear") else FEATURES
        Xa, ya = subsample(Xtr[cols], ytr, cap) if cap else (Xtr[cols], ytr)
        t0 = time.time()
        model.fit(Xa, ya)
        secs = time.time() - t0
        fitted[name] = (model, cols)
        rows.append({"model": name, "fit_seconds": round(secs, 2),
                     **{f"val_{k}": v for k, v in metrics(yva, model.predict(Xva[cols])).items()}})

    # a rule of thumb the shop could use without any model: "next 90 days = last 90 days"
    rule = np.log1p(val["revenue_90"].clip(lower=0).values)
    rows.append({"model": "rule: next 90 days = last 90 days", "fit_seconds": 0,
                 **{f"val_{k}": v for k, v in metrics(yva, rule).items()}})

    board = pd.DataFrame(rows).sort_values("val_rmse_log").reset_index(drop=True)
    print(board.to_string())

    # --- ensemble: average of the four best boosted/bagged models
    ens_names = [n for n in board["model"] if n in ("random forest", "XGBoost", "LightGBM", "CatBoost")][:4]
    ens_val = np.mean([fitted[n][0].predict(Xva[fitted[n][1]]) for n in ens_names], axis=0)
    ens_row = {"model": f"average of {len(ens_names)} tree ensembles", "fit_seconds": 0,
               **{f"val_{k}": v for k, v in metrics(yva, ens_val).items()}}

    # --- k-fold cross validation + grid search on the strongest single family (LightGBM)
    grid = GridSearchCV(
        lgb.LGBMRegressor(subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=SEED,
                          n_jobs=-1, verbose=-1),
        {"n_estimators": [200, 400], "learning_rate": [0.03, 0.06], "num_leaves": [7, 15, 31],
         "min_child_samples": [20, 60]},
        cv=GroupKFold(5), scoring="neg_root_mean_squared_error", n_jobs=1)
    grid.fit(Xtr, ytr, groups=groups)
    tuned = grid.best_estimator_
    tuned_row = {"model": "LightGBM tuned (5-fold grid search)", "fit_seconds": 0,
                 **{f"val_{k}": v for k, v in metrics(yva, tuned.predict(Xva)).items()}}

    # --- Tweedie: learns the average pounds directly. Models trained on log(spend) predict a typical
    # value and under-predict the big spenders; a Tweedie loss on raw pounds does not.
    ytr_gbp, yva_gbp = train["future_spend"].values, val["future_spend"].values
    tweedie = lgb.LGBMRegressor(objective="tweedie", tweedie_variance_power=1.5, n_estimators=300, learning_rate=0.03,
                                num_leaves=7, min_child_samples=40, subsample=0.8, subsample_freq=1,
                                colsample_bytree=0.8, random_state=SEED, n_jobs=-1, verbose=-1).fit(Xtr, ytr_gbp)
    as_log = lambda m, X: np.log1p(np.clip(m.predict(X), 0, None))  # noqa: E731
    tweedie_row = {"model": "LightGBM Tweedie (raw GBP)", "fit_seconds": 0,
                   **{f"val_{k}": v for k, v in metrics(yva, as_log(tweedie, Xva)).items()}}
    board = pd.concat([board, pd.DataFrame([ens_row, tuned_row, tweedie_row])]).sort_values("val_rmse_log").reset_index(drop=True)

    # --- choose on validation, then touch the test set exactly once.
    # Primary criterion: mean absolute error in pounds (robust to the few giant spenders).
    def test_prediction(name):
        if name == tuned_row["model"]:
            return tuned.predict(Xte)
        if name == tweedie_row["model"]:
            return as_log(tweedie, Xte)
        if name == ens_row["model"]:
            return np.mean([fitted[n][0].predict(Xte[fitted[n][1]]) for n in ens_names], axis=0)
        model, cols = fitted[name]
        return model.predict(Xte[cols])
    candidates = board[~board["model"].str.startswith(("rule", "mean"))]
    winner_name = candidates.sort_values("val_mae_gbp")["model"].iloc[0]
    winner_log = candidates.sort_values("val_rmse_log")["model"].iloc[0]
    result = {
        "leaderboard_validation": board,
        "winner": winner_name,
        "winner_by_log_rmse": winner_log,
        "test_metrics_winner": metrics(yte, test_prediction(winner_name)),
        "test_metrics_winner_by_log_rmse": metrics(yte, test_prediction(winner_log)),
        "test_metrics_tweedie": metrics(yte, as_log(tweedie, Xte)),
        "test_metrics_tuned_lightgbm": metrics(yte, tuned.predict(Xte)),
        "test_metrics_rule_last90": metrics(yte, np.log1p(test["revenue_90"].clip(lower=0).values)),
        "test_metrics_mean_baseline": metrics(yte, np.full_like(yte, ytr.mean())),
        "grid_best_params": grid.best_params_,
        "grid_best_cv_rmse_log": float(-grid.best_score_),
        "sizes": {"train": len(Xtr), "val": len(Xva), "test": len(Xte)},
        "bulk_discount": run_bulk_discount(sales),
    }
    save_json("storebrain", "regression", result)

    # the deployed model: the better of tuned-log and Tweedie on validation pounds error, refit on train+val
    from sklearn.base import clone
    both_X = pd.concat([Xtr, Xva])
    use_tweedie = (board.set_index("model").loc[tweedie_row["model"], "val_mae_gbp"]
                   < board.set_index("model").loc[tuned_row["model"], "val_mae_gbp"])
    if use_tweedie:
        deploy = clone(tweedie).fit(both_X, np.concatenate([ytr_gbp, yva_gbp]))
    else:
        deploy = clone(tuned).fit(both_X, np.concatenate([ytr, yva]))
    joblib.dump({"model": deploy, "features": FEATURES, "scale": "gbp" if use_tweedie else "log"},
                MODELS / "clv_lightgbm.joblib")
    result["deployed_model"] = "LightGBM Tweedie (raw GBP)" if use_tweedie else "LightGBM tuned (log)"
    save_json("storebrain", "regression", result)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    show = board.sort_values("val_mae_gbp", ascending=False)
    ax.barh(show["model"], show["val_mae_gbp"])
    ax.set_xlabel("validation mean absolute error in GBP (lower is better)")
    ax.set_title("Regression leaderboard: next-90-day spend")
    save_fig("storebrain", "reg_leaderboard", fig)
    print("winner:", winner_name, "\ntest:", result["test_metrics_winner"], "\nrule:", result["test_metrics_rule_last90"])


if __name__ == "__main__":
    main()
