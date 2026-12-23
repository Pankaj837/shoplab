"""Step 1.2b - a second way to predict customer value: a probabilistic model of buying behaviour.

BG/NBD (Fader, Hardie and Lee, 2005) says: while a customer is "alive" they buy at their own steady rate; after each
repeat purchase they may quietly leave for good. It needs only three numbers per customer (how many repeat purchase
days, when the last one was, how long they have been known) and four numbers for the whole shop.
Gamma-Gamma (Fader and Hardie, 2013) adds how much a customer usually spends per purchase day.
Expected spend = expected purchases x expected value per purchase.

Everything is written here with numpy/scipy (no extra package) and checked against simulated shops with known answers
(tests/test_clv.py). It is compared on the SAME time split as the gradient-boosting models, plus two more ideas:
a two-part model (will they buy x how much if they do) and LightGBM given the BG/NBD numbers as extra features.

Run:  setup/py.sh -m src.storebrain.clv_probabilistic
"""
import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln, hyp2f1
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, roc_auc_score

from src.common.paths import MODELS
from src.common.report import load_json, save_fig, save_json
from src.storebrain.data import FEATURES, HORIZON_DAYS, TEST_CUTOFFS, VAL_CUTOFFS, build_split, load_tables

HORIZON_WEEKS = HORIZON_DAYS / 7
BG_COLUMNS = ["bg_expected_orders", "bg_p_alive", "gg_value", "bg_expected_spend"]


# ----------------------------------------------------------------------------- BG/NBD
def bgnbd_loglik(log_params, x, t_x, T):
    """Log-likelihood of every customer. x repeat purchase days, t_x weeks from first to last purchase, T weeks known."""
    r, alpha, a, b = np.exp(log_params)
    x1 = np.maximum(x, 1)
    a1 = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
    a2 = gammaln(a + b) + gammaln(b + x) - gammaln(b) - gammaln(a + b + x)
    a3 = -(r + x) * np.log(alpha + T)
    a4 = np.log(a) - np.log(b + x1 - 1) - (r + x) * np.log(alpha + t_x)
    return a1 + a2 + np.logaddexp(a3, np.where(x > 0, a4, -np.inf))


def fit_bgnbd(x, t_x, T):
    """Returns (r, alpha, a, b). r, alpha: how often customers buy; a, b: how quickly they leave."""
    x, t_x, T = (np.asarray(v, dtype=float) for v in (x, t_x, T))
    res = minimize(lambda p: -bgnbd_loglik(p, x, t_x, T).sum(), np.log([1.0, 10.0, 1.0, 3.0]),
                   method="L-BFGS-B", bounds=[(-5, 5)] * 4)
    if not res.success:
        raise RuntimeError(f"BG/NBD fit did not converge: {res.message}")
    return tuple(float(v) for v in np.exp(res.x))


def p_alive(params, x, t_x, T):
    """Probability that the customer has not left yet. A customer seen once is alive by the model's assumption."""
    r, alpha, a, b = params
    x, t_x, T = (np.asarray(v, dtype=float) for v in (x, t_x, T))
    ratio = np.exp((r + x) * (np.log(alpha + T) - np.log(alpha + t_x)))
    return np.where(x > 0, 1.0 / (1.0 + a / (b + np.maximum(x, 1) - 1) * ratio), 1.0)


def expected_purchases(params, x, t_x, T, t):
    """Expected number of purchase days in the next t weeks, given the customer's history (Fader et al. 2005, eq. 10)."""
    r, alpha, a, b = params
    if abs(a - 1) < 1e-4:                    # the formula has a pole at a = 1
        a = 1 + 1e-4
    x, t_x, T = (np.asarray(v, dtype=float) for v in (x, t_x, T))
    z = t / (alpha + T + t)
    top = (a + b + x - 1) / (a - 1) * (1 - ((alpha + T) / (alpha + T + t)) ** (r + x) * hyp2f1(r + x, b + x, a + b + x - 1, z))
    bottom = 1 + np.where(x > 0, a / (b + np.maximum(x, 1) - 1) * ((alpha + T) / (alpha + t_x)) ** (r + x), 0.0)
    return top / bottom


# ----------------------------------------------------------------------------- Gamma-Gamma
def gg_loglik(log_params, m, x):
    p, q, g = np.exp(log_params)
    return (gammaln(p * x + q) - gammaln(p * x) - gammaln(q) + q * np.log(g) + (p * x - 1) * np.log(m)
            + p * x * np.log(x) - (p * x + q) * np.log(g + m * x))


def fit_gamma_gamma(m, x):
    """m: mean value of a repeat purchase day, x: how many repeat days. Only customers with x >= 1."""
    m, x = np.asarray(m, dtype=float), np.asarray(x, dtype=float)
    res = minimize(lambda p: -gg_loglik(p, m, x).sum(), np.log([2.0, 3.0, 10.0]), method="L-BFGS-B",
                   bounds=[(-5, 6), (np.log(1.05), 6), (-5, 8)])
    if not res.success:
        raise RuntimeError(f"Gamma-Gamma fit did not converge: {res.message}")
    return tuple(float(v) for v in np.exp(res.x))


def expected_value(params, m, x):
    """Expected value of the next purchase day. With no repeat purchases yet it is the shop-wide average."""
    p, q, g = params
    x = np.asarray(x, dtype=float)
    m = np.where(x > 0, np.asarray(m, dtype=float), 0.0)
    return p * (g + x * m) / (p * x + q - 1)


# ----------------------------------------------------------------------------- from the sales table to features
def purchase_days(sales):
    """One row per customer and day, with what they spent that day (several invoices on one day count once)."""
    known = sales[sales["customer_id"].notna()]
    return (known.assign(day=known["invoice_date"].dt.normalize())
            .groupby(["customer_id", "day"], as_index=False)["revenue"].sum().sort_values(["customer_id", "day"]))


def summary(days, cutoff):
    """x, t_x, T and m for every customer known before `cutoff`. Uses nothing from the cutoff on."""
    cutoff = pd.Timestamp(cutoff)
    past = days[days["day"] < cutoff]
    g = past.groupby("customer_id")
    first, last = g["day"].min(), g["day"].max()
    x = g.size() - 1
    first_value = g["revenue"].first()
    repeat_mean = ((g["revenue"].sum() - first_value) / x.clip(lower=1)).where(x > 0)
    return pd.DataFrame({"x": x, "t_x": (last - first).dt.days / 7, "T": (cutoff - first).dt.days / 7, "m": repeat_mean})


def actual_purchase_days(days, cutoff):
    """What really happened: each customer's number of purchase days in the 90 days from the cutoff (the unit BG/NBD predicts;
    `future_orders` counts invoices, and one day can hold several)."""
    cutoff = pd.Timestamp(cutoff)
    return days[(days["day"] >= cutoff) & (days["day"] < cutoff + pd.Timedelta(days=HORIZON_DAYS))].groupby("customer_id").size()


def fit_shop(days, cutoff):
    """Fits both models on everything before the cutoff."""
    s = summary(days, cutoff)
    bg = fit_bgnbd(s["x"], s["t_x"], s["T"])
    rep = s[s["x"] > 0]
    return {"bgnbd": bg, "gamma_gamma": fit_gamma_gamma(rep["m"], rep["x"]), "summary": s}


def predict_table(days, cutoff, model=None):
    """Per customer: expected purchase days in 90 days, probability alive, expected value and expected spend."""
    model = model or fit_shop(days, cutoff)
    s = model["summary"] if "summary" in model else summary(days, cutoff)
    out = pd.DataFrame(index=s.index)
    out["bg_expected_orders"] = expected_purchases(model["bgnbd"], s["x"], s["t_x"], s["T"], HORIZON_WEEKS)
    out["bg_p_alive"] = p_alive(model["bgnbd"], s["x"], s["t_x"], s["T"])
    out["gg_value"] = expected_value(model["gamma_gamma"], s["m"].fillna(0), s["x"])
    out["bg_expected_spend"] = out["bg_expected_orders"] * out["gg_value"]
    out.index.name = "customer_id"
    return out.reset_index().assign(customer_id=lambda d: d["customer_id"].astype(int))


def add_bg_features(frame, days):
    """Adds the four BG/NBD columns to a stack of snapshots, fitting each cutoff only on its own past."""
    parts = []
    for cutoff, chunk in frame.groupby("cutoff"):
        pred = predict_table(days, cutoff)
        parts.append(chunk.merge(pred, on="customer_id", how="left"))
    return pd.concat(parts, ignore_index=True)


# ----------------------------------------------------------------------------- scoring
def spend_scores(y_true, y_pred):
    """Pounds-based scores. The shop cares about total money and about finding the big spenders, not only the average error."""
    y_pred = np.clip(y_pred, 0, None)
    top = np.argsort(-y_pred)[: max(1, len(y_pred) // 10)]
    return {
        "mae_gbp": float(mean_absolute_error(y_true, y_pred)),
        "rmse_gbp": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "total_predicted_over_actual": float(y_pred.sum() / y_true.sum()),
        "rank_correlation": float(spearmanr(y_true, y_pred)[0]),
        "top10pct_share_of_actual_spend": float(y_true[top].sum() / y_true.sum()),
    }


def paired_bootstrap(err_a, err_b, n_boot=2000, seed=0):
    """Mean of (error A - error B) over customers with a 95% range from resampling customers.
    Negative means A is better. If the range contains 0, the difference could be luck."""
    d = np.asarray(err_a) - np.asarray(err_b)
    rng = np.random.default_rng(seed)
    means = rng.choice(d, (n_boot, len(d))).mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean_difference_gbp": float(d.mean()), "low": float(lo), "high": float(hi), "clearly_different": bool(lo > 0 or hi < 0)}


def lgbm(objective="regression", seed=0, **extra):
    """Fixed middle-of-the-grid settings, so that with and without the BG/NBD features is a like-for-like comparison."""
    params = dict(n_estimators=200, learning_rate=0.03, num_leaves=15, min_child_samples=40, subsample=0.8,
                  subsample_freq=1, colsample_bytree=0.8, random_state=seed, n_jobs=-1, verbose=-1)
    params.update(extra)
    return (lgb.LGBMClassifier if objective == "binary" else lgb.LGBMRegressor)(objective=objective, **params)


def two_part(train, test, cols, seed=0):
    """P(order in 90 days) x expected spend of the customers who did order."""
    p_order = lgbm("binary", seed).fit(train[cols], 1 - train["churned"]).predict_proba(test[cols])[:, 1]
    bought = train[train["future_spend"] > 0]
    size = lgbm("gamma", seed).fit(bought[cols], bought["future_spend"]).predict(test[cols])
    return p_order * size


def main():
    sales, returns, _ = load_tables()
    days = purchase_days(sales)
    train, val, test = build_split(sales, returns)
    reg = load_json("storebrain", "regression")
    out = {"population": {}, "spend": {}, "churn": {}, "notes": {}}

    # 1. BG/NBD + Gamma-Gamma fitted on the past of each evaluation cutoff only
    deployed = joblib.load(MODELS / "clv_lightgbm.joblib")

    # The deployed model was refit on training + validation months, so on the validation month it has already seen the
    # answers. There the same settings are fitted on the training months only.
    target = np.log1p(train["future_spend"]) if deployed["scale"] == "log" else train["future_spend"]
    train_only = clone(deployed["model"]).fit(train[FEATURES], target)

    def lightgbm_pred(model, df):
        raw = np.clip(model.predict(df[FEATURES]), 0, None)
        return np.expm1(raw) if deployed["scale"] == "log" else raw
    for name, frame, cutoff in (("validation", val, VAL_CUTOFFS[0]), ("test", test, TEST_CUTOFFS[0])):
        model = fit_shop(days, cutoff)
        out["population"][name] = {"bgnbd_r_alpha_a_b": model["bgnbd"], "gamma_gamma_p_q_gamma": model["gamma_gamma"],
                                   "customers_in_fit": int(len(model["summary"])),
                                   "gg_spearman_frequency_vs_value": float(spearmanr(
                                       model["summary"].dropna()["x"], model["summary"].dropna()["m"])[0])}
        tab = predict_table(days, cutoff, model)
        f = frame.merge(tab, on="customer_id", how="left")
        if not f["bg_expected_spend"].notna().all():               # a real check: asserts vanish under python -O
            raise ValueError("BG/NBD gave no number for some customer")
        f["actual_days"] = f["customer_id"].map(actual_purchase_days(days, cutoff)).fillna(0)
        y = f["future_spend"].values
        mean_pred = np.full(len(f), train["future_spend"].mean())
        booster = train_only if name == "validation" else deployed["model"]
        preds = {"rule": f["revenue_90"].values, "lightgbm": lightgbm_pred(booster, f), "bgnbd": f["bg_expected_spend"].values}
        preds["blend"] = (preds["lightgbm"] + preds["bgnbd"]) / 2
        out["spend"][name] = {
            "mean of training months": spend_scores(y, mean_pred),
            "rule: next 90 days = last 90 days": spend_scores(y, preds["rule"]),
            "deployed LightGBM (tuned, log)": spend_scores(y, preds["lightgbm"]),
            "BG/NBD + Gamma-Gamma": spend_scores(y, preds["bgnbd"]),
            "average of those two": spend_scores(y, preds["blend"]),
        }
        err = {k: np.abs(np.clip(v, 0, None) - y) for k, v in preds.items()}
        out.setdefault("mae_difference", {})[name] = {
            "BG/NBD minus deployed LightGBM": paired_bootstrap(err["bgnbd"], err["lightgbm"]),
            "BG/NBD minus rule": paired_bootstrap(err["bgnbd"], err["rule"]),
            "deployed LightGBM minus rule": paired_bootstrap(err["lightgbm"], err["rule"]),
            "average minus deployed LightGBM": paired_bootstrap(err["blend"], err["lightgbm"]),
            "average minus rule": paired_bootstrap(err["blend"], err["rule"]),
        }
        out["churn"][name] = {"BG/NBD (fewer expected purchases = more likely to leave)":
                              float(roc_auc_score(f["churned"], -f["bg_expected_orders"])),
                              "BG/NBD probability alive": float(roc_auc_score(f["churned"], -f["bg_p_alive"]))}
        out["notes"][name] = {"customers": int(len(f)),
                              "mean_expected_purchase_days_90d": float(f["bg_expected_orders"].mean()),
                              "mean_actual_purchase_days_90d": float(f["actual_days"].mean())}
        if name == "test":
            test_f = f
    # what the API and dashboard use: the shop-wide numbers fitted on all history, as of the day after the last sale
    today = sales["invoice_date"].max().normalize() + pd.Timedelta(days=1)
    final = fit_shop(days, today)
    joblib.dump({"bgnbd": final["bgnbd"], "gamma_gamma": final["gamma_gamma"], "fitted_before": str(today.date())},
                MODELS / "bgnbd.joblib")

    # 2. two-part model and LightGBM + BG/NBD features. Same settings both ways, averaged over 5 seeds,
    # chosen by nothing: the test set is only read.
    train_f, val_f = add_bg_features(train, days), add_bg_features(val, days)
    test_f2 = add_bg_features(test, days)
    plain, with_bg = FEATURES, FEATURES + BG_COLUMNS
    seeds = range(5)
    for name, frame in (("validation", val_f), ("test", test_f2)):
        y = frame["future_spend"].values
        two = np.mean([two_part(train_f, frame, plain, s) for s in seeds], axis=0)
        out["spend"][name]["two-part model (will they buy x how much)"] = spend_scores(y, two)
        base_runs, bg_runs, auc_plain, auc_bg = [], [], [], []
        for s in seeds:
            for cols, runs, aucs in ((plain, base_runs, auc_plain), (with_bg, bg_runs, auc_bg)):
                reg_m = lgbm("regression", s).fit(train_f[cols], np.log1p(train_f["future_spend"]))
                runs.append(np.expm1(np.clip(reg_m.predict(frame[cols]), 0, None)))
                clf = lgbm("binary", s, class_weight="balanced").fit(train_f[cols], train_f["churned"])
                aucs.append(roc_auc_score(frame["churned"], clf.predict_proba(frame[cols])[:, 1]))
        out["spend"][name]["LightGBM, same settings, 5 seeds"] = spend_scores(y, np.mean(base_runs, axis=0))
        out["spend"][name]["LightGBM + BG/NBD features, 5 seeds"] = spend_scores(y, np.mean(bg_runs, axis=0))
        out["churn"][name]["LightGBM, same settings (mean of 5 seeds)"] = float(np.mean(auc_plain))
        out["churn"][name]["LightGBM + BG/NBD features (mean of 5 seeds)"] = float(np.mean(auc_bg))
        out["churn"][name]["seed spread (std) plain / with BG/NBD"] = [float(np.std(auc_plain)), float(np.std(auc_bg))]

    # 3. do the expected purchases match what really happened? (deciles of the prediction, test cutoff)
    d = test_f.copy()
    d["decile"] = pd.qcut(d["bg_expected_orders"].rank(method="first"), 10, labels=False) + 1
    by = d.groupby("decile").agg(predicted=("bg_expected_orders", "mean"), actual=("actual_days", "mean"))
    out["calibration_deciles"] = by.reset_index().to_dict("records")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(by.index, by["predicted"], "o-", label="BG/NBD expected")
    ax.plot(by.index, by["actual"], "s--", label="what happened")
    ax.set_xlabel("customers sorted from least to most expected purchases (deciles)")
    ax.set_ylabel("purchase days in the next 90 days")
    ax.set_title("BG/NBD on the untouched test month")
    ax.legend()
    save_fig("storebrain", "clv_deciles", fig)
    out["settings_source"] = {"deployed_regression_grid": reg["grid_best_params"]}
    save_json("storebrain", "clv_probabilistic", out)
    for part in ("spend", "churn"):
        for split in ("validation", "test"):
            print(part, split)
            for k, v in out[part][split].items():
                print("   ", k, v)


if __name__ == "__main__":
    main()
