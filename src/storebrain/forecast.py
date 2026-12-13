"""Step 1.2 (time series) - forecast next week's revenue.

Only about 100 weekly points exist, so simple methods are strong and the comparison is the lesson.
Every model predicts each test week using only data up to the week before (rolling one-step forecast).
Run:  setup/py.sh -m src.storebrain.forecast
"""
import warnings

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from src.common.report import save_fig, save_json
from src.storebrain.data import load_tables

TEST_WEEKS = 10
warnings.filterwarnings("ignore")


def weekly_series(sales):
    s = sales.set_index("invoice_date")["revenue"].resample("W-SUN").sum()
    s = s.iloc[1:-1]       # first and last weeks are partial
    return s


def smape(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return float(np.mean(2 * np.abs(y - p) / (np.abs(y) + np.abs(p) + 1e-9)))


def fourier(index, k=2):
    t = np.asarray(index.isocalendar().week, dtype=float)
    cols = {}
    for j in range(1, k + 1):
        cols[f"sin{j}"] = np.sin(2 * np.pi * j * t / 52.18)
        cols[f"cos{j}"] = np.cos(2 * np.pi * j * t / 52.18)
    return pd.DataFrame(cols, index=index)


def lag_frame(y):
    d = pd.DataFrame({"y": y})
    for lag in (1, 2, 3, 4):
        d[f"lag{lag}"] = y.shift(lag)
    d["roll4"] = y.shift(1).rolling(4).mean()
    d = d.join(fourier(y.index, 1))
    return d


def main():
    sales, _, _ = load_tables()
    y = weekly_series(sales) / 1e3          # thousand GBP
    train_end = len(y) - TEST_WEEKS
    test_idx = y.index[train_end:]
    preds = {}

    preds["naive (last week)"] = y.shift(1)[test_idx]
    preds["seasonal naive (same week last year)"] = y.shift(52)[test_idx]
    growth = [y.iloc[i - 8:i].sum() / y.iloc[i - 60:i - 52].sum() for i in range(train_end, len(y))]
    preds["seasonal naive x recent growth"] = pd.Series(
        [y.iloc[i - 52] * g for i, g in zip(range(train_end, len(y)), growth)], index=test_idx)

    holt, arima = [], []
    ex = fourier(y.index, 2)
    for i in range(train_end, len(y)):
        hist = y.iloc[:i]
        fit = ExponentialSmoothing(hist, trend="add", damped_trend=True).fit()
        holt.append(float(fit.forecast(1).iloc[0]))
        am = ARIMA(hist, exog=ex.iloc[:i], order=(1, 0, 1), trend="c").fit()
        arima.append(float(am.forecast(1, exog=ex.iloc[[i]]).iloc[0]))
    preds["Holt damped trend"] = pd.Series(holt, index=test_idx)
    preds["ARIMA(1,0,1) + yearly Fourier terms"] = pd.Series(arima, index=test_idx)

    frame = lag_frame(y).dropna()
    gb = []
    for i in range(train_end, len(y)):
        tr = frame[frame.index < y.index[i]]
        model = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=4, min_child_samples=5,
                                  random_state=0, verbose=-1).fit(tr.drop(columns="y"), tr["y"])
        gb.append(float(model.predict(frame.loc[[y.index[i]]].drop(columns="y"))[0]))
    preds["LightGBM on lags"] = pd.Series(gb, index=test_idx)

    actual = y[test_idx]
    rows = [{"model": name, "mae_kgbp": float(np.mean(np.abs(actual - p))), "smape": smape(actual, p)}
            for name, p in preds.items()]
    board = pd.DataFrame(rows).sort_values("mae_kgbp").reset_index(drop=True)
    print(board.to_string())

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(y.index[-40:], y.iloc[-40:], c="black", lw=2, label="actual")
    for name in board["model"].head(3):
        ax.plot(test_idx, preds[name], marker="o", label=name)
    ax.axvline(test_idx[0], ls="--", c="grey")
    ax.set_ylabel("weekly revenue, thousand GBP")
    ax.set_title(f"Forecast of the last {TEST_WEEKS} weeks (one week ahead)")
    ax.legend(fontsize=8)
    save_fig("storebrain", "ts_forecast", fig)
    save_json("storebrain", "forecast", {
        "leaderboard": board, "test_weeks": TEST_WEEKS, "n_weeks_total": len(y),
        "test_from": str(test_idx[0].date()), "test_to": str(test_idx[-1].date()),
        "caveat": "Only about two years of history: one seasonal cycle for training, so seasonal methods have a single example."})


if __name__ == "__main__":
    main()
