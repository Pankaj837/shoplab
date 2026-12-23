"""BG/NBD and Gamma-Gamma are checked against simulated shops where the true answer is known."""
import numpy as np
import pandas as pd

from src.storebrain.clv_probabilistic import expected_purchases, expected_value, fit_bgnbd, fit_gamma_gamma, p_alive, purchase_days, summary

TRUE = dict(r=0.8, alpha=6.0, a=0.8, b=2.5)


def simulate_shop(n, observed_weeks, future_weeks, seed=0, **p):
    """Every customer buys at their own rate and may leave after any repeat purchase (the BG/NBD story)."""
    p = {**TRUE, **p}
    rng = np.random.default_rng(seed)
    rate = rng.gamma(p["r"], 1 / p["alpha"], n)
    leave = np.clip(rng.beta(p["a"], p["b"], n), 1e-6, 1.0)      # a probability of exactly 0 would overflow the generator
    rows = []
    for i in range(n):
        n_repeat = rng.geometric(leave[i])                      # repeat purchases made before leaving for good
        times = np.cumsum(rng.exponential(1 / rate[i], n_repeat))
        seen = times[times <= observed_weeks]
        later = int(((times > observed_weeks) & (times <= observed_weeks + future_weeks)).sum())
        rows.append((len(seen), seen[-1] if len(seen) else 0.0, observed_weeks, later))
    return pd.DataFrame(rows, columns=["x", "t_x", "T", "future"])


def test_bgnbd_recovers_the_shop_and_predicts_the_future():
    shop = simulate_shop(6000, observed_weeks=40, future_weeks=13)
    r, alpha, a, b = fit_bgnbd(shop["x"], shop["t_x"], shop["T"])
    assert 0.6 < r < 1.1 and 4 < alpha < 9                       # how often customers buy
    assert 0.12 < a / (a + b) < 0.45                              # share who leave after a purchase (true 0.24)
    predicted = expected_purchases((r, alpha, a, b), shop["x"], shop["t_x"], shop["T"], 13).mean()
    assert abs(predicted / shop["future"].mean() - 1) < 0.08      # matches what the simulated customers really did


def test_bgnbd_also_works_when_dropout_is_slow():
    """a < 1 and a > 1 use the same formula; make sure the second shape is fine too."""
    shop = simulate_shop(5000, 40, 13, seed=3, a=1.6, b=4.0)
    params = fit_bgnbd(shop["x"], shop["t_x"], shop["T"])
    predicted = expected_purchases(params, shop["x"], shop["t_x"], shop["T"], 13).mean()
    assert abs(predicted / shop["future"].mean() - 1) < 0.08


def test_bgnbd_with_the_dropout_shape_seen_in_the_real_shop():
    """The real shop fits a around 0.15 (most customers almost never leave, a few leave at once)."""
    shop = simulate_shop(6000, 40, 13, seed=5, r=0.65, alpha=9.0, a=0.15, b=3.0)
    params = fit_bgnbd(shop["x"], shop["t_x"], shop["T"])
    predicted = expected_purchases(params, shop["x"], shop["t_x"], shop["T"], 13).mean()
    assert abs(predicted / shop["future"].mean() - 1) < 0.08


def test_probability_alive_behaves():
    params = (0.8, 6.0, 0.8, 2.5)
    x = np.array([0, 3, 3, 3])
    t_x = np.array([0.0, 30.0, 20.0, 5.0])        # the last purchase was recent, then older, then very old
    alive = p_alive(params, x, t_x, 31.0)
    assert alive[0] == 1.0                         # seen once: the model has no evidence of leaving
    assert np.all((alive > 0) & (alive <= 1))
    assert alive[1] > alive[2] > alive[3]          # the longer the silence, the less likely they are still around


def test_gamma_gamma_recovers_value_per_purchase():
    rng = np.random.default_rng(1)
    p, q, g = 4.0, 5.0, 15.0
    n = 5000
    x = rng.integers(1, 12, n)
    nu = rng.gamma(q, 1 / g, n)                    # each customer's own spending level
    m = np.array([rng.gamma(p * k, 1 / (nu_i * k)) for k, nu_i in zip(x, nu)])   # mean of their k purchases
    fit = fit_gamma_gamma(m, x)
    assert abs(fit[0] / p - 1) < 0.25 and abs(fit[1] / q - 1) < 0.35
    population_mean = p * g / (q - 1)
    assert abs(expected_value(fit, [0.0], [0])[0] / population_mean - 1) < 0.2
    # more evidence of a big spender moves the estimate up, but not all the way to the raw average
    low, high = expected_value(fit, [10.0, 100.0], [3, 3])
    assert low < high


def test_summary_never_sees_the_cutoff_or_later():
    sales = pd.DataFrame({
        "customer_id": pd.array([1, 1, 1, 2], dtype="Int64"),
        "invoice_date": pd.to_datetime(["2011-01-03 10:00", "2011-01-17 12:00", "2011-03-01 09:00", "2011-02-01 09:00"]),
        "revenue": [10.0, 20.0, 999.0, 5.0],
    })
    days = purchase_days(sales)
    s = summary(days, "2011-03-01").loc[1]
    assert s["x"] == 1 and s["m"] == 20.0 and s["t_x"] == 2.0     # the 999 order on the cutoff day is not used
    changed = sales.assign(revenue=[10.0, 20.0, 1.0, 5.0])
    assert summary(purchase_days(changed), "2011-03-01").equals(summary(days, "2011-03-01"))
    assert summary(days, "2011-03-01").loc[2, "x"] == 0


def test_what_happened_is_counted_in_purchase_days_not_invoices():
    import pandas as pd

    from src.storebrain.clv_probabilistic import actual_purchase_days, purchase_days
    when = ["2011-05-31 10:00", "2011-06-01 09:00", "2011-06-01 15:00", "2011-07-01 09:00", "2011-08-30 09:00"]   # the last is day 91
    sales = pd.DataFrame({"customer_id": 1, "invoice_date": pd.to_datetime(when), "revenue": 5.0})
    assert actual_purchase_days(purchase_days(sales), "2011-06-01").to_dict() == {1: 2}
