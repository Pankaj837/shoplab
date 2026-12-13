"""Step 1.5 - statistics: planning and reading an A/B test (simulated), and why peeking is dangerous.

Run:  setup/py.sh -m src.storebrain.abtest
"""
import matplotlib.pyplot as plt
import numpy as np
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_confint, proportion_effectsize, proportions_ztest

from src.common.report import save_fig, save_json


def sample_size(p_control, p_variant, alpha=0.05, power=0.8):
    effect = proportion_effectsize(p_variant, p_control)
    return int(np.ceil(NormalIndPower().solve_power(effect, alpha=alpha, power=power, ratio=1.0)))


def run_experiment(p_control, p_variant, n_per_group, seed):
    rng = np.random.default_rng(seed)
    a, b = rng.binomial(n_per_group, p_control), rng.binomial(n_per_group, p_variant)
    z, p = proportions_ztest([b, a], [n_per_group, n_per_group])
    lo, hi = proportion_confint(b, n_per_group, method="wilson")
    return {"control_rate": a / n_per_group, "variant_rate": b / n_per_group, "z": float(z), "p_value": float(p),
            "variant_ci95": [float(lo), float(hi)]}


def false_positive_rate_with_peeking(n_per_group, looks, runs=1500, p=0.05, seed=0):
    """A/A test (no real difference). Stop at the first look where p < 0.05 and call it a win."""
    rng = np.random.default_rng(seed)
    hits = 0
    checkpoints = np.linspace(n_per_group / looks, n_per_group, looks).astype(int)
    for _ in range(runs):
        a, b = rng.random(n_per_group) < p, rng.random(n_per_group) < p
        for n in checkpoints:
            ca, cb = a[:n].sum(), b[:n].sum()
            if ca + cb == 0:
                continue
            if proportions_ztest([cb, ca], [n, n])[1] < 0.05:
                hits += 1
                break
    return hits / runs


def main():
    p_control, p_variant = 0.050, 0.060
    n = sample_size(p_control, p_variant)
    result = run_experiment(p_control, p_variant, n, seed=1)
    fpr = {looks: false_positive_rate_with_peeking(n, looks) for looks in (1, 2, 5, 10, 20)}

    # power curve: how many visitors do we need for different lifts?
    lifts = np.arange(0.005, 0.021, 0.0025)
    sizes = [sample_size(p_control, p_control + l) for l in lifts]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    axes[0].plot(lifts * 100, sizes, marker="o")
    axes[0].set_xlabel("lift in click rate (percentage points), from 5.0%")
    axes[0].set_ylabel("visitors needed per group")
    axes[0].set_title("Smaller lifts need far more visitors")
    axes[1].bar([str(k) for k in fpr], [v * 100 for v in fpr.values()])
    axes[1].axhline(5, ls="--", c="red")
    axes[1].set_xlabel("number of times we peeked")
    axes[1].set_ylabel("false 'wins' in A/A tests (%)")
    axes[1].set_title("Peeking inflates false positives (target 5%)")
    save_fig("storebrain", "abtest", fig)
    save_json("storebrain", "abtest", {
        "assumed_control_rate": p_control, "target_variant_rate": p_variant, "alpha": 0.05, "power": 0.8,
        "visitors_needed_per_group": n, "simulated_result": result,
        "false_positive_rate_by_number_of_peeks": fpr,
        "note": "Simulated data. The lesson: fix the sample size first and do not stop early."})
    print(n, result, fpr)


if __name__ == "__main__":
    main()
