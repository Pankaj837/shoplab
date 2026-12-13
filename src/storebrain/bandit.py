"""Step 1.5 - reinforcement learning on a menu of offers: UCB and Thompson sampling, written by hand.

Which offer should the shop show? Each show is a click or no click. We do not know the true click
rates, so the algorithm must explore a little and exploit what it learns.
The clicks are SIMULATED (we have no real click data). Say so everywhere this is shown.
Run:  setup/py.sh -m src.storebrain.bandit
"""
import matplotlib.pyplot as plt
import numpy as np

from src.common.report import save_fig, save_json

OFFERS = ["free postage", "10% off", "bundle of 3", "new arrivals", "gift wrap", "flash sale"]
TRUE_RATES = np.array([0.040, 0.050, 0.070, 0.045, 0.030, 0.055])   # hidden from the algorithms


class RandomPolicy:
    name = "random"

    def __init__(self, n, rng): self.n, self.rng = n, rng
    def choose(self, t): return int(self.rng.integers(self.n))
    def update(self, arm, reward): pass


class EpsilonGreedy:
    name = "epsilon-greedy (0.1)"

    def __init__(self, n, rng, eps=0.1):
        self.n, self.rng, self.eps = n, rng, eps
        self.shows, self.clicks = np.zeros(n), np.zeros(n)

    def choose(self, t):
        if self.rng.random() < self.eps or self.shows.min() == 0:
            return int(self.rng.integers(self.n))
        return int(np.argmax(self.clicks / self.shows))

    def update(self, arm, reward):
        self.shows[arm] += 1
        self.clicks[arm] += reward


class UCB1:
    """Show the offer with the highest 'average + bonus'. The bonus is large for offers shown rarely."""
    name = "UCB1"

    def __init__(self, n, rng, c=2.0):
        self.n, self.c = n, c
        self.shows, self.clicks = np.zeros(n), np.zeros(n)

    def choose(self, t):
        untried = np.where(self.shows == 0)[0]
        if len(untried):
            return int(untried[0])
        mean = self.clicks / self.shows
        bonus = np.sqrt(self.c * np.log(t + 1) / self.shows)
        return int(np.argmax(mean + bonus))

    def update(self, arm, reward):
        self.shows[arm] += 1
        self.clicks[arm] += reward


class UCBSmallBonus(UCB1):
    """Same algorithm, smaller exploration bonus. Click rates are tiny (about 5%), so the textbook bonus
    is far too big and keeps exploring for thousands of shows. The constant has to be tuned."""
    name = "UCB (small bonus, c=0.1)"

    def __init__(self, n, rng):
        super().__init__(n, rng, c=0.1)


class Thompson:
    """Keep a Beta belief about each offer's click rate; draw one sample from each; show the best draw."""
    name = "Thompson sampling"

    def __init__(self, n, rng):
        self.rng = rng
        self.alpha, self.beta = np.ones(n), np.ones(n)

    def choose(self, t):
        return int(np.argmax(self.rng.beta(self.alpha, self.beta)))

    def update(self, arm, reward):
        self.alpha[arm] += reward
        self.beta[arm] += 1 - reward


POLICIES = [RandomPolicy, EpsilonGreedy, UCB1, UCBSmallBonus, Thompson]


def simulate(policy_cls, rates, rounds, seed):
    rng = np.random.default_rng(seed)
    policy = policy_cls(len(rates), rng)
    best = rates.max()
    regret = np.zeros(rounds)
    total = 0.0
    for t in range(rounds):
        arm = policy.choose(t)
        reward = float(rng.random() < rates[arm])
        policy.update(arm, reward)
        total += best - rates[arm]          # expected regret: what we lost by not showing the best offer
        regret[t] = total
    return regret


def average_regret(policy_cls, rates, rounds=5000, runs=100):
    return np.mean([simulate(policy_cls, rates, rounds, seed) for seed in range(runs)], axis=0)


def main():
    rounds, runs = 5000, 100
    curves = {p.name: average_regret(p, TRUE_RATES, rounds, runs) for p in POLICIES}
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for name, c in curves.items():
        ax.plot(c, label=name)
    ax.set_xlabel("offers shown")
    ax.set_ylabel("cumulative regret (clicks lost per 1 show, summed)")
    ax.set_title(f"Offer picker on simulated clicks, average of {runs} runs")
    ax.legend()
    save_fig("storebrain", "bandit_regret", fig)

    # how sensitive is UCB to its bonus constant?
    cs = [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0]
    sweep = {}
    for c in cs:
        class _U(UCB1):
            def __init__(self, n, rng, c=c):
                super().__init__(n, rng, c=c)
        sweep[c] = float(average_regret(_U, TRUE_RATES, rounds, 30)[-1])
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    ax.plot(list(sweep), list(sweep.values()), marker="o")
    ax.axhline(curves["Thompson sampling"][-1], ls="--", c="green", label="Thompson (no constant to tune)")
    ax.set_xscale("log")
    ax.set_xlabel("UCB exploration constant c")
    ax.set_ylabel(f"regret after {rounds} shows")
    ax.set_title("UCB needs its constant tuned")
    ax.legend()
    save_fig("storebrain", "bandit_ucb_constant", fig)

    # one live run to show what each policy actually shows
    shows = {}
    for p in POLICIES:
        rng = np.random.default_rng(7)
        pol = p(len(TRUE_RATES), rng)
        counts = np.zeros(len(TRUE_RATES), dtype=int)
        for t in range(rounds):
            a = pol.choose(t)
            pol.update(a, float(rng.random() < TRUE_RATES[a]))
            counts[a] += 1
        shows[p.name] = {OFFERS[i]: int(c) for i, c in enumerate(counts)}
    res = {"offers": OFFERS, "true_click_rates_simulated": dict(zip(OFFERS, TRUE_RATES)),
           "rounds": rounds, "runs": runs,
           "ucb_regret_by_constant": sweep,
           "final_regret": {k: float(v[-1]) for k, v in curves.items()},
           "share_of_shows_on_best_offer": {k: v[OFFERS[int(np.argmax(TRUE_RATES))]] / rounds for k, v in shows.items()},
           "note": "Clicks are simulated. Real click data would be needed before trusting these rates."}
    save_json("storebrain", "bandit", res)
    print(res["final_regret"], res["share_of_shows_on_best_offer"])


if __name__ == "__main__":
    main()
