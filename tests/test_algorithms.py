"""Tests for the algorithms written by hand."""
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori

from src.storebrain.abtest import sample_size
from src.storebrain.bandit import POLICIES, TRUE_RATES, average_regret
from src.storebrain.basket import eclat, one_hot


def test_eclat_matches_apriori_on_random_baskets():
    rng = np.random.default_rng(0)
    items = [f"i{k}" for k in range(12)]
    baskets = [frozenset(rng.choice(items, size=rng.integers(2, 6), replace=False)) for _ in range(400)]
    min_support = 0.05
    ours = eclat(baskets, int(np.ceil(min_support * len(baskets))), max_len=3)
    frame = pd.DataFrame.sparse.from_spmatrix(one_hot(baskets, items).astype(bool), columns=items)
    theirs = apriori(frame, min_support=min_support, use_colnames=True, max_len=3)
    theirs = {frozenset(r.itemsets): round(r.support * len(baskets)) for r in theirs.itertuples()}
    assert ours == theirs


def test_bandits_beat_random_and_regret_grows_slowly():
    curves = {p.name: average_regret(p, TRUE_RATES, rounds=4000, runs=12) for p in POLICIES}
    assert curves["Thompson sampling"][-1] < 0.65 * curves["random"][-1]
    assert curves["UCB (small bonus, c=0.1)"][-1] < 0.65 * curves["random"][-1]
    assert curves["Thompson sampling"][-1] < curves["UCB1"][-1]     # textbook UCB1 over-explores at 5% click rates
    # regret per round shrinks: the second half adds less than the first half
    t = curves["Thompson sampling"]
    assert (t[-1] - t[1999]) < (t[1999] - t[0])


def test_sample_size_matches_the_textbook_formula():
    # n = (z_alpha/2 + z_beta)^2 * (p1 q1 + p2 q2) / (p1 - p2)^2   with z = 1.96 and 0.8416
    p1, p2 = 0.05, 0.06
    by_hand = (1.96 + 0.8416) ** 2 * (p1 * (1 - p1) + p2 * (1 - p2)) / (p1 - p2) ** 2
    assert abs(sample_size(p1, p2) - by_hand) / by_hand < 0.02
