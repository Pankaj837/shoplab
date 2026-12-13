"""The hand-written formulas against a second, unrelated way of getting the same number.

The customer-value formulas (BG/NBD, Gamma-Gamma) are compared with numerical integration of the model's definition,
ROUGE with a brute-force search, so a slip in the algebra cannot pass just because the code agrees with itself.
"""
import itertools

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import beta as beta_fn
from scipy.special import gamma as gamma_fn

from src.reviewlens.metrics import lcs_len
from src.storebrain.clv_probabilistic import bgnbd_loglik, expected_purchases, expected_value, gg_loglik, p_alive

SHOPS = [(0.8, 6.0, 0.8, 2.5), (0.65, 9.0, 0.15, 3.0), (1.4, 12.0, 2.2, 4.0)]     # r, alpha, a, b
HISTORIES = [(0, 0.0, 30.0), (1, 4.0, 30.0), (4, 22.0, 26.0), (12, 40.0, 41.0)]     # x, t_x, T (weeks)


def gamma_density(v, shape, rate):
    return rate ** shape / gamma_fn(shape) * v ** (shape - 1) * np.exp(-rate * v)


def positive_integral(f):
    """Integral of f over (0, infinity), in log space so that a narrow peak near zero cannot be stepped over."""
    return quad(lambda u: f(np.exp(u)) * np.exp(u), -30, 12, limit=400, epsabs=0, epsrel=1e-12)[0]


def over_rates(f, r, alpha):
    """Integral of f(rate) over the shop's distribution of buying rates."""
    return positive_integral(lambda lam: f(lam) * gamma_density(lam, r, alpha))


def over_leaving(f, a, b):
    """Integral of f(p) over the shop's distribution of the chance of leaving after a purchase."""
    return quad(f, 0, 1, weight="alg", wvar=(a - 1, b - 1), limit=400, epsabs=0, epsrel=1e-12)[0] / beta_fn(a, b)


def parts(shop, x, t_x, T):
    """Likelihood of a history, split into "still here at T" and "left after the last purchase"."""
    r, alpha, a, b = shop
    here = over_rates(lambda lam: lam ** x * np.exp(-lam * T), r, alpha) * over_leaving(lambda p: (1 - p) ** x, a, b)
    left = 0.0
    if x > 0:
        left = over_rates(lambda lam: lam ** x * np.exp(-lam * t_x), r, alpha) * over_leaving(lambda p: p * (1 - p) ** (x - 1), a, b)
    return here, left


@pytest.mark.parametrize("shop", SHOPS)
@pytest.mark.parametrize("x,t_x,T", HISTORIES)
def test_bgnbd_likelihood_and_probability_alive_match_integration(shop, x, t_x, T):
    here, left = parts(shop, x, t_x, T)
    got = bgnbd_loglik(np.log(shop), np.array([x]), np.array([t_x]), np.array([T]))[0]
    assert got == pytest.approx(np.log(here + left), abs=1e-6)
    assert p_alive(shop, x, t_x, T) == pytest.approx(here / (here + left), abs=1e-6)


@pytest.mark.parametrize("shop", SHOPS)
@pytest.mark.parametrize("x,t_x,T", HISTORIES)
def test_bgnbd_expected_purchases_match_integration(shop, x, t_x, T):
    r, alpha, a, b = shop
    weeks = 13.0
    here, left = parts(shop, x, t_x, T)

    def given_p(p):      # still here now, then buys (1 - exp(-rate*p*weeks)) / p times on average; rate integrated out
        k = r + x
        base = alpha ** r * gamma_fn(k) / gamma_fn(r)
        return base * ((alpha + T) ** -k - (alpha + T + p * weeks) ** -k) / max(p, 1e-12) if p > 1e-9 else base * k * weeks * (alpha + T) ** -(k + 1)

    want = over_leaving(lambda p: (1 - p) ** x * given_p(p), a, b) / (here + left)
    assert expected_purchases(shop, x, t_x, T, weeks) == pytest.approx(want, rel=1e-6)


@pytest.mark.parametrize("m,x", [(5.0, 1), (40.0, 3), (400.0, 8)])
def test_gamma_gamma_matches_integration(m, x):
    p, q, g = 4.0, 5.0, 15.0
    # x purchases with mean m: m ~ Gamma(shape p*x, rate nu*x), and each customer's nu ~ Gamma(q, g)
    joint = lambda nu: gamma_density(m, p * x, nu * x) * gamma_density(nu, q, g)                     # noqa: E731
    total = positive_integral(joint)
    assert gg_loglik(np.log([p, q, g]), np.array([m]), np.array([x]))[0] == pytest.approx(np.log(total), abs=1e-6)
    mean_next = positive_integral(lambda nu: p / nu * joint(nu)) / total
    assert expected_value((p, q, g), [m], [x])[0] == pytest.approx(mean_next, rel=1e-6)


def test_longest_common_subsequence_matches_brute_force():
    rng = np.random.default_rng(0)

    def is_subsequence(part, whole):
        it = iter(whole)
        return all(word in it for word in part)

    for _ in range(300):
        a = [str(v) for v in rng.integers(0, 4, rng.integers(0, 8))]
        b = [str(v) for v in rng.integers(0, 4, rng.integers(0, 8))]
        best = max(n for n in range(len(a) + 1) for c in itertools.combinations(a, n) if is_subsequence(c, b))
        assert lcs_len(a, b) == best
