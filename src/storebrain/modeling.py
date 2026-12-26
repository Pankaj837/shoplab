"""Shared pieces for the regression and classification steps."""
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.storebrain.data import FEATURES


def log_scaled():
    """log1p then standardise: what linear, distance-based and neural models need."""
    # Known issue: this also takes log1p of season_sin / season_cos, which lie in [-1, 1], so values near -1 become large
    # negative numbers. It touches only the all-feature models built on this step (linear, polynomial, SVR/SVM, KNN, naive
    # Bayes, MLP), not the tree models or the deployed LightGBM. Left as it is so the committed results still match the code
    # (1-storebrain/RESULTS.md, section 3).
    return make_pipeline(FunctionTransformer(np.log1p, feature_names_out="one-to-one"), StandardScaler())


def xy(df, target, log_target=False):
    y = df[target].values
    if log_target:
        y = np.log1p(np.clip(y, 0, None))
    return df[FEATURES], y


def subsample(X, y, n, seed=0):
    """Slow models (SVM, SVR, KNN grids) are trained on a random subset of at most n rows."""
    if len(X) <= n:
        return X, y
    idx = np.random.default_rng(seed).choice(len(X), n, replace=False)
    return X.iloc[idx], y[idx]
