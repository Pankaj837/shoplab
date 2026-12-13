"""Shared pieces for the regression and classification steps."""
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from src.storebrain.data import FEATURES


def log_scaled():
    """log1p then standardise: what linear, distance-based and neural models need."""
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
