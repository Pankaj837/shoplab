"""SageMaker "script mode" training for the churn model.

SageMaker gives the data folders and the output folder in environment variables, so the same file runs on a laptop:
  SM_CHANNEL_TRAIN=... SM_CHANNEL_VALIDATION=... SM_MODEL_DIR=... python train.py
Uses only libraries that are in the scikit-learn container. NOT YET RUN ON SAGEMAKER.
"""
import argparse
import json
import os
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

NOT_FEATURES = ["customer_id", "cutoff", "future_orders", "future_spend", "churned", "will_return"]   # ids and the future


def read(folder: str) -> pd.DataFrame:
    return pd.concat([pd.read_parquet(f) for f in sorted(Path(folder).glob("*.parquet"))], ignore_index=True)


def train(train_dir, validation_dir, model_dir, learning_rate=0.03, max_iter=300, max_depth=4) -> dict:
    tr, va = read(train_dir), read(validation_dir)
    features = [c for c in tr.columns if c not in NOT_FEATURES]
    model = HistGradientBoostingClassifier(learning_rate=learning_rate, max_iter=max_iter, max_depth=max_depth,
                                           random_state=0).fit(tr[features], tr["churned"])
    auc = float(roc_auc_score(va["churned"], model.predict_proba(va[features])[:, 1]))
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "features": features}, Path(model_dir) / "model.joblib")
    metrics = {"validation_auc": auc, "train_rows": len(tr), "validation_rows": len(va), "features": len(features)}
    (Path(model_dir) / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    print(f"validation:auc={auc:.4f}")               # SageMaker can read this line as a metric
    return metrics


def model_fn(model_dir):
    """Used by the SageMaker endpoint to load the model."""
    return joblib.load(Path(model_dir) / "model.joblib")


def predict_fn(data, bundle):
    return bundle["model"].predict_proba(pd.DataFrame(data, columns=bundle["features"]))[:, 1]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--learning-rate", type=float, default=0.03)
    ap.add_argument("--max-iter", type=int, default=300)
    ap.add_argument("--max-depth", type=int, default=4)
    a = ap.parse_args()
    train(os.environ["SM_CHANNEL_TRAIN"], os.environ["SM_CHANNEL_VALIDATION"], os.environ["SM_MODEL_DIR"],
          a.learning_rate, a.max_iter, a.max_depth)
