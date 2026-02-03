from __future__ import annotations

import argparse
import os
import yaml
import joblib
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from src.features.build import build_features


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main(config_path: str) -> None:
    cfg = load_config(config_path)

    os.makedirs("artifacts", exist_ok=True)

    train_df = pd.read_csv(cfg["paths"]["train"])
    test_df = pd.read_csv(cfg["paths"]["test"])

    X_train, y_train, X_test, y_test = build_features(
        train_df, test_df,
        target_col=cfg["ml"]["target_col"],
        num_cols=cfg["features"]["num_cols"],
        cat_cols=cfg["features"]["cat_cols"],
    )

    # Baseline: predict the most frequent class
    baseline = DummyClassifier(strategy="most_frequent")
    baseline.fit(X_train, y_train)

    # Model
    model = LogisticRegression(max_iter=200)
    model.fit(X_train, y_train)

    # Save bundle (super important for inference later)
    bundle = {
        "model": model,
        "baseline": baseline,
        "feature_columns": list(X_train.columns),
    }
    joblib.dump(bundle, "artifacts/model.joblib")

    print("[OK] Trained baseline + model")
    print(f"[OK] Saved artifacts/model.joblib with {X_train.shape[1]} features")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    main(args.config)
