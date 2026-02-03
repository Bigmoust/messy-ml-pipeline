from __future__ import annotations

import argparse
import yaml
import joblib
import pandas as pd

from src.features.build import build_features


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def predict_proba_if_available(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        # scale not probability but still a score
        return model.decision_function(X)
    return None


def main(config_path: str, input_path: str) -> None:
    cfg = load_config(config_path)

    # Load model bundle
    bundle = joblib.load("artifacts/model.joblib")
    model = bundle["model"]
    cols = bundle["feature_columns"]

    # Load input
    df_in = pd.read_csv(input_path)

    # If input has the label column, we can reuse the same feature pipeline by pairing with itself.
    # We'll drop the label afterward.
    if "survived" in df_in.columns:
        train_df = df_in.copy()
        test_df = df_in.copy()
        X_train, y_train, X_test, y_test = build_features(
            train_df,
            test_df,
            target_col=cfg["ml"]["target_col"],
            num_cols=cfg["features"]["num_cols"],
            cat_cols=cfg["features"]["cat_cols"],
        )

        X = X_test
        original = df_in.drop(columns=["survived"]).copy()
    else:
        # If no label, we still need a dummy "train" to build dummies consistently.
        # We'll use the same df twice (safe for this demo).
        train_df = df_in.copy()
        train_df["survived"] = 0
        test_df = df_in.copy()
        test_df["survived"] = 0
        X_train, y_train, X_test, y_test = build_features(train_df, test_df)
        X = X_test
        original = df_in.copy()

    # Align columns
    X = X.reindex(columns=cols, fill_value=0.0)

    # Predict
    pred = model.predict(X)
    proba = predict_proba_if_available(model, X)

    out = original.copy()
    out["prediction"] = pred
    if proba is not None:
        out["score"] = proba

    out_path = cfg["artifacts"]["predictions"]
    out.to_csv(out_path, index=False)

    print(f"[OK] Wrote predictions: {out_path}")
    print(out.head(5).to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--input", required=True)
    args = parser.parse_args()
    main(args.config, args.input)
