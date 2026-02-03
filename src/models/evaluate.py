from __future__ import annotations

import argparse
import json
import yaml
import joblib
import pandas as pd

from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from src.features.build import build_features


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def predict_proba_or_score(model, X):
    """Return a continuous score for AUC (probability if available)."""
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    # fallback: not ideal, but keeps it robust
    return model.predict(X)


def main(config_path: str) -> None:
    cfg = load_config(config_path)

    train_df = pd.read_csv(cfg["paths"]["train"])
    test_df = pd.read_csv(cfg["paths"]["test"])

    X_train, y_train, X_test, y_test = build_features(
        train_df, test_df,
        target_col=cfg["ml"]["target_col"],
        num_cols=cfg["features"]["num_cols"],
        cat_cols=cfg["features"]["cat_cols"],
    )

    bundle = joblib.load("artifacts/model.joblib")
    model = bundle["model"]
    baseline = bundle["baseline"]
    cols = bundle["feature_columns"]

    # Align columns (safety)
    X_test = X_test.reindex(columns=cols, fill_value=0.0)

    # Model metrics
    y_pred = model.predict(X_test)
    y_score = predict_proba_or_score(model, X_test)

    model_metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "f1": float(f1_score(y_test, y_pred)),
        "auc": float(roc_auc_score(y_test, y_score)),
    }

    # Baseline metrics
    base_pred = baseline.predict(X_test)
    baseline_metrics = {
        "accuracy": float(accuracy_score(y_test, base_pred)),
        "f1": float(f1_score(y_test, base_pred)),
    }

    metrics = {"model": model_metrics, "baseline": baseline_metrics}

    out_path = cfg.get("artifacts", {}).get("metrics", "artifacts/metrics.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print("[OK] Wrote metrics:", out_path)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    main(args.config)
