from __future__ import annotations

import io
import json
import sys
import subprocess
from pathlib import Path

import pandas as pd
import yaml
import joblib
from fastapi import FastAPI, UploadFile, File, HTTPException

from src.features.build import build_features

APP_ROOT = Path(__file__).resolve().parents[2]  # project root
CONFIG_PATH = APP_ROOT / "configs" / "config.yaml"
ARTIFACTS = APP_ROOT / "artifacts"

app = FastAPI(title="Messy ML Pipeline API", version="1.0.0")


def load_config() -> dict:
    if not CONFIG_PATH.exists():
        raise RuntimeError(f"Config not found: {CONFIG_PATH}")
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_bundle():
    model_path = ARTIFACTS / "model.joblib"
    if not model_path.exists():
        raise RuntimeError("Model not found. Run training first (tasks.ps1 train/evaluate).")
    return joblib.load(model_path)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/metrics")
def get_metrics():
    cfg = load_config()
    metrics_path = Path(cfg["artifacts"]["metrics"])
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail="metrics.json not found. Run evaluate.")
    return json.loads(metrics_path.read_text(encoding="utf-8"))


@app.get("/drift")
def get_drift():
    cfg = load_config()
    drift_path = Path(cfg["artifacts"]["drift_report"])
    if not drift_path.exists():
        raise HTTPException(status_code=404, detail="drift_report.json not found. Run monitor.")
    return json.loads(drift_path.read_text(encoding="utf-8"))


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Upload a CSV.
    Returns predictions as JSON (first rows) + also writes artifacts/predictions.csv for reproducibility.
    """
    if not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a .csv file")

    cfg = load_config()
    target_col = cfg["ml"]["target_col"]
    num_cols = cfg["features"]["num_cols"]
    cat_cols = cfg["features"]["cat_cols"]

    content = await file.read()
    df_in = pd.read_csv(io.BytesIO(content))

    bundle = load_bundle()
    model = bundle["model"]
    cols = bundle["feature_columns"]

    # Build features using the same pipeline
    if target_col in df_in.columns:
        train_df = df_in.copy()
        test_df = df_in.copy()
        original = df_in.drop(columns=[target_col]).copy()
    else:
        train_df = df_in.copy()
        train_df[target_col] = 0
        test_df = df_in.copy()
        test_df[target_col] = 0
        original = df_in.copy()

    X_train, y_train, X_test, y_test = build_features(
        train_df,
        test_df,
        target_col=target_col,
        num_cols=num_cols,
        cat_cols=cat_cols,
    )

    X = X_test.reindex(columns=cols, fill_value=0.0)

    pred = model.predict(X)
    score = model.predict_proba(X)[:, 1] if hasattr(model, "predict_proba") else None

    out = original.copy()
    out["prediction"] = pred
    if score is not None:
        out["score"] = score

    # Save for reproducibility
    out_path = Path(cfg["artifacts"]["predictions"])
    out.to_csv(out_path, index=False)

    # Return a compact response
    return {
        "rows": len(out),
        "saved_to": str(out_path),
        "preview": out.head(25).to_dict(orient="records"),
    }


@app.post("/retrain")
def retrain():
    """
    Runs the existing retrain pipeline using the current venv python (sys.executable).
    """
    cfg = load_config()
    cmd = [sys.executable, "-m", "src.pipelines.retrain", "--config", str(CONFIG_PATH)]
    proc = subprocess.run(cmd, capture_output=True, text=True)

    return {
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }
@app.get("/")
def root():
    return {
        "message": "Messy ML Pipeline API",
        "routes": ["/health", "/metrics", "/drift", "/predict", "/retrain", "/docs"],
    }
