from __future__ import annotations

import argparse
import os
import yaml
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def make_messy(df: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """
    Inject realistic "messy data":
    - missing values
    - type noise (numbers stored as strings)
    - outliers
    """

    rng = np.random.RandomState(seed)

    df = df.copy()

    # 1) Missingness
    for col in ["age", "fare"]:
        if col in df.columns:
            mask = rng.rand(len(df)) < 0.05
            df.loc[mask, col] = None

    # 2) Type noise: make some fares strings
    if "fare" in df.columns:
        df["fare"] = df["fare"].astype("object")  # allow mixed types on purpose
        mask = rng.rand(len(df)) < 0.03
        df.loc[mask, "fare"] = df.loc[mask, "fare"].astype(str)

    # 3) Outliers
    if "fare" in df.columns:
        mask = rng.rand(len(df)) < 0.01
        df.loc[mask, "fare"] = 9999

    return df


def main(config_path: str) -> None:
    cfg = load_config(config_path)

    os.makedirs("data", exist_ok=True)
    os.makedirs("artifacts", exist_ok=True)

    # Fetch Titanic dataset from OpenML
    Xy = fetch_openml(name="titanic", version=1, as_frame=True)
    df = Xy.frame.copy()
    df.columns = [c.lower() for c in df.columns]

    # Target is survived (ensure int 0/1)
    df["survived"] = df["survived"].astype(int)

    # Keep a small, clean set of columns for the demo
    keep = ["survived", "pclass", "sex", "age", "sibsp", "parch", "fare", "embarked"]
    df = df[keep].copy()

    # Make it "messy" on purpose (for the project)
    df = make_messy(df, seed=cfg["data"]["random_state"])

    # Save raw
    df.to_csv(cfg["paths"]["raw"], index=False)

    # Split train/test
    train_df, test_df = train_test_split(
        df,
        test_size=cfg["data"]["test_size"],
        random_state=cfg["data"]["random_state"],
        stratify=df["survived"],
    )
    train_df.to_csv(cfg["paths"]["train"], index=False)
    test_df.to_csv(cfg["paths"]["test"], index=False)

    # Reference/current for drift monitoring
    reference = train_df.sample(frac=0.5, random_state=cfg["data"]["random_state"])
    current = test_df.sample(frac=0.5, random_state=cfg["data"]["random_state"])

    # Introduce a small drift: inflate fare distribution in "current"
    fare_num = pd.to_numeric(current["fare"], errors="coerce")
    current["fare"] = (fare_num * 1.15).where(fare_num.notna(), current["fare"])

    reference.to_csv(cfg["paths"]["reference"], index=False)
    current.to_csv(cfg["paths"]["current"], index=False)

    print("[OK] Wrote:")
    for k, p in cfg["paths"].items():
        print(f" - {k}: {p}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    main(args.config)
