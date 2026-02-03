from __future__ import annotations

import argparse
import yaml
import pandas as pd
import pandera as pa
from pandera import Column, DataFrameSchema, Check


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def titanic_schema() -> DataFrameSchema:
    """
    This schema defines what "usable data" means.
    - types must be coherent
    - values must be in reasonable ranges
    - categories must be valid
    """
    return DataFrameSchema(
        {
            "survived": Column(int, Check.isin([0, 1])),
            "pclass": Column(int, Check.isin([1, 2, 3])),
            "sex": Column(str, Check.isin(["male", "female"]), nullable=True),
            "age": Column(float, Check.in_range(0, 100), nullable=True),
            "sibsp": Column(int, Check.in_range(0, 10)),
            "parch": Column(int, Check.in_range(0, 10)),
            # IMPORTANT: we cap realistic fares; messy ones (9999) should fail here
            "fare": Column(float, Check.in_range(0, 600), nullable=True),
            "embarked": Column(str, Check.isin(["s", "c", "q"]), nullable=True),
        },
        coerce=True,   # tries to coerce types (string -> float)
        strict=False,
    )


def normalize_strings(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "sex" in df.columns:
        df["sex"] = df["sex"].astype("string").str.lower()
        df["sex"] = df["sex"].replace({"<na>": None, "nan": None})
    if "embarked" in df.columns:
        df["embarked"] = df["embarked"].astype("string").str.lower()
        df["embarked"] = df["embarked"].replace({"<na>": None, "nan": None})
    return df

def clean_outliers(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Convert fare to numeric (handles strings), set invalid to NaN
    if "fare" in df.columns:
        df["fare"] = pd.to_numeric(df["fare"], errors="coerce")

        # Cap extreme outliers
        df["fare"] = df["fare"].clip(lower=0, upper=600)

        # Fill missing fare with median
        med = df["fare"].median()
        df["fare"] = df["fare"].fillna(med)

    # Age: keep as numeric and clamp to realistic bounds
    if "age" in df.columns:
        df["age"] = pd.to_numeric(df["age"], errors="coerce")
        df["age"] = df["age"].clip(lower=0, upper=100)

    return df

def validate_and_clean(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = normalize_strings(df)
    df = clean_outliers(df)

    # Validate - lazy=True => show all errors at once
    validated = titanic_schema().validate(df, lazy=True)

    return validated


def main(config_path: str, split: str) -> None:
    cfg = load_config(config_path)
    path = cfg["paths"][split]

    df = validate_and_clean(path)

    # overwrite with clean typed data
    df.to_csv(path, index=False)
    print(f"[OK] Validated & cleaned: {path} (rows={len(df)})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", choices=["raw", "train", "test", "reference", "current"], required=True)
    args = parser.parse_args()
    main(args.config, args.split)
