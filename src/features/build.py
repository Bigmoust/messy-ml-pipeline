from __future__ import annotations

import pandas as pd


def split_xy(df: pd.DataFrame, target_col: str):
    y = df[target_col]
    X = df.drop(columns=[target_col])
    return X, y


def build_features(train_df: pd.DataFrame, test_df: pd.DataFrame, *, target_col: str, num_cols: list[str], cat_cols: list[str]):
    """
    Returns X_train_fe, y_train, X_test_fe, y_test
    - handles missing (median/mode)
    - one-hot encodes categorical
    - ensures same columns for train/test
    """
    X_train, y_train = split_xy(train_df, target_col)
    X_test, y_test = split_xy(test_df, target_col)

    X_train = X_train.copy()
    X_test = X_test.copy()

    # Numeric: median imputation
    for col in num_cols:
        if col in X_train.columns:
            med = pd.to_numeric(X_train[col], errors="coerce").median()
            X_train[col] = pd.to_numeric(X_train[col], errors="coerce").fillna(med)
            X_test[col] = pd.to_numeric(X_test[col], errors="coerce").fillna(med)

    # Categorical: mode imputation
    for col in cat_cols:
        if col in X_train.columns:
            mode = X_train[col].dropna().mode()
            fill = mode.iloc[0] if len(mode) else "unknown"
            X_train[col] = X_train[col].fillna(fill)
            X_test[col] = X_test[col].fillna(fill)

    # One-hot encode consistently
    all_X = pd.concat([X_train, X_test], axis=0)
    all_X = pd.get_dummies(all_X, columns=[c for c in cat_cols if c in all_X.columns], drop_first=True)

    X_train_fe = all_X.iloc[: len(X_train)].copy()
    X_test_fe = all_X.iloc[len(X_train) :].copy()

    return X_train_fe, y_train, X_test_fe, y_test
