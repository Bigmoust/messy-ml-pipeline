from __future__ import annotations

import argparse
import json
import yaml
import pandas as pd
import numpy as np


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """
    Population Stability Index for one numeric feature.
    - Build bins from expected distribution (quantiles)
    - Compare expected vs actual proportions in bins
    """
    expected = expected[~np.isnan(expected)]
    actual = actual[~np.isnan(actual)]

    if len(expected) < 30 or len(actual) < 30:
        return 0.0

    qs = np.linspace(0, 1, bins + 1)
    cutpoints = np.quantile(expected, qs)
    cutpoints = np.unique(cutpoints)
    if len(cutpoints) < 3:
        return 0.0

    exp_counts, _ = np.histogram(expected, bins=cutpoints)
    act_counts, _ = np.histogram(actual, bins=cutpoints)

    exp_perc = exp_counts / max(exp_counts.sum(), 1)
    act_perc = act_counts / max(act_counts.sum(), 1)

    eps = 1e-6
    exp_perc = np.clip(exp_perc, eps, 1)
    act_perc = np.clip(act_perc, eps, 1)

    return float(np.sum((act_perc - exp_perc) * np.log(act_perc / exp_perc)))


def main(config_path: str) -> int:
    cfg = load_config(config_path)

    ref = pd.read_csv(cfg["paths"]["reference"])
    cur = pd.read_csv(cfg["paths"]["current"])

    # Monitor a few numeric columns (simple, enough for portfolio)
    monitored = cfg["monitoring"].get("drift_cols", ["age", "fare", "sibsp", "parch", "pclass"])

    report = {
        "features": {},
        "thresholds": cfg["monitoring"],
        "decision": {},
    }

    over = 0
    for col in monitored:
        if col not in ref.columns or col not in cur.columns:
            continue
        ref_col = pd.to_numeric(ref[col], errors="coerce").to_numpy()
        cur_col = pd.to_numeric(cur[col], errors="coerce").to_numpy()

        val = psi(ref_col, cur_col)
        report["features"][col] = {"psi": val}

        if val > cfg["monitoring"]["psi_threshold"]:
            over += 1

    trigger = over >= cfg["monitoring"]["min_features_over_threshold"]
    report["decision"] = {
        "features_over_threshold": over,
        "retrain_triggered": trigger,
    }

    out_path = cfg["artifacts"]["drift_report"]
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("[OK] Wrote drift report:", out_path)
    print(json.dumps(report["decision"], indent=2))

    # return code used by retrain pipeline
    return 1 if trigger else 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    raise SystemExit(main(args.config))
