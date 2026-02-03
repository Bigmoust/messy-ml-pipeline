from __future__ import annotations

import argparse
import subprocess
import sys


def run(cmd: list[str]) -> None:
    print("[RUN]", " ".join(cmd))
    completed = subprocess.run(cmd)
    if completed.returncode != 0:
        raise SystemExit(f"[ERROR] Command failed with code {completed.returncode}: {' '.join(cmd)}")


def main(config_path: str) -> None:
    py = sys.executable  # IMPORTANT: use the venv python, not "python"

    # Drift check: code 0 => no retrain, code 1 => retrain, other => error
    print("[STEP] drift check")
    drift = subprocess.run([py, "-m", "src.monitor.drift", "--config", config_path])

    if drift.returncode == 0:
        print("[OK] No retrain needed (drift below thresholds).")
        return
    if drift.returncode != 1:
        raise SystemExit(f"[ERROR] Drift step failed with code {drift.returncode}")

    print("[WARN] Drift detected => retraining model...")

    print("[STEP] validate")
    run([py, "-m", "src.data.validate", "--config", config_path, "--split", "train"])
    run([py, "-m", "src.data.validate", "--config", config_path, "--split", "test"])

    print("[STEP] train")
    run([py, "-m", "src.models.train", "--config", config_path])

    print("[STEP] evaluate")
    run([py, "-m", "src.models.evaluate", "--config", config_path])

    print("[OK] Retrain complete.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    main(args.config)
