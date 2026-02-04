from __future__ import annotations

import argparse
import yaml

from src.data.ingest import main as ingest_titanic
# from src.data.ingest_fepi import main as ingest_fepi  # uncomment once created


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main(config_path: str) -> None:
    cfg = load_config(config_path)
    name = cfg.get("data_source", {}).get("name", "titanic").lower()

    if name == "titanic":
        ingest_titanic(config_path)
        return

    if name == "fepi":
        # ingest_fepi(config_path)
        raise NotImplementedError("FEPI ingestion not implemented yet.")
    else:
        raise ValueError(f"Unknown data_source.name: {name}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    args = p.parse_args()
    main(args.config)
