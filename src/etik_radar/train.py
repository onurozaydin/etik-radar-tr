"""Train EtikRadar and write reproducible artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .dataset import generate_records, write_csv
from .model import EtikRadarModel


def main() -> None:
    parser = argparse.ArgumentParser(description="EtikRadar TR modelini eğitir.")
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--dataset", type=Path, default=Path("data/seed_dataset.csv"))
    parser.add_argument("--threshold", type=float, default=None, help="Boş bırakılırsa validation setinde seçilir.")
    args = parser.parse_args()

    write_csv(args.dataset)
    model = EtikRadarModel(threshold=args.threshold)
    metrics = model.train(generate_records())
    model.save(args.output / "model.joblib")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
