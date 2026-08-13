"""CLI inference for EtikRadar."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .model import EtikRadarModel


def main() -> None:
    parser = argparse.ArgumentParser(description="Türkçe metindeki dijital riskleri analiz eder.")
    parser.add_argument("--model", type=Path, default=Path("artifacts/model.joblib"))
    parser.add_argument("--text", required=True)
    args = parser.parse_args()
    model = EtikRadarModel.load(args.model)
    print(json.dumps(model.predict(args.text).to_dict(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

