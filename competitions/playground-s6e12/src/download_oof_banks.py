"""Download public OOF/test prediction banks for stacking."""

from __future__ import annotations

from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "oof_banks"

DATASETS = [
    "noir1112/s6e12-attrition-oof-and-test-prediction-bank",
    "georgymamarin/s6e12-oof-test-predictions-16-models-one-split",
]


def main() -> None:
    api = KaggleApi()
    api.authenticate()
    OUT.mkdir(parents=True, exist_ok=True)
    for ds in DATASETS:
        dest = OUT / ds.split("/")[-1]
        print("dl", ds, "->", dest, flush=True)
        try:
            api.dataset_download_files(ds, path=str(dest), unzip=True)
            print("ok", ds, flush=True)
        except Exception as e:
            print("fail", ds, type(e).__name__, e, flush=True)


if __name__ == "__main__":
    main()
