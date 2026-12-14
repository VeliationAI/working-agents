from __future__ import annotations

from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "oof_banks"

DATASETS = [
    "goodpjw2008/s6e12-attrition-series-artifacts",
    "dhananjayk2609/s6e12-attrition-own-members",
]

SEARCHES = [
    "s6e12 oof super-bank",
    "s6e12 giraffe oof",
    "s6e12 field-llr",
    "s6e12 starter assets",
]


def main() -> None:
    api = KaggleApi()
    api.authenticate()
    OUT.mkdir(parents=True, exist_ok=True)

    found = []
    for q in SEARCHES:
        try:
            for d in api.dataset_list(search=q, max_size=8):
                found.append(d.ref)
                print("found", d.ref, "|", d.title, flush=True)
        except Exception as e:
            print("search fail", q, e, flush=True)

    for ds in list(dict.fromkeys(DATASETS + found))[:12]:
        dest = OUT / ds.split("/")[-1]
        print("dl", ds, flush=True)
        try:
            api.dataset_download_files(ds, path=str(dest), unzip=True)
            print("ok", ds, flush=True)
        except Exception as e:
            print("fail", ds, type(e).__name__, e, flush=True)


if __name__ == "__main__":
    main()
