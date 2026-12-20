"""Download new OOF-bearing public artifacts for residual analysis."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "data" / "nb_out_d20"
DS = ROOT / "data" / "oof_banks_d20"
NB.mkdir(parents=True, exist_ok=True)
DS.mkdir(parents=True, exist_ok=True)

KERNELS = [
    "denpugovkin/attrition-when-does-a-negative-weight-help",
    "baseershah/s6e12-lgbm-3leaf-dgp-cv-0-83704",
    "katsudonchan/road-to-19th-0-83925-s6e12-public-lab",
    "goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83925",
]
DATASETS = [
    "amanatar/s6e12-5fold-canonical-oof-bank",
]


def _unwrap(obj: Any, *attrs: str) -> list[Any]:
    if obj is None:
        return []
    if isinstance(obj, list):
        return obj
    for a in attrs:
        v = getattr(obj, a, None)
        if v is not None:
            return list(v)
    return list(obj) if hasattr(obj, "__iter__") and not isinstance(obj, (str, bytes, dict)) else []


def main() -> None:
    api = KaggleApi()
    api.authenticate()

    ref = "denpugovkin/attrition-when-does-a-negative-weight-help"
    files = api.kernels_list_files(ref)
    items = _unwrap(files, "files", "items")
    print(f"{ref} n_files={len(items)}")
    for f in items:
        print(" ", getattr(f, "name", None) or getattr(f, "fileName", None), getattr(f, "size", None))

    for ref in KERNELS:
        slug = ref.split("/")[-1]
        dest = NB / slug
        dest.mkdir(parents=True, exist_ok=True)
        print(f"Downloading kernel {ref} -> {dest}")
        api.kernels_output(ref, path=str(dest), quiet=False)
        print("  files:", [p.name for p in dest.iterdir()])

    for ref in DATASETS:
        slug = ref.split("/")[-1]
        dest = DS / slug
        dest.mkdir(parents=True, exist_ok=True)
        print(f"Downloading dataset {ref} -> {dest}")
        api.dataset_download_files(ref, path=str(dest), unzip=True, quiet=False)
        print("  files:", [p.name for p in dest.rglob("*") if p.is_file()][:40])


if __name__ == "__main__":
    main()
