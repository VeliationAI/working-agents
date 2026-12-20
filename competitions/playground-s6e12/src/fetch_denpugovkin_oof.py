"""Try to fetch denpugovkin OOF parquet if the kernel published it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "nb_out_d20" / "attrition-when-does-a-negative-weight-help"
REF = "denpugovkin/attrition-when-does-a-negative-weight-help"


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
    DEST.mkdir(parents=True, exist_ok=True)

    # Some Kaggle API versions paginate kernel files.
    for page_token in [None, ""]:
        kwargs = {"page_size": 100}
        if page_token is not None:
            try:
                files = api.kernels_list_files(REF, page_token=page_token, **kwargs)
            except TypeError:
                files = api.kernels_list_files(REF)
        else:
            try:
                files = api.kernels_list_files(REF, page_size=100)
            except TypeError:
                files = api.kernels_list_files(REF)
        items = _unwrap(files, "files", "items")
        print("n_files", len(items), "next", getattr(files, "next_page_token", None) or getattr(files, "nextPageToken", None))
        for f in items:
            print(" ", getattr(f, "name", None) or getattr(f, "fileName", None))

    # Pull source notebook for method notes
    src = DEST / "_src"
    src.mkdir(parents=True, exist_ok=True)
    try:
        api.kernels_pull(REF, path=str(src), metadata=True)
        print("pulled source", [p.name for p in src.iterdir()])
    except Exception as e:
        print("pull failed", repr(e))

    # Re-download outputs in case parquet was omitted
    try:
        api.kernels_output(REF, path=str(DEST), quiet=False)
    except Exception as e:
        print("output failed", repr(e))
    print("local files:")
    for p in sorted(DEST.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(DEST)} {p.stat().st_size}")


if __name__ == "__main__":
    main()
