"""Find public notes on amanatar v20_pure construction."""

from __future__ import annotations

from typing import Any

from kaggle.api.kaggle_api_extended import KaggleApi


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
    print("--- amanatar kernels ---")
    try:
        ks = api.kernels_list(user="amanatar", page_size=20)
        for k in _unwrap(ks, "kernels", "items"):
            print(getattr(k, "ref", None), getattr(k, "title", None), getattr(k, "last_run_time", None))
    except Exception as e:
        print("user kernels", repr(e))

    print("--- competition kernels search ---")
    for sort_by in ["dateRun", "voteCount"]:
        ks = api.kernels_list(competition="playground-series-s6e12", search="amanatar", sort_by=sort_by, page_size=20)
        items = _unwrap(ks, "kernels", "items")
        print(sort_by, len(items))
        for k in items:
            print(" ", getattr(k, "ref", None), getattr(k, "title", None))

    print("--- dataset metadata ---")
    try:
        ds = api.dataset_list(search="amanatar s6e12", page=1)
        for d in _unwrap(ds, "datasets", "items")[:10]:
            print(getattr(d, "ref", None), getattr(d, "title", None), getattr(d, "last_updated", None) or getattr(d, "lastUpdated", None))
    except Exception as e:
        print("dataset list", repr(e))


if __name__ == "__main__":
    main()
