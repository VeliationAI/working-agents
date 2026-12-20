"""Inspect new public kernels/datasets and 0.83925 artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "models" / "recon_d20_files.json"

REFS = [
    "goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83925",
    "katsudonchan/road-to-19th-0-83925-s6e12-public-lab",
    "denpugovkin/attrition-when-does-a-negative-weight-help",
    "superduperspacezebra/s6e12-two-world-curvature-fusion-lb-0-83921",
    "mzishran/employee-attrition-adaptive-gentf-rank-blend",
    "dennis6886/s6e12-attrition-oof-ensemble-lab",
    "foodwood/s6e12-verified-reproduction-ledger-0-83908",
    "daoviet/s6e12-journey-to-top-20",
    "mathsonchain/s6e12-attrition-what-worked-what-didn-t",
    "baseershah/s6e12-lgbm-3leaf-dgp-cv-0-83704",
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
    payload: dict[str, Any] = {}

    for ref in REFS:
        print(f"\n=== {ref} ===")
        try:
            files = api.kernels_list_files(ref)
            items = _unwrap(files, "files", "items")
            names = []
            for f in items:
                name = getattr(f, "name", None) or getattr(f, "fileName", None) or str(f)
                size = getattr(f, "size", None) or getattr(f, "totalBytes", None)
                names.append({"name": str(name), "size": size})
                print(f"  {name}  {size}")
            payload[ref] = names
        except Exception as e:
            print("  ERR", repr(e))
            payload[ref] = {"error": repr(e)}

    print("\n=== datasets ===")
    for ds in [
        "amanatar/s6e12-5fold-canonical-oof-bank",
        "goodpjw2008/s6e12-attrition-series-artifacts",
        "noir1112/s6e12-attrition-oof-and-test-prediction-bank",
        "dariushafshar/s6e12-oof-super-bank",
    ]:
        try:
            files = api.dataset_list_files(ds)
            items = _unwrap(files, "files", "datasetFiles", "items")
            print(f"\n{ds}: {len(items)} files")
            names = []
            for f in items[:40]:
                name = getattr(f, "name", None) or getattr(f, "ref", None) or str(f)
                size = getattr(f, "total_bytes", None) or getattr(f, "totalBytes", None) or getattr(f, "size", None)
                names.append({"name": str(name), "size": size})
                print(f"  {name}  {size}")
            if len(items) > 40:
                print(f"  ... {len(items) - 40} more")
            payload[ds] = {"n": len(items), "files": names}
        except Exception as e:
            print(ds, "ERR", repr(e))
            payload[ds] = {"error": repr(e)}

    # Full generator discussion
    try:
        mres = api.competition_list_topic_messages("playground-series-s6e12", 764069)
        items = _unwrap(mres, "messages", "comments", "items")
        print(f"\n=== TOPIC 764069 full n={len(items)} ===")
        msgs = []
        for m in items:
            d = {}
            for k in dir(m):
                if k.startswith("_"):
                    continue
                try:
                    v = getattr(m, k)
                except Exception:
                    continue
                if callable(v):
                    continue
                d[k] = str(v) if not isinstance(v, (int, float, bool, type(None), str)) else v
            body = d.get("content") or d.get("message") or d.get("raw_markdown") or ""
            print("\n---")
            print(str(body)[:4000])
            msgs.append(d)
        payload["topic_764069"] = msgs
    except Exception as e:
        print("topic 764069", repr(e))

    OUT.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")


if __name__ == "__main__":
    main()
