"""List output files of top new kernels and inspect KaggleApi topic methods."""

from __future__ import annotations

import json
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]

CANDIDATES = [
    "goodpjw2008/s6e12-part-4-265-oof-gentf-bag-lb-0-83918",
    "mikeyu2026/s6e12-beyond-the-three-way-tie-lb-0-83918",
    "katsudonchan/road-to-20th-0-83918-s6e12-public-lab",
    "mzishran/employee-attrition-rounding-robust-rank-blend",
    "denpugovkin/attrition-one-gentf-update-on-two-rankings",
    "denpugovkin/attrition-can-catboost-confirm-a-glm-shift",
    "realvisheshbhardawaj/s6e12-0-83914-rank-blend-explained",
    "kalidenaiarys/s6e12-nina-part-4-rank-blend-0-83913",
    "nina2025/ps-s6e12-blend-3",
    "omralinovtllama/s6e12-in-ranks-we-trust-lb-0-83913",
    "superduperspacezebra/s6e12-curvature-same-pipeline-lb-0-83913",
    "omralinovtllama/s6e12-ranking-curvature",
    "yummyummy/road-to-28th-0-83911-s6e12-public-lab",
    "dennis6886/s6e12-attrition-oof-ensemble-lab",
    "cosmorin/how-to-reach-0-83908-in-s6e12-ensemble-lab-x-neon",
    "sameershaikh27/employee-attrition-blend-anatomy",
    "superduperspacezebra/s6e12-giraffe-v4-1m-hybgen-lb-0-83907",
]


def _unwrap(obj, *attrs):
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

    print("Topic/discussion methods:", [m for m in dir(api) if any(w in m.lower() for w in ("topic", "discuss", "forum", "comment"))])

    # Check kernels_list_files
    summary = {}
    for ref in CANDIDATES:
        try:
            res = api.kernels_list_files(ref)
            files = _unwrap(res, "files", "items")
            flist = []
            total_b = 0
            for f in files:
                name = str(getattr(f, "name", "") or getattr(f, "fileName", "") or f)
                sz = int(getattr(f, "total_bytes", None) or getattr(f, "totalBytes", None) or getattr(f, "size", 0) or 0)
                total_b += sz
                flist.append({"name": name, "bytes": sz})
            summary[ref] = {"files": flist, "total_bytes": total_b}
            mb = total_b / (1024 * 1024)
            names_preview = ", ".join(f"{x['name']}({x['bytes']/1e6:.1f}M)" for x in flist[:6])
            extra = f" ...+{len(flist)-6}" if len(flist) > 6 else ""
            print(f"{mb:6.1f} MB | n={len(flist):2d} | {ref} | {names_preview}{extra}")
        except Exception as e:
            print(f"ERR | {ref} | {e!r}")
            summary[ref] = {"error": repr(e)}

    (ROOT / "models" / "recon_d19_files.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Check local super-bank & series-artifacts counts
    sb = ROOT / "data" / "oof_banks" / "s6e12-oof-super-bank"
    if sb.exists():
        n_files = sum(1 for _ in sb.rglob("*") if _.is_file())
        print(f"\nLocal s6e12-oof-super-bank files: {n_files}")
        for p in sorted(sb.iterdir()):
            if p.is_file() and p.suffix in (".md", ".json", ".csv", ".txt"):
                print(f"  {p.name} ({p.stat().st_size} bytes)")
    sa = ROOT / "data" / "oof_banks" / "s6e12-attrition-series-artifacts"
    if sa.exists():
        n_files = sum(1 for _ in sa.rglob("*") if _.is_file())
        print(f"Local s6e12-attrition-series-artifacts files: {n_files}")


if __name__ == "__main__":
    main()
