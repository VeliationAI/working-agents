"""Pull top public Santa 2026 notebooks, datasets, and extra metadata."""
from __future__ import annotations

import json
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
REFS = ROOT / "refs"
COMP = "santa-2026"

KERNELS = [
    "ozertuu/santa-2026-open-frontier-lb-124-191",
    "goodpjw2008/santa-2026-deep-rebuild-annealing-lb-124-308",
    "goodpjw2008/santa-2026-triwalk-live-annealing-lb-125-012",
    "ozertuu/santa-2026-sota-portfolio-lb-124-529",
    "kindasomethin/santa-2026-exact-portfolio-frontier-124906",
    "leoprovorov/cut-regrow-value-set-search-santa-2026",
    "dennis6886/santa-2026-public-program-portfolio",
    "alexchilton/rudolph-the-red-nosed-register-allocator",
    "evgendvorkin/santa-2026-inside-the-elf-s-calculator",
    "asteriospanoras/santa-2026-best-public-score-dataset-fails",
    "sidhaarthshree/getting-started",
    "makiomiki/santa-2026-from-first-submission",
    "anindyo237/santa-2026-submission-baseline",
    "dennis6886/santa-2026-132391-step-public-baseline",
]


def obj_dict(obj):
    d = {}
    for a in dir(obj):
        if a.startswith("_"):
            continue
        try:
            v = getattr(obj, a)
        except Exception:
            continue
        if callable(v):
            continue
        d[a] = str(v)
    return d


def main():
    api = KaggleApi()
    api.authenticate()
    REFS.mkdir(parents=True, exist_ok=True)

    print("=== MORE KERNELS hotness/date ===")
    for sort in ("hotness", "dateRun", "voteCount"):
        print(f"\n-- sort {sort} --")
        try:
            ks = api.kernels_list(competition=COMP, sort_by=sort, page_size=15)
            for k in ks:
                print(
                    f"  {getattr(k, 'ref', k)} | votes={getattr(k, 'total_votes', None)} | "
                    f"last={getattr(k, 'last_run_time', None)} | {getattr(k, 'title', None)}"
                )
        except Exception as e:
            print("  err", e)

    print("\n=== DATASETS SEARCH ===")
    try:
        ds = api.dataset_list(search="santa 2026", page_size=20)
        for d in ds:
            print(
                f"  {getattr(d, 'ref', d)} | title={getattr(d, 'title', None)} | "
                f"size={getattr(d, 'total_bytes', None)} | votes={getattr(d, 'vote_count', getattr(d, 'usability_rating', None))}"
            )
            print("   ", {k: v for k, v in obj_dict(d).items() if k in ("ref", "title", "subtitle", "creator_name", "last_updated", "download_count", "vote_count", "total_bytes")})
    except Exception as e:
        print("dataset_list err", type(e).__name__, e)

    try:
        ds = api.dataset_list(search="santa-2026", page_size=20)
        print("\n-- search santa-2026 --")
        for d in ds:
            print(f"  {getattr(d, 'ref', d)} | {getattr(d, 'title', None)}")
    except Exception as e:
        print("dataset_list2 err", e)

    print("\n=== PULL KERNELS ===")
    for ref in KERNELS:
        slug = ref.split("/")[-1]
        dest = REFS / slug
        dest.mkdir(parents=True, exist_ok=True)
        print(f"\nPULL {ref} -> {dest}")
        try:
            api.kernels_pull(ref, path=str(dest), metadata=True, quiet=False)
            for p in sorted(dest.iterdir()):
                print("  ", p.name, p.stat().st_size)
            meta = dest / "kernel-metadata.json"
            if meta.exists():
                print("  META", meta.read_text(encoding="utf-8")[:2000])
        except Exception as e:
            print("  PULL_ERR", type(e).__name__, e)

    print("\n=== KERNEL OUTPUT for newest frontier notebooks ===")
    out_root = ROOT / "tmp_lb" / "kernel_outputs"
    for ref in (
        "ozertuu/santa-2026-open-frontier-lb-124-191",
        "goodpjw2008/santa-2026-deep-rebuild-annealing-lb-124-308",
        "leoprovorov/cut-regrow-value-set-search-santa-2026",
        "dennis6886/santa-2026-public-program-portfolio",
        "alexchilton/rudolph-the-red-nosed-register-allocator",
    ):
        dest = out_root / ref.replace("/", "__")
        dest.mkdir(parents=True, exist_ok=True)
        print(f"\nOUTPUT {ref}")
        try:
            api.kernels_output(ref, path=str(dest), quiet=False)
            for p in sorted(dest.rglob("*")):
                if p.is_file():
                    print("  ", p.relative_to(dest), p.stat().st_size)
        except Exception as e:
            print("  OUT_ERR", type(e).__name__, e)


if __name__ == "__main__":
    main()
