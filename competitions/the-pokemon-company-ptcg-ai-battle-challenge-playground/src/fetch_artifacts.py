"""Download public kernel outputs and the public baseline dataset."""
from __future__ import annotations

from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "refs" / "outputs"
DATA = ROOT / "data"

KERNELS = [
    "matterhorn3838/pokemon-challenge-updated-dsubmission-1175-2-lb",
    "matterhorn3838/pokemon-challenge-ultra-900",
    "busyaprime/lb-1074-1-same-agent-as-public-1-better-deck",
    "busyaprime/ptcg-bo3-agent-one-line-seat-fix-lb-1132-4",
    "yinghualengyue/ptcg-strong-agent-build",
    "pablodiegoo/ptcg-ai-battle-playground-starter-notebook",
    "mansiaggarwal88/ptcg-ladder-to-arena-which-top-deck-wins-lb-928",
    "dennis6886/ptcg-action-and-deck-lab",
    "ryuenk/ptcg-lb-1053-agent-ladder-eda-win-prob-model",
    "cristobaltudela/ptcg-ai-battle-playground-new-cards-900",
]


def list_files(root: Path) -> None:
    files = [p for p in root.rglob("*") if p.is_file()]
    print(f"  n_files={len(files)}")
    for p in sorted(files)[:40]:
        print(f"   {p.relative_to(root)} {p.stat().st_size}")
    if len(files) > 40:
        print(f"   ... {len(files) - 40} more")


def main() -> None:
    api = KaggleApi()
    api.authenticate()
    OUT.mkdir(parents=True, exist_ok=True)

    print("=== DATASET cristobaltudela/ptcg-playground-public-baseline ===")
    dest = DATA / "public_baseline"
    dest.mkdir(parents=True, exist_ok=True)
    try:
        api.dataset_download_files(
            "cristobaltudela/ptcg-playground-public-baseline",
            path=str(dest),
            unzip=True,
            quiet=False,
        )
        list_files(dest)
    except Exception as e:
        print("BASELINE_ERR", type(e).__name__, e)

    print("\n=== KERNEL OUTPUTS ===")
    for ref in KERNELS:
        dest = OUT / ref.replace("/", "__")
        dest.mkdir(parents=True, exist_ok=True)
        print(f"\n-- {ref} --")
        try:
            api.kernels_output(ref, path=str(dest), force=False, quiet=False)
            list_files(dest)
        except Exception as e:
            print("  OUTPUT_ERR", type(e).__name__, e)

    print("\n=== DATASET SEARCH playground episodes ===")
    try:
        ds = api.dataset_list(search="ptcg-ai-battle-challenge-playground-episodes", page=1)
        items = getattr(ds, "datasets", None) or getattr(ds, "items", None) or ds
        for d in list(items)[:20]:
            print(f"  {getattr(d, 'ref', d)} | {getattr(d, 'title', '?')}")
    except Exception as e:
        print("EP_ERR", type(e).__name__, e)


if __name__ == "__main__":
    main()
