"""Pull additional high-value public kernels and the live-meta dataset."""
from __future__ import annotations

from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
REFS = ROOT / "refs"
DATA = ROOT / "data"

KERNELS = [
    "busyaprime/ptcg-bo3-agent-one-line-seat-fix-lb-1132-4",
    "longnguyen3774/rule-based-agent-for-dhelmise",
    "avikdas567/neuro-symbolic-is-mcts-evolutionary-ptcg-agent",
    "dariushafshar/ptcg-board-5-of-the-top-10-are-2-weeks-old",
]


def main() -> None:
    api = KaggleApi()
    api.authenticate()
    for ref in KERNELS:
        dest = REFS / ref.replace("/", "__")
        dest.mkdir(parents=True, exist_ok=True)
        print("pull", ref)
        try:
            api.kernels_pull(ref, path=str(dest), metadata=True, quiet=False)
            print("  files", [p.name for p in dest.iterdir()])
        except Exception as e:
            print("  ERR", type(e).__name__, e)

    dest = DATA / "live_meta"
    dest.mkdir(parents=True, exist_ok=True)
    print("download dataset busyaprime/pokemon-tcg-ai-battle-live-meta")
    try:
        api.dataset_download_files(
            "busyaprime/pokemon-tcg-ai-battle-live-meta",
            path=str(dest),
            unzip=True,
            quiet=False,
        )
        for p in sorted(dest.rglob("*")):
            if p.is_file():
                print(" ", p.relative_to(dest), p.stat().st_size)
    except Exception as e:
        print("DS_ERR", type(e).__name__, e)

    dest2 = DATA / "calib_atlas"
    dest2.mkdir(parents=True, exist_ok=True)
    print("download dataset pablodiegoo/ptcg-playground-deck-and-bo3-calibration-atlas")
    try:
        api.dataset_download_files(
            "pablodiegoo/ptcg-playground-deck-and-bo3-calibration-atlas",
            path=str(dest2),
            unzip=True,
            quiet=False,
        )
        for p in sorted(dest2.rglob("*")):
            if p.is_file():
                print(" ", p.relative_to(dest2), p.stat().st_size)
    except Exception as e:
        print("DS2_ERR", type(e).__name__, e)


if __name__ == "__main__":
    main()
