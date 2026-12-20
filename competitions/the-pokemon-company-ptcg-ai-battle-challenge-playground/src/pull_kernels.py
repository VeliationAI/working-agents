"""Pull top public PTCG notebooks and list extra kernels/datasets."""
from __future__ import annotations

from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "the-pokemon-company-ptcg-ai-battle-challenge-playground"
ROOT = Path(__file__).resolve().parents[1]
REFS = ROOT / "refs"

KERNELS = [
    "matterhorn3838/pokemon-challenge-updated-dsubmission-1175-2-lb",
    "avazaku/ptcg-lb-1084-9-3-200-holdout-bo3",
    "busyaprime/lb-1074-1-same-agent-as-public-1-better-deck",
    "ryuenk/ptcg-lb-1053-agent-ladder-eda-win-prob-model",
    "matterhorn3838/pokemon-challenge-ultra-900",
    "pablodiegoo/ptcg-ai-battle-playground-starter-notebook",
    "motono0223/ptcg-tutorial-4-submission",
    "dennis6886/ptcg-action-and-deck-lab",
    "darrensheehan/ptcg-daily-meta-matchups-turn-order-top-decks",
    "mansiaggarwal88/ptcg-ladder-to-arena-which-top-deck-wins-lb-928",
    "yinghualengyue/ptcg-strong-agent-build",
    "dariushafshar/ptcg-bo3-gauntlet-your-agent-vs-6-public-bots",
]


def main() -> None:
    api = KaggleApi()
    api.authenticate()
    REFS.mkdir(parents=True, exist_ok=True)

    print("=== MORE KERNELS page 2 score/votes/date ===")
    for sort_by, page in (("scoreDescending", 2), ("voteCount", 2), ("dateRun", 1), ("hotness", 1)):
        print(f"-- {sort_by} page {page} --")
        try:
            ks = api.kernels_list(competition=COMP, sort_by=sort_by, page_size=20, page=page)
            for k in ks:
                print(
                    f"  {getattr(k, 'ref', k)} | {getattr(k, 'title', '?')} | "
                    f"votes={getattr(k, 'total_votes', None)} last={getattr(k, 'last_run_time', None)}"
                )
        except Exception as e:
            print("  ERR", type(e).__name__, e)

    print("\n=== SEARCH KERNELS ===")
    for search in ("1175", "1200", "LB 11", "submission", "agent"):
        print(f"-- search {search!r} --")
        try:
            ks = api.kernels_list(competition=COMP, search=search, page_size=10)
            for k in ks:
                print(f"  {getattr(k, 'ref', k)} | {getattr(k, 'title', '?')}")
        except Exception as e:
            print("  ERR", type(e).__name__, e)

    print("\n=== PULL KERNELS ===")
    for ref in KERNELS:
        dest = REFS / ref.replace("/", "__")
        dest.mkdir(parents=True, exist_ok=True)
        print(f"pull {ref} -> {dest}")
        try:
            api.kernels_pull(ref, path=str(dest), metadata=True, quiet=False)
            files = sorted(p.name for p in dest.iterdir())
            print("  files:", files)
        except Exception as e:
            print("  PULL_ERR", type(e).__name__, e)

    print("\n=== DATASETS ===")
    for search in ("ptcg", "pokemon tcg", "cabt"):
        print(f"-- {search} --")
        try:
            ds = api.dataset_list(search=search, page=1)
            items = getattr(ds, "datasets", None) or getattr(ds, "items", None) or ds
            for d in list(items)[:12]:
                print(
                    f"  {getattr(d, 'ref', d)} | {getattr(d, 'title', '?')} | "
                    f"votes={getattr(d, 'vote_count', None)}"
                )
        except Exception as e:
            print("  ERR", type(e).__name__, e)


if __name__ == "__main__":
    main()
