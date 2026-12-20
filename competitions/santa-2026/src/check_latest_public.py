"""Check whether a newer public frontier appeared after the first recon."""
from __future__ import annotations

from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "santa-2026"


def main():
    api = KaggleApi()
    api.authenticate()
    print("=== HOT KERNELS ===")
    for k in api.kernels_list(competition=COMP, sort_by="dateRun", page_size=12):
        print(
            f"  {getattr(k, 'ref', k)} | last={getattr(k, 'last_run_time', None)} | "
            f"{getattr(k, 'title', None)}"
        )
    print("=== DATASETS ===")
    for d in api.dataset_list(search="santa-2026"):
        print(
            f"  {getattr(d, 'ref', d)} | updated={getattr(d, 'last_updated', getattr(d, 'lastUpdated', None))} | "
            f"{getattr(d, 'title', None)}"
        )
    print("=== LB TOP ===")
    for i, r in enumerate(api.competition_leaderboard_view(COMP)[:8], 1):
        print(f"  #{i} {getattr(r, 'team_name', None)} {getattr(r, 'score', None)}")


if __name__ == "__main__":
    main()
