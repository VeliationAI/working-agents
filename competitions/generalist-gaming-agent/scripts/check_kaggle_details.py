"""Fetch exact Kaggle competition info, kernel version history/id, full file list, and top kernels."""
from __future__ import annotations

import json
import sys
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "generalist-gaming-agent"
KERNEL = "akhilchintu987/gga-private-top1-actor-coach"


def main():
    api = KaggleApi()
    api.authenticate()

    print("=== COMP INFO ===")
    resp = api.competitions_list(search=COMP)
    items = getattr(resp, "competitions", None) or getattr(resp, "items", [])
    for c in items:
        ref = str(getattr(c, "ref", ""))
        if COMP in ref:
            d = {}
            for a in dir(c):
                if a.startswith("_"):
                    continue
                v = getattr(c, a)
                if not callable(v):
                    d[a] = str(v)
            print(json.dumps(d, indent=2)[:4000])

    print("\n=== MY KERNEL FULL METADATA ===")
    ks = api.kernels_list(user="akhilchintu987", competition=COMP, page_size=20)
    for k in ks:
        d = {a: str(getattr(k, a)) for a in dir(k) if not a.startswith("_") and not callable(getattr(k, a))}
        print(json.dumps(d, indent=2))

    # Try pull metadata (without overwriting push)
    tmp_dir = Path(__file__).resolve().parents[1] / "kaggle" / "_meta_check"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        api.kernels_pull(KERNEL, path=str(tmp_dir), metadata=True, quiet=True)
        meta_p = tmp_dir / "kernel-metadata.json"
        if meta_p.exists():
            print("pulled metadata:", meta_p.read_text(encoding="utf-8"))
        # Diff pulled notebook vs local notebooks/submit_gga.ipynb
        nb_pulled = json.loads((tmp_dir / "gga-private-top1-actor-coach.ipynb").read_text(encoding="utf-8"))
        nb_local = json.loads((Path(__file__).resolve().parents[1] / "notebooks" / "submit_gga.ipynb").read_text(encoding="utf-8"))
        print(f"pulled cells={len(nb_pulled['cells'])}, local cells={len(nb_local['cells'])}")
        diffs = 0
        for i in range(min(len(nb_pulled["cells"]), len(nb_local["cells"]))):
            sp = "".join(nb_pulled["cells"][i].get("source", []))
            sl = "".join(nb_local["cells"][i].get("source", []))
            if sp != sl:
                diffs += 1
                print(f"  cell {i} differs: pulled_len={len(sp)} local_len={len(sl)}")
        print(f"total differing cells: {diffs}")
    except Exception as e:
        print("pull err:", e)

    print("\n=== CHECK COMP FILES (ALL PAGES) ===")
    all_files = []
    token = None
    for _ in range(30):
        kwargs = {"page_size": 200}
        if token:
            kwargs["page_token"] = token
        r = api.competition_list_files(COMP, **kwargs)
        fs = getattr(r, "files", r)
        for f in fs:
            all_files.append((str(getattr(f, "name", f)), int(getattr(f, "total_bytes", 0) or 0)))
        token = getattr(r, "next_page_token", None) or getattr(r, "nextPageToken", None)
        if not token or not fs:
            break
    print(f"total files: {len(all_files)}, total MB: {sum(b for _, b in all_files)/1e6:.2f}")
    # Group by top-level dir
    from collections import Counter, defaultdict
    by_top = defaultdict(lambda: [0, 0])
    for name, b in all_files:
        top = name.split("/")[0]
        by_top[top][0] += 1
        by_top[top][1] += b
    for k, (cnt, b) in sorted(by_top.items()):
        print(f"  {k}: {cnt} files, {b/1e6:.2f} MB")
    print("  non-asset files:")
    for name, b in sorted(all_files):
        if not name.startswith("assets/"):
            print(f"    {name} ({b} bytes)")

    print("\n=== TOP PUBLIC KERNELS ===")
    ks = api.kernels_list(competition=COMP, sort_by="scoreDescending", page_size=15)
    for k in ks:
        print(
            f"  ref={getattr(k, 'ref', k)} | score={getattr(k, 'best_public_score', getattr(k, 'bestPublicScore', '?'))} "
            f"| votes={getattr(k, 'total_votes', getattr(k, 'totalVotes', '?'))} "
            f"| lastRun={getattr(k, 'last_run_time', getattr(k, 'lastRunTime', '?'))} "
            f"| title={getattr(k, 'title', '?')}"
        )

    print("\n=== FIND OUR LB RANK (via download zip or view) ===")
    try:
        rows = api.competition_leaderboard_view(COMP)
        # Check if kaggle supports competition_leaderboard_download
        lb_dir = Path(__file__).resolve().parents[1] / "kaggle" / "_lb"
        lb_dir.mkdir(parents=True, exist_ok=True)
        api.competition_leaderboard_download(COMP, path=str(lb_dir), quiet=True)
        for p in sorted(lb_dir.glob("*")):
            print("  lb file:", p.name, p.stat().st_size)
    except Exception as e:
        print("  lb download err:", e)


if __name__ == "__main__":
    main()
