"""Build next-window submissions from today's LB learnings.

Today (2026-12-17):
  - FO pure main CSV scored only 0.83824 (not the advertised 0.83903)
  - Rank-mean of part4-family + FO hit 0.83900 (best so far)
  - Super-Bank alone: 0.83882
  - Top-10 bar ≈ 0.83914
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submissions"
FO = DATA / "nb_out" / "s6e12-fixed-order-better-ranks-lb-0-83903"
P4 = DATA / "nb_out" / "s6e12-part-4-265-oof-gentf-bag-lb-0-83907"


def _rank(a: np.ndarray) -> np.ndarray:
    return pd.Series(np.asarray(a).ravel()).rank(method="average").to_numpy() / len(a)


def _load(path: Path, ids: pd.Series) -> np.ndarray:
    df = pd.read_csv(path)
    col = [c for c in df.columns if c != "id"][0]
    return df.set_index("id").loc[ids, col].to_numpy(dtype=float)


def _write(name: str, ids: pd.Series, p: np.ndarray) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"id": ids, "attrition": p}).to_csv(OUT / name, index=False)
    print("wrote", name, flush=True)


def main() -> None:
    ids = pd.read_csv(DATA / "test.csv", usecols=["id"])["id"]
    part4 = _load(P4 / "submission.csv", ids)
    fo_main = _load(FO / "submission.csv", ids)
    r_part4 = _rank(part4)
    r_fo = _rank(fo_main)

    # Priority anchors for next quota
    _write("submission_part4_pure.csv", ids, part4)
    _write("submission.csv", ids, part4)

    for name in ("submission_stack_p4.csv", "submission_stack.csv", "submission_part1.csv"):
        p = P4 / name
        if p.exists():
            arr = _load(p, ids)
            print(
                f"p4 {name}: corr_main={np.corrcoef(_rank(arr), r_part4)[0, 1]:.6f}",
                flush=True,
            )
            _write(f"submission_p4_{name.replace('submission_', '')}", ids, arr)

    fo_alts = [
        "submission_leader_wide_blend.csv",
        "submission_local_pair_final.csv",
        "submission_consensus_rank.csv",
        "submission_guarded_consensus.csv",
        "submission_frontier_extension.csv",
        "submission_v49_refinement.csv",
        "submission_calibrated_peer_residual.csv",
        "submission_blend09_refresh.csv",
        "submission_giraffe_family_contrast.csv",
    ]
    for name in fo_alts:
        p = FO / name
        if not p.exists():
            print("missing", name, flush=True)
            continue
        arr = _load(p, ids)
        r = _rank(arr)
        print(
            f"{name}: corr_part4={np.corrcoef(r, r_part4)[0, 1]:.6f} "
            f"corr_fo={np.corrcoef(r, r_fo)[0, 1]:.6f}",
            flush=True,
        )
        _write(f"submission_foalt_{name.replace('submission_', '')}", ids, r)

    # part4-heavy FO residual (today's top5 ≈ 0.8/0.2 family)
    for w, tag in ((0.85, "85"), (0.90, "90"), (0.95, "95"), (0.97, "97")):
        _write(f"submission_p4_fo_r{tag}.csv", ids, w * r_part4 + (1 - w) * r_fo)

    # Keep today's best as named artifact
    top5 = OUT / "submission_cons_top5.csv"
    if top5.exists():
        _write("submission_best_lb_83900.csv", ids, _load(top5, ids))

    print("done", flush=True)


if __name__ == "__main__":
    main()
