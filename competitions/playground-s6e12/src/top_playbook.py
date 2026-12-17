"""Proven top-LB recipes for S6E12 (updated after 2026-12-17 submit window).

LB learnings (public AUC):
  - Best so far: consensus top5 (part4-family + FO) = **0.83900**
  - FO pure main CSV from fixed-order notebook = **0.83824** (not 0.83903)
  - Super-Bank 352 nested stack = **0.83882**
  - stack133 alone = **0.83884**
  - Top-10 bar ≈ **0.83914** (gap ≈ 0.00014)

Next submit priority (when quota opens):
  1. part4 pure            — advertised 0.83907 family (untested alone)
  2. part4 + FO residual   — 0.90/0.10 or 0.95/0.05 (top5 was ~0.8/0.2 → 0.83900)
  3. FO alt candidates     — leader_wide / local_pair / v49 (maybe the real 0.83903)
  4. Super + Field-LLR     — unique GenTF residual into Super-Bank
  5. Hold for own member that beats Super-Bank on adds_anything
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submissions"
BANK16 = DATA / "oof_banks" / "s6e12-oof-test-predictions-16-models-one-split"
SUPER = DATA / "oof_banks" / "s6e12-oof-super-bank"
FO_DIR = DATA / "nb_out" / "s6e12-fixed-order-better-ranks-lb-0-83903"
GIRAFFE_DIR = DATA / "nb_out" / "s6e12-giraffe-field-llr-halnet-0-83903"
P4_DIR = DATA / "nb_out" / "s6e12-part-4-265-oof-gentf-bag-lb-0-83907"
P4_HAL_DIR = DATA / "nb_out" / "s6e12-part-4-halnet-rank-blend-0-83907"
GIRAFFE_V4_DIR = DATA / "nb_out" / "s6e12-giraffe-v4-1m-hybgen-lb-0-83907"
WHO_DIR = DATA / "nb_out" / "s6e12-who-carries-the-stack-lb-0-83907"


def _rank(a: np.ndarray) -> np.ndarray:
    return pd.Series(a).rank(method="average").to_numpy() / len(a)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -50, 50)))


def _load_test_ids() -> pd.Series:
    return pd.read_csv(DATA / "test.csv", usecols=["id"])["id"]


def _load_sub(path: Path, ids: pd.Series) -> np.ndarray:
    df = pd.read_csv(path).set_index("id")
    col = "attrition" if "attrition" in df.columns else [c for c in df.columns if c != "id"][0]
    return df.loc[ids, col].to_numpy(dtype=float)


def _write(name: str, ids: pd.Series, p: np.ndarray) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / name
    pd.DataFrame({"id": ids, "attrition": p}).to_csv(path, index=False)
    print("wrote", path, flush=True)
    return path


def build() -> list[Path]:
    ids = _load_test_ids()
    paths: list[Path] = []

    # Part-4 family (nearly identical; pure is the cleanest untested ~0.83907)
    part4 = _load_sub(P4_DIR / "submission.csv", ids)
    paths.append(_write("submission_part4_pure.csv", ids, part4))

    family = [("part4", part4)]
    for label, d in (
        ("part4_hal", P4_HAL_DIR),
        ("giraffe_v4", GIRAFFE_V4_DIR),
        ("who", WHO_DIR),
    ):
        p = d / "submission.csv"
        if p.exists():
            family.append((label, _load_sub(p, ids)))

    # FO main (known LB 0.83824 — keep for residual only)
    fo = _load_sub(FO_DIR / "submission.csv", ids)
    paths.append(_write("submission_fo_pure.csv", ids, fo))

    # Super / stack133
    pred_sb = _sigmoid(np.load(SUPER / "stack" / "stack_test_logit.npy"))
    paths.append(_write("submission_super_only.csv", ids, pred_sb))
    pred_133 = (
        pd.read_parquet(BANK16 / "stack133_test.parquet")
        .set_index("id")
        .loc[ids, "stack133"]
        .to_numpy()
    )
    paths.append(_write("submission_stack133.csv", ids, pred_133))

    # Today's best recipe: part4-family + FO rank mean
    ranks = [_rank(v) for _, v in family] + [_rank(fo)]
    top5 = np.mean(ranks, axis=0)
    paths.append(_write("submission_cons_top5.csv", ids, top5))

    # part4-heavy FO residual (next ablation around today's 0.83900)
    for w_fo, tag in ((0.10, "90"), (0.05, "95"), (0.03, "97"), (0.15, "85")):
        b = (1 - w_fo) * _rank(part4) + w_fo * _rank(fo)
        paths.append(_write(f"submission_p4_fo_r{tag}.csv", ids, b))

    # Super × s133 + FO×Super legacy
    blend_ss = 0.96 * _rank(pred_sb) + 0.04 * _rank(pred_133)
    paths.append(_write("submission_super_s133.csv", ids, blend_ss))
    for w_fo, tag in ((0.90, "90"), (0.85, "85"), (0.80, "80")):
        b = w_fo * _rank(fo) + (1 - w_fo) * _rank(pred_sb)
        paths.append(_write(f"submission_fo_super_r{tag}.csv", ids, b))

    giraffe = GIRAFFE_DIR / "submission.csv"
    if giraffe.exists():
        g = _load_sub(giraffe, ids)
        paths.append(_write("submission_fo_giraffe.csv", ids, 0.5 * _rank(fo) + 0.5 * _rank(g)))

    # Default = part4 pure for next submit
    _write("submission.csv", ids, part4)
    return paths


def submit_priority(limit: int = 5) -> None:
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    api.authenticate()
    ordered = [
        ("submission_part4_pure.csv", "playbook1 part4 pure ~0.83907 family"),
        ("submission_p4_fo_r95.csv", "playbook2 part4 0.95 + FO 0.05 rank"),
        ("submission_p4_fo_r90.csv", "playbook3 part4 0.90 + FO 0.10 rank"),
        ("submission_cons_top5.csv", "playbook4 part4-family+FO consensus (LB 0.83900)"),
        ("submission_super_only.csv", "playbook5 Super-Bank 352 nested stack"),
    ]
    n = 0
    for fname, msg in ordered:
        if n >= limit:
            break
        path = OUT / fname
        if not path.exists():
            print("skip missing", path, flush=True)
            continue
        api.competition_submit(str(path), msg, "playground-series-s6e12")
        print("submitted", fname, flush=True)
        n += 1


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--submit", action="store_true", help="submit priority files (uses daily quota)")
    p.add_argument("--limit", type=int, default=5)
    args = p.parse_args()
    build()
    if args.submit:
        submit_priority(args.limit)


if __name__ == "__main__":
    main()
