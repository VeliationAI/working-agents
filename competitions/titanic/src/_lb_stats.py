"""Summarize public LB distribution for Titanic."""

from pathlib import Path

import pandas as pd

csv = next(Path(__file__).resolve().parents[1].joinpath("tmp_lb").rglob("*.csv"))
df = pd.read_csv(csv)
print("total", len(df))
np_ = df[df.Score < 1.0]
print("non_perfect", len(np_), "best_non1", float(np_.Score.max()), "first_rank_lt1", int(np_.Rank.min()))
for thr in [0.90, 0.88, 0.86, 0.85, 0.84, 0.83, 0.825, 0.82, 0.815, 0.81, 0.805, 0.80, 0.795, 0.79, 0.785, 0.78]:
    sub = df[df.Score >= thr]
    if len(sub) == 0:
        print(f">={thr}: none")
    else:
        print(f">={thr}: count={len(sub)} first_rank={int(sub.Rank.min())} last_rank={int(sub.Rank.max())}")
our = 0.77511
print("our>=0.77511 count", int((df.Score >= our).sum()), "approx_rank", int(df[df.Score >= our].Rank.max()))
print("top unique non1", sorted(np_.Score.unique(), reverse=True)[:30])
