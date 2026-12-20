"""Verify amanatar v20 candidate integrity and public-file correlation."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SUBS = ROOT / "submissions"
AMAN = DATA / "oof_banks_d20" / "s6e12-5fold-canonical-oof-bank"


def main() -> None:
    train = pd.read_csv(DATA / "train.csv")
    y = (train["attrition"].astype(str) == "Yes").to_numpy(np.int8)
    sample = pd.read_csv(DATA / "sample_submission.csv")
    oof = np.load(AMAN / "oof_v20_pure.npy")
    test = np.load(AMAN / "test_v20_pure.npy")
    test_full = np.load(AMAN / "test_v20_pure_full.npy")
    print("oof", oof.shape, oof.dtype, float(np.min(oof)), float(np.max(oof)), float(np.mean(oof)), int(np.isnan(oof).sum()))
    print("test", test.shape, test.dtype, float(np.min(test)), float(np.max(test)), float(np.mean(test)), int(np.isnan(test).sum()))
    print("test_full", test_full.shape, float(np.min(test_full)), float(np.max(test_full)), float(spearmanr(test, test_full).correlation))
    print("oof auc", roc_auc_score(y, oof))

    cand = pd.read_csv(SUBS / "submission_amanatar_v20_pure.csv")
    ours = pd.read_csv(SUBS / "submission_part4_083925_prepared.csv")
    print("cand rows", len(cand), "ids match", bool(cand["id"].equals(sample["id"])))
    print("cand nan", int(cand["attrition"].isna().sum()), "min", float(cand["attrition"].min()), "max", float(cand["attrition"].max()), "mean", float(cand["attrition"].mean()))
    print("spearman cand vs ours", float(spearmanr(cand["attrition"], ours["attrition"]).correlation))
    print("mean abs rank diff vs ours", float(np.mean(np.abs(rankdata(cand["attrition"]) - rankdata(ours["attrition"])))))
    print("spearman test logit vs ours", float(spearmanr(test, ours["attrition"]).correlation))

    # Compare OOF rank scale vs Part4
    p4 = pd.read_parquet(DATA / "nb_out_d19" / "attrition-can-catboost-confirm-a-glm-shift" / "oof.parquet")
    print("spearman oof v20 vs p4", float(spearmanr(oof, p4["Part4_v35"]).correlation))

    # Check whether v20 looks like a nested combination of bank members + p4
    members = pd.read_csv(AMAN / "members.csv")
    best = []
    for rec in members.itertuples(index=False):
        m = np.load(AMAN / rec.oof_file)
        best.append((float(spearmanr(oof, m).correlation), rec.model, rec.family))
    best.sort(reverse=True)
    print("top spearman vs bank members:")
    for row in best[:8]:
        print(" ", row)

    out = {
        "oof_auc": float(roc_auc_score(y, oof)),
        "spearman_vs_public_083925": float(spearmanr(cand["attrition"], ours["attrition"]).correlation),
        "mean_abs_rank_diff_vs_public": float(np.mean(np.abs(rankdata(cand["attrition"]) - rankdata(ours["attrition"])))),
        "top_member_corr": best[:8],
    }
    (ROOT / "models" / "verify_v20_candidate.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
