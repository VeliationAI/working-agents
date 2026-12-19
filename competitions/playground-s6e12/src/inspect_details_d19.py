"""Inspect full key threads, Part4/mikeyu/rounding notebook cells, and OOF blending correlations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
D19 = ROOT / "data" / "nb_out_d19"


def main() -> None:
    th = json.loads((ROOT / "models" / "recon_d19_threads.json").read_text(encoding="utf-8"))
    for tid in ["769787", "769367", "769820"]:
        if tid in th:
            print(f"\n=== [{tid}] {th[tid]['title']} ===")
            for i, c in enumerate(th[tid]["comments"][:5]):
                if c["body"] and len(c["body"]) > 20:
                    print(f"  [{i}] (v={c['votes']}, {c['date']}): {c['body']}")

    # Check Part 4 & mikeyu & rounding-robust notebook cells
    for slug in [
        "s6e12-part-4-265-oof-gentf-bag-lb-0-83918",
        "s6e12-beyond-the-three-way-tie-lb-0-83918",
        "employee-attrition-rounding-robust-rank-blend",
    ]:
        p = D19 / "_src" / slug
        print(f"\n=== NB {slug} ===")
        for nf in p.glob("*.ipynb"):
            nb = json.loads(nf.read_text(encoding="utf-8", errors="replace"))
            for idx, cell in enumerate(nb["cells"]):
                src = "".join(cell.get("source", []))
                low = src.lower()
                if any(w in low for w in ["0.83918", "mikeyu", "three-way", "beyond", "rounding", "v30", "v29", "submission.csv", "0.8378"]):
                    snippet = src[:320].replace("\n", " ")
                    print(f"  cell {idx:2d} ({cell['cell_type']}): {snippet}")

    # Check local Super-Bank in_stack count & existing OOF files
    m = pd.read_csv(ROOT / "data" / "oof_banks" / "s6e12-oof-super-bank" / "members.csv")
    if "in_stack" in m.columns:
        print(f"\nLocal Super-Bank in_stack==True: {m['in_stack'].sum()} / {len(m)}")

    print("\nLocal models/oof_*.npy:")
    for p in sorted((ROOT / "models").glob("oof_*.npy")):
        print(f"  {p.name}")

    # Compare denpugovkin OOFs against local train target & each other & Super-Bank stack if present
    train = pd.read_csv(ROOT / "data" / "train.csv", usecols=["id", "attrition"])
    y = (train["attrition"] == "Yes").astype(np.int32).to_numpy()

    d33 = pd.read_parquet(D19 / "attrition-one-gentf-update-on-two-rankings" / "oof.parquet")
    d35 = pd.read_parquet(D19 / "attrition-can-catboost-confirm-a-glm-shift" / "oof.parquet")
    p4_v32 = d33["Part4_v32"].to_numpy()
    p4_v33 = d33["Part4_v33"].to_numpy()
    p4_v34 = d35["Part4_v34"].to_numpy()
    p4_v35 = d35["Part4_v35"].to_numpy()
    glm = d35["glm"].to_numpy()
    print(f"\nSpearman(Part4_v33, Part4_v35) = {spearmanr(p4_v33, p4_v35).statistic:.7f}")
    print(f"Spearman(Part4_v35, glm)       = {spearmanr(p4_v35, glm).statistic:.7f}")
    for w in [0.0, 0.05, 0.10, 0.15, 0.20]:
        from scipy.stats import rankdata
        bl = (1 - w) * rankdata(p4_v35) + w * rankdata(glm)
        print(f"  Part4_v35 + {w:.2f} glm (rank): AUC = {roc_auc_score(y, bl):.6f}")

    # Check if local Super-Bank stack OOF exists
    for cand in [ROOT / "models" / "oof_super.npy", ROOT / "models" / "oof_super_only.npy", ROOT / "models" / "oof_stack.npy"]:
        if cand.exists():
            arr = np.load(cand)
            if len(arr) == len(y):
                print(f"Local {cand.name}: AUC = {roc_auc_score(y, arr):.6f}, rho vs Part4_v35 = {spearmanr(arr, p4_v35).statistic:.6f}")

    # Check if Part4_v35 test_predictions.parquet exists and matches submission.csv
    tp = D19 / "attrition-can-catboost-confirm-a-glm-shift" / "test_predictions.parquet"
    if tp.exists():
        tdf = pd.read_parquet(tp)
        print(f"\ntest_predictions.parquet (v35): shape={tdf.shape}, cols={list(tdf.columns)}")
        sub = pd.read_csv(D19 / "attrition-can-catboost-confirm-a-glm-shift" / "submission.csv")
        for c in tdf.columns:
            if c != "id" and pd.api.types.is_numeric_dtype(tdf[c]):
                r = spearmanr(tdf[c].to_numpy(), sub["attrition"].to_numpy()).statistic
                print(f"  rho({c}, submission.csv) = {r:.7f}")

    # Print UTC time now and check submissions quota
    import datetime as dt
    from kaggle.api.kaggle_api_extended import KaggleApi
    api = KaggleApi()
    api.authenticate()
    subs = api.competition_submissions("playground-series-s6e12")
    items = getattr(subs, "submissions", subs)
    now = dt.datetime.now(dt.timezone.utc)
    today = now.strftime("%Y-%m-%d")
    today_cnt = sum(1 for s in items if str(getattr(s, "date", "")).startswith(today))
    print(f"\nNow UTC: {now.isoformat()}")
    print(f"Submissions on {today} UTC: {today_cnt} (remaining: {5 - today_cnt} / 5)")


if __name__ == "__main__":
    main()
