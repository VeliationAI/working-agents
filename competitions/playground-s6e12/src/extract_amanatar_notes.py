"""Extract amanatar notebook claims and compare their public submission to v20."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "data" / "nb_out_d20" / "amanatar_src" / "s6e12-quick-deep-eda-baseline-notes" / "s6e12-quick-deep-eda-baseline-notes.ipynb"
SUB = ROOT / "data" / "nb_out_d20" / "amanatar_src" / "s6e12-quick-deep-eda-baseline-notes" / "out" / "submission.csv"
AMAN = ROOT / "data" / "oof_banks_d20" / "s6e12-5fold-canonical-oof-bank"
OURS = ROOT / "submissions" / "submission_part4_083925_prepared.csv"
V20 = ROOT / "submissions" / "submission_amanatar_v20_pure.csv"


def main() -> None:
    nb = json.loads(NB.read_text(encoding="utf-8"))
    texts = []
    for i, cell in enumerate(nb.get("cells", [])):
        src = cell.get("source", "")
        if isinstance(src, list):
            src = "".join(src)
        if cell.get("cell_type") == "markdown":
            texts.append(f"\n===== MD {i} =====\n{src}")
        else:
            # keep code comments / prints of interest
            if any(k in src.lower() for k in ["v20", "0.838", "lb", "leader", "submit", "pairwise", "nested"]):
                texts.append(f"\n===== CODE {i} =====\n{src[:2500]}")
    out = ROOT / "models" / "amanatar_nb_extract.txt"
    out.write_text("\n".join(texts), encoding="utf-8")
    print("wrote", out, "chars", out.stat().st_size)

    aman_sub = pd.read_csv(SUB)
    v20 = pd.read_csv(V20)
    ours = pd.read_csv(OURS)
    test = np.load(AMAN / "test_v20_pure.npy")
    print("aman sub rows", len(aman_sub), "mean", float(aman_sub.attrition.mean()), "min", float(aman_sub.attrition.min()), "max", float(aman_sub.attrition.max()))
    print("spearman aman_sub vs v20 rank", float(spearmanr(aman_sub.attrition, v20.attrition).correlation))
    print("spearman aman_sub vs v20 logit", float(spearmanr(aman_sub.attrition, test).correlation))
    print("spearman aman_sub vs ours", float(spearmanr(aman_sub.attrition, ours.attrition).correlation))
    print("mean abs rank aman vs v20", float(np.mean(np.abs(rankdata(aman_sub.attrition) - rankdata(v20.attrition)))))
    print("mean abs rank aman vs ours", float(np.mean(np.abs(rankdata(aman_sub.attrition) - rankdata(ours.attrition)))))


if __name__ == "__main__":
    main()
