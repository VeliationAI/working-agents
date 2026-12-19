"""Score the 2026-12-19 goodpjw artifact refresh against Part4_v35."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "data" / "nb_out_d19" / "goodpjw_artifacts_d19"
P4 = ROOT / "data" / "nb_out_d19" / "attrition-can-catboost-confirm-a-glm-shift" / "oof.parquet"
OUT = ROOT / "reports" / "goodpjw_artifacts_d19.md"


def to_probit(x: np.ndarray) -> np.ndarray:
    r = (rankdata(x) - 0.5) / len(x)
    return norm.ppf(np.clip(r, 1e-6, 1.0 - 1e-6))


def nested_add(base_z: np.ndarray, cand_z: np.ndarray, y: np.ndarray, folds) -> tuple[float, float, int]:
    oof = np.empty(len(y), dtype=np.float64)
    ws = []
    wins = 0
    grid = np.linspace(0.0, 0.40, 21)
    for tr_i, va_i in folds:
        best_w, best_auc = 0.0, -1.0
        ytr = y[tr_i]
        bz, cz = base_z[tr_i], cand_z[tr_i]
        for w in grid:
            auc = roc_auc_score(ytr, (1.0 - w) * bz + w * cz)
            if auc > best_auc:
                best_auc, best_w = auc, float(w)
        ws.append(best_w)
        pred = (1.0 - best_w) * base_z[va_i] + best_w * cand_z[va_i]
        oof[va_i] = pred
        if roc_auc_score(y[va_i], pred) > roc_auc_score(y[va_i], base_z[va_i]):
            wins += 1
    return float(roc_auc_score(y, oof)), float(np.mean(ws)), wins


def main() -> None:
    tr = pd.read_csv(ROOT / "data" / "train.csv")
    y = (tr["attrition"].astype(str) == "Yes").to_numpy(np.int8)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))
    p4 = pd.read_parquet(P4)["Part4_v35"].to_numpy(np.float64)
    p4_auc = float(roc_auc_score(y, p4))
    p4z = to_probit(p4)

    stack = pd.read_csv(ART / "part4_stack_p4_oof.csv")
    stack_auc = float(roc_auc_score(y, stack["oof"].to_numpy()))
    print(f"Part4_v35 {p4_auc:.6f} | goodpjw part4_stack {stack_auc:.6f}", flush=True)

    rows = []
    for path in sorted(ART.glob("*_oof.npy")):
        arr = np.load(path).astype(np.float64)
        if arr.shape[0] != len(y) or not np.isfinite(arr).all():
            print(f"SKIP {path.name} shape={arr.shape}", flush=True)
            continue
        solo = float(roc_auc_score(y, arr))
        rows.append((solo, path.name, arr))
        print(f"solo {path.name:32s} {solo:.6f}", flush=True)

    rows.sort(reverse=True)
    focus = [r for r in rows if r[1].startswith(("gtf_", "toktf_", "realmlp_tok"))][:8]
    if not focus:
        focus = rows[:8]

    lines = [
        "# goodpjw artifacts refresh (`2026-12-19`)",
        "",
        f"- `Part4_v35` OOF AUC: **`{p4_auc:.6f}`**",
        f"- `part4_stack_p4_oof.csv` OOF AUC: **`{stack_auc:.6f}`** (`fold_s42` matches canonical split)",
        "",
        "## Solo AUC",
        "| File | Solo AUC |",
        "|---|---:|",
    ]
    for solo, name, _ in rows:
        lines.append(f"| `{name}` | `{solo:.6f}` |")

    lines += ["", "## Nested add vs `Part4_v35`", "| File | Solo | Blend | Δ | mean w | folds won |", "|---|---:|---:|---:|---:|---:|"]
    print("NESTED", flush=True)
    nested_rows = []
    for solo, name, arr in focus:
        blend, w, wins = nested_add(p4z, to_probit(arr), y, folds)
        delta = blend - p4_auc
        nested_rows.append((delta, name, solo, blend, w, wins))
        print(f"  {name:32s} solo={solo:.6f} blend={blend:.6f} d={delta:+.6f} w={w:.3f} {wins}/5", flush=True)
    nested_rows.sort(reverse=True)
    for delta, name, solo, blend, w, wins in nested_rows:
        lines.append(f"| `{name}` | `{solo:.6f}` | `{blend:.6f}` | `{delta:+.6f}` | `{w:.3f}` | `{wins}/5` |")

    best = nested_rows[0] if nested_rows else None
    lines += [
        "",
        "## Verdict",
        (
            f"Best nested add is `{best[1]}` at `{best[3]:.6f}` (`{best[0]:+.6f}`)."
            if best
            else "No nested candidates scored."
        ),
        "No Kaggle submission was made.",
        "",
    ]
    OUT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {OUT}", flush=True)


if __name__ == "__main__":
    main()
