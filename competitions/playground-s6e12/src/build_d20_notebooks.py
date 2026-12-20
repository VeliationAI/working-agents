"""Build D20 S6E12 Kaggle notebooks. Does not submit to the competition."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
KDIR = ROOT / "kaggle"


def md_cell(text: str) -> dict:
    lines = [line + "\n" for line in text.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def code_cell(text: str) -> dict:
    lines = [line + "\n" for line in text.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def make_nb(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.11"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write_kernel(folder: Path, meta: dict, cells: list[dict]) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    path = folder / meta["code_file"]
    path.write_text(json.dumps(make_nb(cells), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {path} ({len(cells)} cells)")


def build_public_083936() -> None:
    meta = {
        "id": "akhilchintu987/s6e12-public-083936-verified-replay",
        "title": "s6e12-public-083936-verified-replay",
        "code_file": "s6e12_public_083936_verified_replay.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": False,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [],
        "competition_sources": ["playground-series-s6e12"],
        "kernel_sources": ["mzishran/employee-attrition-residual-rank-fusion"],
        "model_sources": [],
    }
    cells = [
        md_cell(
            """
# S6E12 public 0.83936 verified replay

This notebook writes the public residual-rank fusion file that scored **0.83936**.

- Source: [Mirza Ishran · Residual Rank Fusion V23](https://www.kaggle.com/code/mzishran/employee-attrition-residual-rank-fusion)
- Expected SHA-256: `203ee8f7a93cd280bb528d4df0060ef9e903cf049a1d8abfddfba0e170f1592e`
- Live team score from that file: **0.83936** (ref `60170759`)
- Honest OOF for this public file is not published. Nested public-bank proxies sit near **0.83784–0.83788**.
- This notebook does **not** submit to the competition.

Attach the competition data and the scored V23 notebook, then run top to bottom.
"""
        ),
        code_cell(
            """
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd

EXPECTED = "203ee8f7a93cd280bb528d4df0060ef9e903cf049a1d8abfddfba0e170f1592e"
ROOT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
COMP = "playground-series-s6e12"

def fingerprint(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()

comp = next(p.parent for p in ROOT.rglob("sample_submission.csv") if COMP in p.parts)
sample = pd.read_csv(comp / "sample_submission.csv")
hits = []
for path in ROOT.rglob("submission.csv"):
    if path.is_file() and fingerprint(path) == EXPECTED:
        hits.append(path)
if len(hits) != 1:
    raise FileNotFoundError(f"Need exactly one V23 CSV with SHA-256 {EXPECTED}. Found {hits}")

src = hits[0]
frame = pd.read_csv(src, float_precision="round_trip")
if list(frame.columns) != ["id", "attrition"]:
    raise ValueError(f"Unexpected columns: {list(frame.columns)}")
if len(frame) != len(sample) or not frame["id"].equals(sample["id"]):
    raise ValueError("ID sequence does not match sample_submission.csv")
if frame["attrition"].isna().any():
    raise ValueError("NaN predictions")
if not frame["attrition"].between(0.0, 1.0).all():
    raise ValueError("Predictions outside [0, 1]")

WORK.mkdir(parents=True, exist_ok=True)
out = WORK / "submission.csv"
out.write_bytes(src.read_bytes())
if fingerprint(out) != EXPECTED:
    raise ValueError("Wrote file does not match the scored V23 SHA-256")

print("source", src)
print("rows", len(frame))
print("mean", float(frame["attrition"].mean()))
print("min", float(frame["attrition"].min()), "max", float(frame["attrition"].max()))
print("SHA-256", EXPECTED)
print("wrote", out)
print("competition submit is intentionally skipped")
"""
        ),
        md_cell(
            """
## Credits

- Mirza Ishran — Residual Rank Fusion V23, Apache 2.0
- Kaliden Aiarys — OOF Residual Fusion V42 parent
- Dariush Afshar — Super-Bank V9
- Najiama — High-Scoring OOF blend V10
- goodpjw2008 — Part 4 ranking anchor
"""
        ),
    ]
    write_kernel(KDIR / "public_083936", meta, cells)


def build_honest_oof_audit() -> None:
    meta = {
        "id": "akhilchintu987/s6e12-honest-oof-audit-d20",
        "title": "s6e12-honest-oof-audit-d20",
        "code_file": "s6e12_honest_oof_audit_d20.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": True,
        "enable_gpu": False,
        "enable_tpu": False,
        "enable_internet": False,
        "dataset_sources": [
            "amanatar/s6e12-5fold-canonical-oof-bank",
            "superduperspacezebra/s6e12-giraffe-pure-oof-bank",
            "next2060/s6e12-oof-judge",
        ],
        "competition_sources": ["playground-series-s6e12"],
        "kernel_sources": [],
        "model_sources": [],
    }
    cells = [
        md_cell(
            """
# S6E12 honest OOF audit — 20 December 2026

Canonical split: `StratifiedKFold(5, shuffle=True, random_state=42)`.

This notebook scores public OOF banks against train labels. It does **not** write a competition submission.

Current honest anchor: amanatar `v20_pure` OOF **0.838120**.
Public leaderboard file **0.83936** has no matching OOF.
"""
        ),
        code_cell(
            """
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = Path("/kaggle/input")
WORK = Path("/kaggle/working")
COMP = "playground-series-s6e12"
W_GRID = np.array([0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.14, 0.18, 0.24, 0.32, 0.40, 0.50])

def find_file(name: str, hint: str = "") -> Path:
    hits = [p for p in ROOT.rglob(name) if hint in str(p)]
    if not hits:
        hits = list(ROOT.rglob(name))
    if not hits:
        raise FileNotFoundError(name)
    return sorted(hits)[0]

def to_rank(x):
    return (rankdata(x, method="average") - 0.5) / len(x)

def nested_rank_blend(y, base, other, folds):
    rb, ro = to_rank(base), to_rank(other)
    oof = np.zeros(len(y))
    weights, wins = [], 0
    for tr, va in folds:
        best_w, best_auc = 0.0, -1.0
        for w in W_GRID:
            auc = roc_auc_score(y[tr], (1.0 - w) * rb[tr] + w * ro[tr])
            if auc > best_auc:
                best_auc, best_w = auc, float(w)
        oof[va] = (1.0 - best_w) * rb[va] + best_w * ro[va]
        weights.append(best_w)
        wins += int(roc_auc_score(y[va], oof[va]) > roc_auc_score(y[va], base[va]) + 1e-12)
    auc = roc_auc_score(y, oof)
    return auc, auc - roc_auc_score(y, base), float(np.mean(weights)), wins

comp = next(p.parent for p in ROOT.rglob("train.csv") if COMP in p.parts)
train = pd.read_csv(comp / "train.csv", usecols=["id", "attrition"])
y = (train["attrition"].astype(str) == "Yes").to_numpy(int)
folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(np.zeros(len(y)), y))

v20 = np.load(find_file("oof_v20_pure.npy", "s6e12-5fold-canonical-oof-bank")).astype(np.float64)
print("v20_pure", roc_auc_score(y, v20), "n", len(v20))

cands = {
    "giraffe_v6_pure_moe": np.load(find_file("giraffe_v6_pure_moe_oof.npy")).astype(np.float64),
    "giraffe_k60_manifold_lgb": np.load(find_file("giraffe_k60_manifold_lgb_oof.npy")).astype(np.float64),
}
judge = pd.read_csv(find_file("base_oof.csv", "s6e12-oof-judge"))
if "id" in judge.columns:
    judge = judge.set_index("id").loc[train["id"]]
if "fold" in judge.columns:
    ours = np.empty(len(y), dtype=int)
    for i, (_, va) in enumerate(folds):
        ours[va] = i
    print("next2060 fold match", float((judge["fold"].to_numpy() == ours).mean()))
for col in ["gpt2", "gentf_fixed_bag4", "realmlp", "glmboost"]:
    if col in judge.columns:
        cands[f"next2060_{col}"] = judge[col].to_numpy(np.float64)

rows = []
for name, pred in cands.items():
    solo = roc_auc_score(y, pred)
    rho = float(spearmanr(v20, pred).correlation)
    auc, delta, weight, wins = nested_rank_blend(y, v20, pred, folds)
    rows.append(
        {
            "name": name,
            "solo": solo,
            "spearman_v20": rho,
            "nested_auc": auc,
            "delta": delta,
            "mean_w": weight,
            "folds_won": wins,
        }
    )
    print(f"{name:28s} solo={solo:.6f} nested={auc:.6f} d={delta:+.6f} w={weight:.3f} won={wins}/5")

out = pd.DataFrame(rows).sort_values("nested_auc", ascending=False)
WORK.mkdir(parents=True, exist_ok=True)
out.to_csv(WORK / "honest_oof_audit.csv", index=False)
print(out.to_string(index=False))
print("no competition submission written")
"""
        ),
        md_cell(
            """
## How to read the table

A nested gain needs to beat `v20_pure` on most folds. Public LB gains from residual-rank fusion are a separate question and are not measured here.
"""
        ),
    ]
    write_kernel(KDIR / "honest_oof_audit_d20", meta, cells)


def patch_ydf_rf_leak() -> None:
    path = KDIR / "google_ydf_oblique" / "s6e12_google_ydf_oblique_5f.ipynb"
    text = path.read_text(encoding="utf-8")
    old = 'm = learner.train(pd.concat([df_fit, df_va], ignore_index=True), verbose=0)'
    new = 'm = learner.train(df_fit, verbose=0)'
    if old not in text:
        if new in text:
            print("YDF RF already trains on the train fold only")
            return
        raise RuntimeError("YDF RF leak line not found")
    path.write_text(text.replace(old, new, 1), encoding="utf-8")
    print("patched YDF RF to train on the train fold only")


def main() -> None:
    build_public_083936()
    build_honest_oof_audit()
    patch_ydf_rf_leak()


if __name__ == "__main__":
    main()
