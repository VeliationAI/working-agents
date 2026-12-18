import os
import numpy as np
import pandas as pd

BASE = os.path.join(os.path.dirname(__file__), "..", "data")

tr = pd.read_csv(os.path.join(BASE, "train.csv"))
te = pd.read_csv(os.path.join(BASE, "test.csv"))
sub = pd.read_csv(os.path.join(BASE, "sample_submission.csv"))

print(f"train: {tr.shape}, test: {te.shape}, sub: {sub.shape}")
print("PROGRESS counts:", tr["PROGRESS"].value_counts(dropna=False).to_dict())
print(f"Event rate: {tr['PROGRESS'].mean():.4f} ({tr['PROGRESS'].sum()}/{len(tr)})")
print("PROGRESSDAY overall:")
print(tr["PROGRESSDAY"].describe())
print("PROGRESSDAY by PROGRESS:")
print(tr.groupby("PROGRESS")["PROGRESSDAY"].describe())
print("STUDYTYPE train:", tr["STUDYTYPE"].value_counts(dropna=False).to_dict())
print("STUDYTYPE test:", te["STUDYTYPE"].value_counts(dropna=False).to_dict())

feat_cols = [c for c in tr.columns if c not in ("USUBJID", "PROGRESS", "PROGRESSDAY")]
all_zero = [c for c in feat_cols if (tr[c].fillna(0) == 0).all()]
all_null = [c for c in feat_cols if tr[c].isna().all()]
const_cols = [c for c in feat_cols if tr[c].nunique(dropna=False) <= 1]
print(f"All-zero (fillna 0) in train: {len(all_zero)}")
print(f"All-null in train: {len(all_null)}")
print(f"Constant (incl NaN) in train: {len(const_cols)}")
# Check which of those all-zero are non-zero in placeholder test
nz_in_te = [c for c in all_zero if (te[c].fillna(0) != 0).any()]
print(f"All-zero in train but non-zero in placeholder test: {len(nz_in_te)} -> {nz_in_te[:25]}")

print("\n--- Core baseline columns ---")
prefixes = ("SAESOC_", "SAEHLG_", "CTCSOC_", "CTCHLG_", "MHSOC_", "MHHLG_", "CMATC_")
core = [c for c in feat_cols if not c.startswith(prefixes)]
print(f"Core count: {len(core)}")
for c in core:
    nu = tr[c].nunique(dropna=False)
    na = tr[c].isna().mean()
    if nu <= 12:
        vc = {str(k): int(v) for k, v in tr[c].value_counts(dropna=False).items()}
        print(f"  {c:16s} na={na:.3f} vc={vc}")
    else:
        print(
            f"  {c:16s} na={na:.3f} nu={nu:4d} min={tr[c].min()} "
            f"p5={tr[c].quantile(0.05):.1f} med={tr[c].median():.1f} "
            f"p95={tr[c].quantile(0.95):.1f} max={tr[c].max()}"
        )

print("\n--- Sparse MedDRA / ATC groups ---")
for p in prefixes:
    cols = [c for c in feat_cols if c.startswith(p)]
    active = [c for c in cols if (tr[c].fillna(0) > 0).any()]
    nz_counts = (tr[cols].fillna(0) > 0).sum()
    print(
        f"  {p:8s}: total={len(cols):2d}, active_in_train={len(active):2d}, "
        f"na_rate_mean={tr[cols].isna().mean().mean():.3f}, "
        f"cols_with_>=20_pos={(nz_counts >= 20).sum()}, "
        f"cols_with_>=50_pos={(nz_counts >= 50).sum()}"
    )

print("\n--- Sub-tables ---")
for tbl in ["VS", "ECOG", "ECG", "QS1", "QS2", "PriorMED", "PriorRAD", "PriorSUR"]:
    df = pd.read_csv(os.path.join(BASE, "train", f"{tbl}.csv"))
    dte = pd.read_csv(os.path.join(BASE, "test", f"{tbl}.csv"))
    nsubj = df["USUBJID"].nunique()
    print(f"\n{tbl}: train={df.shape}, n_subj={nsubj} ({nsubj/len(tr):.1%}), test={dte.shape}")
    print(f"  cols={list(df.columns)}")
    na_map = {k: round(float(v), 3) for k, v in df.isna().mean().items() if v > 0}
    if na_map:
        print(f"  na_rates={na_map}")
    rows_per_subj = df.groupby("USUBJID").size()
    print(f"  rows/subj (among present): min={rows_per_subj.min()}, med={rows_per_subj.median():.1f}, max={rows_per_subj.max()}")
    for c in df.columns:
        if c == "USUBJID":
            continue
        if df[c].nunique(dropna=True) <= 8:
            vc = {str(k): int(v) for k, v in df[c].value_counts(dropna=False).items()}
            print(f"    {c}: {vc}")
        else:
            print(
                f"    {c}: min={df[c].min()}, p1={df[c].quantile(0.01):.1f}, "
                f"p5={df[c].quantile(0.05):.1f}, med={df[c].median():.1f}, "
                f"p95={df[c].quantile(0.95):.1f}, p99={df[c].quantile(0.99):.1f}, max={df[c].max()}"
            )

print("\n--- Placeholder test core rows ---")
print(te[core].to_string())

print("\n--- Sample submission ---")
print(sub.head(10).to_string())
