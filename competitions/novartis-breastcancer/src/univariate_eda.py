import os
import numpy as np
import pandas as pd

BASE = os.path.join(os.path.dirname(__file__), "..", "data")
tr = pd.read_csv(os.path.join(BASE, "train.csv"))

def c_index(times, events, scores):
    """Exact Harrell's C-index matching lifelines.utils.concordance_index(times, -scores, events).
    Higher score = higher risk (shorter survival time).
    """
    t = np.asarray(times, dtype=np.float64)
    e = np.asarray(events, dtype=np.int32)
    s = np.asarray(scores, dtype=np.float64)
    mask = np.isfinite(s)
    t, e, s = t[mask], e[mask], s[mask]
    n = len(t)
    if n < 2 or e.sum() == 0:
        return 0.5
    # Vectorized over event subjects
    ev_idx = np.where(e == 1)[0]
    concordant = 0.0
    tied = 0.0
    permissible = 0
    for i in ev_idx:
        comp = (t[i] < t) | ((t[i] == t) & (e == 0))
        cnt = int(comp.sum())
        if cnt == 0:
            continue
        permissible += cnt
        diff = s[i] - s[comp]
        concordant += float((diff > 0).sum())
        tied += float((diff == 0).sum())
    return (concordant + 0.5 * tied) / permissible if permissible > 0 else 0.5

T = tr["PROGRESSDAY"].values
E = tr["PROGRESS"].values

# Quick sanity checks
print("All zeros C-index:", c_index(T, E, np.zeros_like(T)))
print("Oracle -T C-index:", c_index(T, E, -T))
print("Anti-oracle +T C-index:", c_index(T, E, T))

rows = []
for c in tr.columns:
    if c in ("USUBJID", "PROGRESS", "PROGRESSDAY"):
        continue
    vals = tr[c].values.astype(np.float64)
    if np.nanstd(vals) < 1e-12:
        continue
    ci_raw = c_index(T, E, vals)
    ci_z = c_index(T, E, np.nan_to_num(vals, nan=0.0))
    rows.append((c, tr[c].isna().mean(), (np.nan_to_num(vals) != 0).sum(), ci_raw, ci_z, max(abs(ci_raw - 0.5), abs(ci_z - 0.5))))

df_uni = pd.DataFrame(rows, columns=["col", "na_rate", "nnz", "ci_obs", "ci_fill0", "strength"])
print("\n=== Top 40 Univariate Features (train.csv) ===")
print(df_uni.sort_values("strength", ascending=False).head(40).to_string(index=False))

# Check METALOC combinations
print("\n=== METALOC breakdown ===")
for i in range(1, 7):
    c = f"METALOC{i}"
    m = tr[c] == 1
    print(f"{c}: n={m.sum():3d}, ev_rate={E[m].mean():.3f}, med_T_ev={np.median(T[m & (E==1)]) if (m&(E==1)).any() else np.nan:.0f}, C={c_index(T,E,m.astype(float)):.4f}")
n_meta = tr[[f"METALOC{i}" for i in range(1, 7)]].sum(axis=1)
print(f"n_meta: C={c_index(T,E,n_meta.values):.4f}, vc={n_meta.value_counts().sort_index().to_dict()}")
bone_only = (tr["METALOC2"] == 1) & (n_meta == 1)
print(f"bone_only (METALOC2 only): n={bone_only.sum()}, ev_rate={E[bone_only].mean():.3f}, C={c_index(T,E,bone_only.astype(float)):.4f}")

# Check AEACNRIB
print("\n=== AEACNRIB breakdown ===")
for v in [np.nan, 1.0, 2.0]:
    m = tr["AEACNRIB"].isna() if pd.isna(v) else (tr["AEACNRIB"] == v)
    print(f"AEACNRIB={v}: n={m.sum():3d}, ev_rate={E[m].mean():.3f}, med_T={np.median(T[m]):.0f}")

# Check THERAPY
print("\n=== THERAPY breakdown ===")
for i in range(1, 5):
    c = f"THERAPY{i}"
    m = tr[c] == 1
    print(f"{c}: n={m.sum():3d}, ev_rate={E[m].mean():.3f}, C={c_index(T,E,m.astype(float)):.4f}")

# Check STAGEINIT & de novo
print("\n=== STAGEINIT breakdown ===")
denovo = (tr["STAGEINIT"] == 8).astype(float)
print(f"de_novo (STAGEINIT==8): n={int(denovo.sum())}, ev_rate={E[denovo==1].mean():.3f} vs {E[denovo==0].mean():.3f}, C={c_index(T,E,denovo):.4f}")
for s in sorted(tr["STAGEINIT"].dropna().unique()):
    m = tr["STAGEINIT"] == s
    print(f"  STAGEINIT={int(s)}: n={m.sum():3d}, ev_rate={E[m].mean():.3f}")

# Check CMATC active cols vs CMCOUNT
cmatc = [c for c in tr.columns if c.startswith("CMATC_") and tr[c].sum() > 0]
print(f"\nActive CMATC cols ({len(cmatc)}): {cmatc}")
print("Sum(CMATC_) vs CMCOUNT correlation:", np.corrcoef(tr[cmatc].sum(axis=1), tr["CMCOUNT"])[0, 1])
print("Mean CMCOUNT:", tr["CMCOUNT"].mean(), "Mean sum(CMATC_):", tr[cmatc].sum(axis=1).mean())
