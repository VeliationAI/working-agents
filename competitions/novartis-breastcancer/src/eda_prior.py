import os
import numpy as np
import pandas as pd

base = os.path.join(os.path.dirname(__file__), "..", "data")
tr = pd.read_csv(f"{base}/train.csv")
T, E = tr["PROGRESSDAY"].values, tr["PROGRESS"].values

def ci(s, mask=None):
    s = np.asarray(s, dtype=float)
    m = np.isfinite(s) if mask is None else (np.isfinite(s) & mask)
    t, e, s = T[m], E[m], s[m]
    if len(t) < 20 or e.sum() < 5:
        return np.nan
    ev = np.where(e == 1)[0]
    c = ti = p = 0.0
    for i in ev:
        comp = (t[i] < t) | ((t[i] == t) & (e == 0))
        cnt = comp.sum()
        if cnt == 0:
            continue
        p += cnt
        d = s[i] - s[comp]
        c += (d > 0).sum()
        ti += (d == 0).sum()
    return (c + 0.5 * ti) / p

print("=== AGEGROUP ===")
for g in sorted(tr["AGEGROUP"].unique()):
    m = tr["AGEGROUP"] == g
    print(f"  AGEGROUP={g}: n={m.sum():3d}, ev_rate={E[m].mean():.3f}, med_T_ev={np.median(T[m&(E==1)]):.0f}, med_T_cen={np.median(T[m&(E==0)]):.0f}")

print("=== HISTGRAD (clean 99->NaN) ===")
hg = tr["HISTGRAD"].replace(99, np.nan)
print(f"  C(clean): {ci(hg):.4f}")
for g in sorted(hg.dropna().unique()):
    m = hg == g
    print(f"  G={int(g)}: n={m.sum():3d}, ev_rate={E[m].mean():.3f}, med_T_ev={np.median(T[m&(E==1)]) if (m&(E==1)).any() else np.nan:.0f}")

print("=== PriorMED ===")
pm = pd.read_csv(f"{base}/train/PriorMED.csv")
has_pm = tr["USUBJID"].isin(pm["USUBJID"]).astype(float)
print(f"  has_pm: n={int(has_pm.sum())}, C={ci(has_pm):.4f}")
for v in sorted(pm["PTMEDNAM"].dropna().unique()):
    s = tr["USUBJID"].isin(pm[pm["PTMEDNAM"] == v]["USUBJID"]).astype(float)
    print(f"  PTMEDNAM={int(v)}: n={int(s.sum())}, ev_rate={E[s==1].mean():.3f}, C={ci(s):.4f}")
for rval, rname in [(1, "prog_disc"), (2, "nonprog_disc")]:
    s = tr["USUBJID"].isin(pm[pm["PTMEDREAS"] == rval]["USUBJID"]).astype(float)
    print(f"  REAS={rval} ({rname}): n={int(s.sum())}, ev_rate={E[s==1].mean():.3f}, C={ci(s):.4f}")
for bval, bname in [(1, "CR"), (2, "PR"), (3, "SD"), (4, "PD")]:
    s = tr["USUBJID"].isin(pm[pm["PTMEDBRESP"] == bval]["USUBJID"]).astype(float)
    print(f"  BRESP={bval} ({bname}): n={int(s.sum())}, ev_rate={E[s==1].mean():.3f}, C={ci(s):.4f}")
recent_end = pm.groupby("USUBJID")["PTMEDENDDAY"].max()
aligned_end = tr[["USUBJID"]].merge(recent_end.rename("v"), on="USUBJID", how="left")["v"]
print(f"  last_pm_endday (among present): C={ci(aligned_end):.4f}")
for thr in [-365, -730, -1825, 0]:
    r = (aligned_end >= thr).astype(float)
    print(f"  last_pm_end >= {thr}: n={int(r.sum())}, ev_rate={E[r==1].mean():.3f}, C={ci(r):.4f}")
for setv in [1, 2, 3]:
    s = tr["USUBJID"].isin(pm[pm["PTMEDSET"] == setv]["USUBJID"]).astype(float)
    print(f"  PTMEDSET={setv}: n={int(s.sum())}, ev_rate={E[s==1].mean():.3f}, C={ci(s):.4f}")
# Ongoing prior med (start present, end NaN)
ongoing = tr["USUBJID"].isin(pm[pm["PTMEDSTARTDAY"].notna() & pm["PTMEDENDDAY"].isna()]["USUBJID"]).astype(float)
print(f"  ongoing_pm (end NaN): n={int(ongoing.sum())}, ev_rate={E[ongoing==1].mean():.3f}, C={ci(ongoing):.4f}")

print("=== PriorRAD ===")
pr = pd.read_csv(f"{base}/train/PriorRAD.csv")
has_pr = tr["USUBJID"].isin(pr["USUBJID"]).astype(float)
print(f"  has_pr: n={int(has_pr.sum())}, C={ci(has_pr):.4f}")
for setv in [1, 2, 3]:
    s = tr["USUBJID"].isin(pr[pr["RADIOSET"] == setv]["USUBJID"]).astype(float)
    print(f"  RADIOSET={setv}: n={int(s.sum())}, ev_rate={E[s==1].mean():.3f}, C={ci(s):.4f}")
for loc in [1, 2, 3, 4, 6]:
    s = tr["USUBJID"].isin(pr[pr["RADIOLOC"] == loc]["USUBJID"]).astype(float)
    if s.sum() >= 3:
        print(f"  RADIOLOC={loc}: n={int(s.sum())}, ev_rate={E[s==1].mean():.3f}, C={ci(s):.4f}")

print("=== PriorSUR ===")
ps = pd.read_csv(f"{base}/train/PriorSUR.csv")
has_ps = tr["USUBJID"].isin(ps["USUBJID"]).astype(float)
print(f"  has_ps: n={int(has_ps.sum())}, C={ci(has_ps):.4f}")
for rv in [0, 1, 98, 99]:
    s = tr["USUBJID"].isin(ps[ps["SURGERYRESIDIS"] == rv]["USUBJID"]).astype(float)
    print(f"  resid={rv}: n={int(s.sum())}, ev_rate={E[s==1].mean():.3f}, C={ci(s):.4f}")

print("=== De novo vs DFI ===")
dfi = -tr["STAGEINITDAY"]
rec_mask = (tr["STAGEINIT"] < 8).values
print(f"  DFI (all, -log1p): C={ci(-np.log1p(np.maximum(dfi, 0))):.4f}")
print(f"  DFI (recurrent only, -log1p): C={ci(-np.log1p(np.maximum(dfi, 0)), mask=rec_mask):.4f}")
for name, m in [
    ("de_novo (stage 8)", tr["STAGEINIT"] == 8),
    ("early_relapse (<2y)", (tr["STAGEINIT"] < 8) & (dfi < 730)),
    ("mid_relapse (2-5y)", (tr["STAGEINIT"] < 8) & (dfi >= 730) & (dfi < 1825)),
    ("late_relapse (5-10y)", (tr["STAGEINIT"] < 8) & (dfi >= 1825) & (dfi < 3650)),
    ("vlate_relapse (>=10y)", (tr["STAGEINIT"] < 8) & (dfi >= 3650)),
]:
    print(f"  {name:24s}: n={m.sum():3d}, ev_rate={E[m].mean():.3f}, med_T_ev={np.median(T[m&(E==1)]):.0f}")

print("=== Derived VS / QoL ===")
vs = pd.read_csv(f"{base}/train/VS.csv").sort_values(["USUBJID", "VSTESTDAY"])
vs["BMI"] = vs["WEIGHT"] / (vs["HEIGHT"] / 100.0) ** 2
vs["PP"] = vs["SYSBP"] - vs["DIABP"]
vs["MAP"] = (vs["SYSBP"] + 2 * vs["DIABP"]) / 3.0
vs["SHOCK"] = vs["HRTRATE"] / vs["SYSBP"]
for col in ["BMI", "PP", "MAP", "SHOCK"]:
    g = vs.dropna(subset=[col]).groupby("USUBJID")[col].last()
    a = tr[["USUBJID"]].merge(g.rename("v"), on="USUBJID", how="left")["v"]
    print(f"  {col}_last: C={ci(a):.4f}")
w = vs.dropna(subset=["WEIGHT"]).groupby("USUBJID")["WEIGHT"]
wpct = (w.last() - w.first()) / w.first()
a = tr[["USUBJID"]].merge(wpct.rename("v"), on="USUBJID", how="left")["v"]
print(f"  weight_pct_change: C={ci(a):.4f}")
