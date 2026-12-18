import os, sys, time, warnings
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold
import torch
import torch.nn as nn
import xgboost as xgb
from catboost import CatBoostRegressor, Pool

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
torch.set_num_threads(2)
warnings.filterwarnings("ignore")

BASE = r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\novartis-breastcancer"
sys.path.insert(0, os.path.join(BASE, "src"))
sys.path.insert(0, os.path.join(BASE, "notebooks", "sub2"))
import novartis_sub2 as s2
from features import build_features as bf_full, make_domain_proxies
from metrics import concordance_index, make_repeated_stratified_splits, to_zscore

DATA_DIR = os.path.join(BASE, "data")
feat_tr, main_tr = s2.build_features(DATA_DIR, "train")
feat_tr = s2.add_v3_features(feat_tr, main_tr, DATA_DIR, "train")
feat_full, _, _ = bf_full(DATA_DIR, "train")
T = main_tr["PROGRESSDAY"].to_numpy(float)
E = main_tr["PROGRESS"].to_numpy(int)
proxies = make_domain_proxies(main_tr, feat_full)
nonconst = set(c for c in feat_tr.columns if feat_tr[c].nunique(dropna=True) > 1)
nonconst_f = set(c for c in feat_full.columns if feat_full[c].nunique(dropna=True) > 1)

def uniq(lst, nc=nonconst):
    return [c for c in dict.fromkeys(lst) if c in nc]

cnt_cols = {"sae_count_log", "ctc_count_log", "mh_count_log", "cm_count_log", "cm_mh_ratio", "cm_minus_mh_log", "sae_ctc_ratio"}
v3_clin = [c for c in feat_tr.columns if c.startswith(("v3_last_et","v3_et_","v3_ch_","v3_pr_","v3_ecog_"))]
v3_med = [c for c in feat_tr.columns if c.startswith("v3_") and c.endswith("_bin")]
from exp5_aft_and_kmodels import get_feature_sets
fsets = get_feature_sets(feat_full)
fs_nocnt = uniq([c for c in fsets["qol"] if c not in cnt_cols] + v3_clin)
fs_tnoecg = uniq([c for c in fsets["noecg"] if c not in cnt_cols] + v3_clin)
fs_qolv3 = uniq(fsets["qol"] + v3_clin + v3_med)
ecg_shared = uniq([c for c in feat_tr.columns if ((c.startswith("ecg_") and not any(x in c for x in ("qrs","pr_","n_rows","last_day"))) or c.startswith("v3_ecg_"))])

# Full modality columns for heavy-L2 late-fusion experts
vs_all = uniq([c for c in feat_full.columns if any(c.startswith(p) for p in ("sbp_","dbp_","pp_","map_","hr_","pooled_","shock_","wt_","bmi_","ht_"))], nonconst_f)
qol_all = uniq([c for c in feat_full.columns if any(c.startswith(p) for p in ("qs1_","qs2_","qol_")) and c != "qs1_n_rows"], nonconst_f)
med_all = uniq([c for c in feat_full.columns if c.startswith(("MHSOC_","MHHLG_","CTCSOC_","CTCHLG_","SAESOC_")) and (feat_full[c]>0).sum()>=20], nonconst_f)
print(f"nocnt={len(fs_nocnt)}, ecg={len(ecg_shared)}, vs_all={len(vs_all)}, qol_all={len(qol_all)}, med_all={len(med_all)}", flush=True)

splits = make_repeated_stratified_splits(T, E, n_splits=5, n_repeats=4, seed=42)
flat = [(r, ti, vi) for r, fl in enumerate(splits) for ti, vi in fl]

# Load exp10b anchor for correlation & gain checks
e10 = np.load(os.path.join(BASE, "models", "exp10b_oofs_4x5.npz"))
def rank01(x): return (rankdata(x) - 0.5) / len(x)
anchor = rank01(e10["aft_qolv3"]) * 0.45 + rank01(e10["kaft_p2_qolv3"]) * 0.45 + rank01(e10["exp_ecg_a30"]) * 0.10

def prep(df, ti, vi, cols):
    Xtr, Xva, _ = s2.preprocess_fold(df.iloc[ti], df.iloc[vi], df.iloc[:1], cols, "std", 0.01)
    return Xtr, Xva

def show(nm, v, dt):
    v = to_zscore(v)
    r = np.corrcoef(anchor, v)[0, 1]
    ca = concordance_index(T, E, v)
    cr = concordance_index(T[proxies["rct_elig"]], E[proxies["rct_elig"]], v[proxies["rct_elig"]])
    cc = concordance_index(T[proxies["complete"]], E[proxies["complete"]], v[proxies["complete"]])
    cn = concordance_index(T[proxies["rct_nsai"]], E[proxies["rct_nsai"]], v[proxies["rct_nsai"]])
    cy = concordance_index(T[proxies["young_premeno"]], E[proxies["young_premeno"]], v[proxies["young_premeno"]])
    cf = concordance_index(T[proxies["fulvestrant"]], E[proxies["fulvestrant"]], v[proxies["fulvestrant"]])
    # Best blend gain on top of anchor
    b_w, b_c = 0.0, concordance_index(T, E, anchor)
    for w in [0.04, 0.08, 0.12, 0.20, 0.30]:
        c = concordance_index(T, E, (1-w)*rank01(anchor) + w*rank01(v))
        if c > b_c:
            b_c, b_w = c, w
    print(f"  {nm:26s} | r={r:.3f} | all={ca:.4f} rct={cr:.4f} cmp={cc:.4f} nsai={cn:.4f} yng={cy:.4f} fulv={cf:.4f} | +anc(w={b_w:.2f})={b_c:.4f} ({b_c-concordance_index(T,E,anchor):+.4f}) [{dt:.1f}s]", flush=True)

show("ANCHOR (e10 LIN+10ECG)", anchor, 0.0)
oofs = {}

# 1. Heavy-L2 Modality Experts (VS, QoL, ECG, MedDRA)
print("\n=== 1. Heavy-L2 Multi-View Experts ===", flush=True)
for nm, df, cols, a in [
    ("exp_ecg_a50", feat_tr, ecg_shared, 50.0),
    ("exp_ecg_a100", feat_tr, ecg_shared, 100.0),
    ("exp_vs_a30", feat_full, vs_all, 30.0),
    ("exp_vs_a80", feat_full, vs_all, 80.0),
    ("exp_qol_a30", feat_full, qol_all, 30.0),
    ("exp_qol_a80", feat_full, qol_all, 80.0),
    ("exp_med_a60", feat_full, med_all, 60.0),
    ("exp_med_a150", feat_full, med_all, 150.0),
]:
    t0 = time.time()
    reps = np.zeros((4, len(T)))
    for r, ti, vi in flat:
        Xtr, Xva = prep(df, ti, vi, cols)
        w = s2.fit_aft_ridge(Xtr, T[ti], E[ti], "logistic", a, 99.0)
        reps[r, vi] = Xva @ w
    v = np.mean([to_zscore(reps[r]) for r in range(4)], axis=0)
    oofs[nm] = v
    show(nm, v, time.time()-t0)

# 2. Inner-OOF Residual-Boosted CatBoost SurvivalAft & XGBoost Cox!
print("\n=== 2. Residual-Boosted GBDT (baseline = inner-OOF Log-Logistic AFT) ===", flush=True)
t0 = time.time()
reps_cb = np.zeros((4, len(T)))
reps_xgb = np.zeros((4, len(T)))
reps_lin = np.zeros((4, len(T)))
for fi, (r, ti, vi) in enumerate(flat):
    Tt, Et = T[ti], E[ti]
    Xtr, Xva = prep(feat_tr, ti, vi, fs_nocnt)
    # Fit inner 4-fold OOF linear AFT (in log(T-99) time space for CB baseline!)
    oof_in = np.zeros(len(ti))
    skf_in = StratifiedKFold(n_splits=4, shuffle=True, random_state=700 + fi)
    for iti, ivi in skf_in.split(Xtr, Et):
        wi = s2.fit_aft_ridge(Xtr[iti], Tt[iti], Et[iti], "logistic", 0.6, 99.0)
        p = Xtr[ivi] @ wi
        oof_in[ivi] = p
    wfull = s2.fit_aft_ridge(Xtr, Tt, Et, "logistic", 0.6, 99.0)
    pva_lin = Xva @ wfull
    reps_lin[r, vi] = pva_lin
    # Standardize risk to moderate baseline magnitude (CB SurvivalAft predicts log-time = -risk)
    mu_r, sd_r = oof_in.mean(), oof_in.std() + 1e-8
    z_in = (oof_in - mu_r) / sd_r
    z_va = (pva_lin - mu_r) / sd_r

    # XGB Cox with base_margin = 0.6 * z (log-hazard offset!)
    Rt_tr = feat_tr.iloc[ti][fs_tnoecg].to_numpy(float)
    Rt_va = feat_tr.iloc[vi][fs_tnoecg].to_numpy(float)
    y_cox = np.where(Et == 1, Tt, -Tt)
    dtr = xgb.DMatrix(Rt_tr, label=y_cox, base_margin=0.6 * z_in)
    dva = xgb.DMatrix(Rt_va, base_margin=0.6 * z_va)
    bst = xgb.train({
        "objective": "survival:cox", "max_depth": 2, "min_child_weight": 20,
        "lambda": 50.0, "alpha": 2.0, "subsample": 0.75, "colsample_bytree": 0.30,
        "eta": 0.015, "tree_method": "hist", "nthread": 4, "seed": 42 + fi, "verbosity": 0,
    }, dtr, num_boost_round=180)
    reps_xgb[r, vi] = np.log(np.maximum(bst.predict(dva), 1e-12))

    # CatBoost SurvivalAft (Normal, scale=1.0) with baseline = log(median_T) - 0.55 * z
    ts = np.maximum(Tt - 99.0, 1.0)
    y_aft = np.column_stack([ts, np.where(Et == 1, ts, -1.0)])
    base0 = np.log(np.median(ts))
    ptr = Pool(Rt_tr, label=y_aft, baseline=base0 - 0.55 * z_in)
    pva = Pool(Rt_va, baseline=base0 - 0.55 * z_va)
    cb = CatBoostRegressor(
        loss_function="SurvivalAft:dist=Normal;scale=1.0", iterations=220,
        depth=3, learning_rate=0.018, l2_leaf_reg=80.0, rsm=0.35,
        subsample=0.75, bootstrap_type="Bernoulli", random_seed=42 + fi,
        thread_count=4, verbose=0, allow_writing_files=False,
    ).fit(ptr)
    reps_cb[r, vi] = -cb.predict(pva)

for nm, reps in [("res_lin_base", reps_lin), ("res_xgb_cox", reps_xgb), ("res_cb_aft", reps_cb)]:
    v = np.mean([to_zscore(reps[r]) for r in range(4)], axis=0)
    oofs[nm] = v
    show(nm, v, time.time()-t0)

# 3. PyTorch Residual Log-Logistic AFT + RankNet MLP
print("\n=== 3. PyTorch Residual AFT-MLP (3-seed bag per fold) ===", flush=True)
class ResAFTNet(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.lin = nn.Linear(d, 1)
        self.net = nn.Sequential(
            nn.Dropout(0.35),
            nn.Linear(d, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Dropout(0.55),
            nn.Linear(64, 32),
            nn.LayerNorm(32),
            nn.SiLU(),
            nn.Dropout(0.45),
            nn.Linear(32, 1),
        )
        self.log_s = nn.Parameter(torch.tensor(0.0))
        self.res_scale = nn.Parameter(torch.tensor(0.3))
    def forward(self, x):
        return (self.lin(x) + self.res_scale * self.net(x)).squeeze(-1)

def fit_aft_mlp(Xtr, Tt, Et, Xva, seed=42, epochs=65):
    torch.manual_seed(seed)
    np.random.seed(seed)
    xt = torch.tensor(Xtr, dtype=torch.float32)
    xv = torch.tensor(Xva, dtype=torch.float32)
    yt = torch.tensor(np.log(np.maximum(Tt - 99.0, 1.0)), dtype=torch.float32)
    et = torch.tensor(Et, dtype=torch.float32)
    model = ResAFTNet(Xtr.shape[1])
    opt = torch.optim.AdamW([
        {"params": model.lin.parameters(), "lr": 0.015, "weight_decay": 0.15},
        {"params": model.net.parameters(), "lr": 0.008, "weight_decay": 0.08},
        {"params": [model.log_s, model.res_scale], "lr": 0.01, "weight_decay": 0.0},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    preds_swa = []
    for ep in range(epochs):
        model.train()
        xn = xt + 0.12 * torch.randn_like(xt)
        risk = model(xn)  # higher risk = shorter log-time
        s = torch.exp(model.log_s).clamp(0.2, 5.0)
        z = (yt + risk) / s
        # Log-logistic AFT NLL: event -> log(s) - z + 2*softplus(z); censored -> softplus(z)
        sp = torch.nn.functional.softplus(z)
        nll = (et * (torch.log(s) - z + 2.0 * sp) + (1.0 - et) * sp).mean()
        opt.zero_grad(); nll.backward(); opt.step(); sched.step()
        if ep >= epochs - 15 and ep % 3 == 0:
            model.eval()
            with torch.no_grad():
                preds_swa.append(model(xv).numpy())
    return np.mean(preds_swa, axis=0)

t0 = time.time()
reps_mlp = np.zeros((4, len(T)))
for fi, (r, ti, vi) in enumerate(flat):
    Xtr, Xva = prep(feat_tr, ti, vi, fs_nocnt)
    p = np.mean([fit_aft_mlp(Xtr, T[ti], E[ti], Xva, seed=100*s + fi) for s in range(2)], axis=0)
    reps_mlp[r, vi] = p
v_mlp = np.mean([to_zscore(reps_mlp[r]) for r in range(4)], axis=0)
oofs["aft_res_mlp"] = v_mlp
show("aft_res_mlp (2-seed SWA)", v_mlp, time.time()-t0)

# 4. RCT-Propensity-Weighted Log-Logistic AFT
print("\n=== 4. RCT-Propensity-Weighted AFT (1.8x weight on rct_elig) ===", flush=True)
from scipy.optimize import minimize
def fit_aft_weighted(X, times, events, sw, alpha=0.6, shift=99.0):
    y = np.log(np.maximum(times - shift, 1.0))
    n, p = X.shape
    sw = sw / sw.mean()
    def obj(params):
        w, b, ls = params[:p], params[p], params[p+1]
        s = np.exp(np.clip(ls, -3.0, 3.0))
        z = (y - b + X @ w) / s
        sp = np.logaddexp(0.0, z)
        sig = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        loss = np.sum(sw * (events * (np.log(s) - z + 2.0 * sp) + (1.0 - events) * sp)) / n + 0.5 * alpha * np.dot(w, w)
        dz = sw * (events * (-1.0 + 2.0 * sig) + (1.0 - events) * sig) / (n * s)
        gw = X.T @ dz + alpha * w
        gb = -np.sum(dz)
        gls = np.sum(sw * events) / n - np.sum(dz * (y - b + X @ w))
        return loss, np.r_[gw, gb, gls]
    res = minimize(obj, np.zeros(p + 2), jac=True, method="L-BFGS-B")
    return res.x[:p]

t0 = time.time()
sw_rct = np.where(proxies["rct_elig"], 1.8, 1.0)
reps_w = np.zeros((4, len(T)))
for r, ti, vi in flat:
    Xtr, Xva = prep(feat_tr, ti, vi, fs_nocnt)
    w = fit_aft_weighted(Xtr, T[ti], E[ti], sw_rct[ti], alpha=0.6)
    reps_w[r, vi] = Xva @ w
v_w = np.mean([to_zscore(reps_w[r]) for r in range(4)], axis=0)
oofs["aft_rct_weighted"] = v_w
show("aft_rct_weighted (1.8x)", v_w, time.time()-t0)

np.savez(os.path.join(BASE, "models", "exp12_oofs_4x5.npz"), **oofs)
print("Done!", flush=True)
