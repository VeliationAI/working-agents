import warnings
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.linear_model import Ridge, LogisticRegression, ElasticNet
from sklearn.kernel_ridge import KernelRidge
from sklearn.svm import SVR
from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor
from sklearn.preprocessing import QuantileTransformer, RobustScaler
from sklearn.decomposition import TruncatedSVD
import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostRegressor

from metrics import (
    kaplan_meier_risk_target,
    nelson_aalen_risk_target,
    expected_rank_survival_target,
    breslow_martingale_target,
)

warnings.filterwarnings("ignore")


def preprocess_fold(
    X_tr_df, X_va_df, X_te_df=None, cols=None,
    clip_q=0.01, clip_z=5.0, impute="median", scale="std",
    add_miss_flags=False, svd_blocks=None, seed=42
):
    """Leak-free fold preprocessing supporting std / robust / rankgauss + optional SVD blocks."""
    tr_sub = X_tr_df[cols] if cols is not None else X_tr_df
    va_sub = X_va_df[cols] if cols is not None else X_va_df
    te_sub = (X_te_df[cols] if cols is not None else X_te_df) if X_te_df is not None else None

    X_tr = tr_sub.to_numpy(dtype=np.float64, copy=True)
    X_va = va_sub.to_numpy(dtype=np.float64, copy=True)
    X_te = te_sub.to_numpy(dtype=np.float64, copy=True) if te_sub is not None else None

    if impute == "none":
        if svd_blocks:
            for bcols, n_comp in svd_blocks:
                if len(bcols) <= 1:
                    continue
                k = min(n_comp, len(bcols) - 1, X_tr.shape[0] - 1)
                if k < 1:
                    continue
                svd = TruncatedSVD(n_components=k, random_state=seed)
                Z_tr = np.nan_to_num(X_tr_df[bcols].to_numpy(float), nan=0.0)
                Z_va = np.nan_to_num(X_va_df[bcols].to_numpy(float), nan=0.0)
                X_tr = np.hstack([X_tr, svd.fit_transform(Z_tr)])
                X_va = np.hstack([X_va, svd.transform(Z_va)])
                if X_te is not None:
                    Z_te = np.nan_to_num(X_te_df[bcols].to_numpy(float), nan=0.0)
                    X_te = np.hstack([X_te, svd.transform(Z_te)])
        return X_tr, X_va, X_te

    miss_tr = ~np.isfinite(X_tr)
    miss_va = ~np.isfinite(X_va)
    miss_te = ~np.isfinite(X_te) if X_te is not None else None

    if clip_q is not None and clip_q > 0:
        lo = np.nanquantile(X_tr, clip_q, axis=0)
        hi = np.nanquantile(X_tr, 1.0 - clip_q, axis=0)
        lo = np.where(np.isfinite(lo), lo, -1e9)
        hi = np.where(np.isfinite(hi), hi, 1e9)
        X_tr = np.where(miss_tr, np.nan, np.clip(X_tr, lo, hi))
        X_va = np.where(miss_va, np.nan, np.clip(X_va, lo, hi))
        if X_te is not None:
            X_te = np.where(miss_te, np.nan, np.clip(X_te, lo, hi))

    med = np.nanmedian(X_tr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    X_tr = np.where(miss_tr, med, X_tr)
    X_va = np.where(miss_va, med, X_va)
    if X_te is not None:
        X_te = np.where(miss_te, med, X_te)

    if scale == "rankgauss":
        # Apply RankGauss only to continuous columns (>8 unique values); standardize the rest
        nu = np.array([len(np.unique(X_tr[:, j])) for j in range(X_tr.shape[1])])
        cont = nu > 8
        if cont.any():
            qt = QuantileTransformer(n_quantiles=min(200, len(X_tr)), output_distribution="normal", random_state=seed)
            X_tr[:, cont] = qt.fit_transform(X_tr[:, cont])
            X_va[:, cont] = qt.transform(X_va[:, cont])
            if X_te is not None:
                X_te[:, cont] = qt.transform(X_te[:, cont])

    if svd_blocks:
        for bcols, n_comp in svd_blocks:
            if len(bcols) <= 1:
                continue
            k = min(n_comp, len(bcols) - 1, X_tr.shape[0] - 1)
            if k < 1:
                continue
            svd = TruncatedSVD(n_components=k, random_state=seed)
            Z_tr = np.nan_to_num(X_tr_df[bcols].to_numpy(float), nan=0.0)
            Z_va = np.nan_to_num(X_va_df[bcols].to_numpy(float), nan=0.0)
            X_tr = np.hstack([X_tr, svd.fit_transform(Z_tr)])
            X_va = np.hstack([X_va, svd.transform(Z_va)])
            if X_te is not None:
                Z_te = np.nan_to_num(X_te_df[bcols].to_numpy(float), nan=0.0)
                X_te = np.hstack([X_te, svd.transform(Z_te)])

    if add_miss_flags:
        mr = miss_tr.mean(axis=0)
        keep_m = (mr >= 0.05) & (mr <= 0.95)
        if keep_m.any():
            X_tr = np.hstack([X_tr, miss_tr[:, keep_m].astype(np.float64)])
            X_va = np.hstack([X_va, miss_va[:, keep_m].astype(np.float64)])
            if X_te is not None:
                X_te = np.hstack([X_te, miss_te[:, keep_m].astype(np.float64)])

    if scale in ("std", "rankgauss", True):
        mu = X_tr.mean(axis=0)
        sd = X_tr.std(axis=0)
        sd = np.where(sd > 1e-8, sd, 1.0)
        X_tr = (X_tr - mu) / sd
        X_va = (X_va - mu) / sd
        if clip_z is not None:
            X_tr = np.clip(X_tr, -clip_z, clip_z)
            X_va = np.clip(X_va, -clip_z, clip_z)
        if X_te is not None:
            X_te = (X_te - mu) / sd
            if clip_z is not None:
                X_te = np.clip(X_te, -clip_z, clip_z)
    elif scale == "robust":
        rs = RobustScaler()
        X_tr = np.clip(rs.fit_transform(X_tr), -clip_z, clip_z)
        X_va = np.clip(rs.transform(X_va), -clip_z, clip_z)
        if X_te is not None:
            X_te = np.clip(rs.transform(X_te), -clip_z, clip_z)

    return X_tr, X_va, X_te


class CoxPHRidge:
    """Exact Breslow Cox PH with scalar or per-feature L2 penalty."""

    def __init__(self, alpha=2.0, max_iter=250):
        self.alpha = alpha
        self.max_iter = int(max_iter)
        self.coef_ = None

    def fit(self, X, times, events):
        X = np.asarray(X, dtype=np.float64)
        t = np.asarray(times, dtype=np.float64)
        e = np.asarray(events, dtype=np.int32)
        order = np.argsort(-t, kind="mergesort")
        Xs, ts, es = X[order], t[order], e[order].astype(np.float64)
        _, p = Xs.shape
        n_ev = max(es.sum(), 1.0)

        _, inv, counts = np.unique(-ts, return_inverse=True, return_counts=True)
        group_end = np.cumsum(counts) - 1
        end_idx = group_end[inv]
        start_idx = (group_end - counts + 1)[inv]

        if np.ndim(self.alpha) == 0:
            avec = np.full(p, float(self.alpha), dtype=np.float64)
        else:
            avec = np.asarray(self.alpha, dtype=np.float64)

        def loss_and_grad(w):
            eta = np.clip(Xs @ w, -30.0, 30.0)
            exp_eta = np.exp(eta)
            denom = np.cumsum(exp_eta)[end_idx]
            nll = -np.sum(es * (eta - np.log(denom + 1e-30))) / n_ev
            loss = nll + 0.5 * np.sum(avec * w * w)
            rev_cum = np.cumsum((es / (denom + 1e-30))[::-1])[::-1]
            d_eta = (-es + exp_eta * rev_cum[start_idx]) / n_ev
            grad = Xs.T @ d_eta + avec * w
            return loss, grad

        res = minimize(
            loss_and_grad,
            np.zeros(p, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter, "ftol": 1e-10, "gtol": 1e-7},
        )
        self.coef_ = res.x
        return self

    def predict(self, X):
        return np.asarray(X, dtype=np.float64) @ self.coef_


class PairwiseRankNetRidge:
    """Direct smooth Harrell's C-index (logistic pairwise ranking) with scalar/vector L2."""

    def __init__(self, alpha=1.0, max_iter=100, temp=1.0):
        self.alpha = alpha
        self.max_iter = int(max_iter)
        self.temp = float(temp)
        self.coef_ = None

    def fit(self, X, times, events):
        X = np.asarray(X, dtype=np.float64)
        t = np.asarray(times, dtype=np.float64)
        e = np.asarray(events, dtype=np.int32)
        n, p = X.shape
        ev_idx = np.where(e == 1)[0]
        comp_mask = ((t[ev_idx, None] < t[None, :]) | ((t[ev_idx, None] == t[None, :]) & (e[None, :] == 0))).astype(np.float32)
        inv_pairs = 1.0 / max(float(comp_mask.sum()), 1.0)
        temp = self.temp
        avec = np.full(p, float(self.alpha), dtype=np.float64) if np.ndim(self.alpha) == 0 else np.asarray(self.alpha, dtype=np.float64)

        def loss_and_grad(w):
            r = (X @ w * temp).astype(np.float32)
            diff = r[ev_idx, None] - r[None, :]
            loss = float(np.sum(np.logaddexp(0.0, -diff) * comp_mask, dtype=np.float64)) * inv_pairs + 0.5 * np.sum(avec * w * w)
            sig = expit(-diff) * comp_mask
            d_r = np.zeros(n, dtype=np.float64)
            d_r[ev_idx] -= sig.sum(axis=1, dtype=np.float64)
            d_r += sig.sum(axis=0, dtype=np.float64)
            grad = (X.T @ d_r) * (temp * inv_pairs) + avec * w
            return loss, grad

        res = minimize(
            loss_and_grad,
            np.zeros(p, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            options={"maxiter": self.max_iter, "ftol": 1e-8, "gtol": 1e-5},
        )
        self.coef_ = res.x
        return self

    def predict(self, X):
        return np.asarray(X, dtype=np.float64) @ self.coef_


class DiscreteTimeSurvivalLogReg:
    def __init__(self, n_bins=8, C=0.005):
        self.n_bins = int(n_bins)
        self.C = float(C)

    def fit(self, X, times, events):
        X = np.asarray(X, dtype=np.float64)
        t = np.asarray(times, dtype=np.float64)
        e = np.asarray(events, dtype=np.int32)
        edges = np.unique(np.quantile(t[e == 1], np.linspace(0, 1, self.n_bins + 1)[1:-1]))
        self.edges_ = edges
        k = len(edges) + 1
        b_idx = np.searchsorted(edges, t, side="right")
        rx, rb, ry = [], [], []
        for i in range(len(t)):
            bi = int(b_idx[i])
            for b in range(bi + 1):
                rx.append(i); rb.append(b); ry.append(1 if (b == bi and e[i] == 1) else 0)
        X_pp = np.hstack([X[rx], np.eye(k, dtype=np.float64)[rb]])
        self.clf_ = LogisticRegression(C=self.C, max_iter=300, solver="lbfgs").fit(X_pp, ry)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        n, k = len(X), len(self.edges_) + 1
        surv = np.ones((n, k), dtype=np.float64)
        cum = np.ones(n, dtype=np.float64)
        for b in range(k):
            b_oh = np.zeros((n, k), dtype=np.float64); b_oh[:, b] = 1.0
            cum = cum * (1.0 - self.clf_.predict_proba(np.hstack([X, b_oh]))[:, 1])
            surv[:, b] = cum
        return -surv.mean(axis=1)


def _get_target(kind, T, E):
    if kind == "km":
        return kaplan_meier_risk_target(T, E, censor_shift="exact")
    if kind == "na":
        return nelson_aalen_risk_target(T, E)
    if kind == "borda":
        return expected_rank_survival_target(T, E)
    if kind == "mart":
        return breslow_martingale_target(T, E)
    raise ValueError(kind)


def fit_predict_model(spec, X_tr_df, X_va_df, X_te_df, T_tr, E_tr, cols, seed=42):
    mtype = spec["type"]
    scale = spec.get("scale", "std")
    miss_flags = spec.get("miss_flags", False)
    svd_blocks = spec.get("svd_blocks", None)
    clip_q = spec.get("clip_q", 0.01)

    if mtype == "cox_ridge":
        X_tr, X_va, X_te = preprocess_fold(X_tr_df, X_va_df, X_te_df, cols, clip_q=clip_q, scale=scale, add_miss_flags=miss_flags, svd_blocks=svd_blocks, seed=seed)
        alpha = spec.get("alpha", 2.0)
        if "col_weights" in spec:
            cw = spec["col_weights"]
            avec = np.array([float(cw.get(c, 1.0)) * alpha for c in cols], dtype=np.float64)
            if X_tr.shape[1] > len(avec):
                extra_a = spec.get("extra_alpha_mult", 3.0) * alpha
                avec = np.concatenate([avec, np.full(X_tr.shape[1] - len(avec), extra_a)])
        else:
            avec = alpha
        m = CoxPHRidge(alpha=avec).fit(X_tr, T_tr, E_tr)
        return m.predict(X_va), (m.predict(X_te) if X_te is not None else None)

    if mtype == "rank_ridge":
        X_tr, X_va, X_te = preprocess_fold(X_tr_df, X_va_df, X_te_df, cols, clip_q=clip_q, scale=scale, add_miss_flags=miss_flags, svd_blocks=svd_blocks, seed=seed)
        alpha = spec.get("alpha", 1.0)
        if "col_weights" in spec:
            cw = spec["col_weights"]
            avec = np.array([float(cw.get(c, 1.0)) * alpha for c in cols], dtype=np.float64)
            if X_tr.shape[1] > len(avec):
                avec = np.concatenate([avec, np.full(X_tr.shape[1] - len(avec), spec.get("extra_alpha_mult", 3.0) * alpha)])
        else:
            avec = alpha
        m = PairwiseRankNetRidge(alpha=avec, temp=spec.get("temp", 1.0)).fit(X_tr, T_tr, E_tr)
        return m.predict(X_va), (m.predict(X_te) if X_te is not None else None)

    if mtype == "dt_logreg":
        X_tr, X_va, X_te = preprocess_fold(X_tr_df, X_va_df, X_te_df, cols, clip_q=clip_q, scale=scale, add_miss_flags=miss_flags, svd_blocks=svd_blocks, seed=seed)
        m = DiscreteTimeSurvivalLogReg(n_bins=spec.get("n_bins", 8), C=spec.get("C", 0.005)).fit(X_tr, T_tr, E_tr)
        return m.predict(X_va), (m.predict(X_te) if X_te is not None else None)

    if mtype == "ridge":
        X_tr, X_va, X_te = preprocess_fold(X_tr_df, X_va_df, X_te_df, cols, clip_q=clip_q, scale=scale, add_miss_flags=miss_flags, svd_blocks=svd_blocks, seed=seed)
        y = _get_target(spec["target"], T_tr, E_tr)
        m = Ridge(alpha=spec.get("alpha", 800.0)).fit(X_tr, y)
        return m.predict(X_va), (m.predict(X_te) if X_te is not None else None)

    if mtype == "krr":
        X_tr, X_va, X_te = preprocess_fold(X_tr_df, X_va_df, X_te_df, cols, clip_q=clip_q, scale=scale, add_miss_flags=miss_flags, svd_blocks=svd_blocks, seed=seed)
        y = _get_target(spec["target"], T_tr, E_tr)
        y = y - np.mean(y)
        gamma = spec.get("gamma", 1.0 / max(X_tr.shape[1], 1))
        m = KernelRidge(alpha=spec.get("alpha", 5.0), kernel=spec.get("kernel", "rbf"), gamma=gamma, degree=spec.get("degree", 2)).fit(X_tr, y)
        return m.predict(X_va), (m.predict(X_te) if X_te is not None else None)

    if mtype == "svr":
        X_tr, X_va, X_te = preprocess_fold(X_tr_df, X_va_df, X_te_df, cols, clip_q=clip_q, scale=scale, add_miss_flags=miss_flags, svd_blocks=svd_blocks, seed=seed)
        y = _get_target(spec["target"], T_tr, E_tr)
        gamma = spec.get("gamma", 1.0 / max(X_tr.shape[1], 1))
        m = SVR(C=spec.get("C", 0.15), epsilon=spec.get("eps", 0.05), kernel="rbf", gamma=gamma).fit(X_tr, y)
        return m.predict(X_va), (m.predict(X_te) if X_te is not None else None)

    if mtype == "xgb_cox":
        X_tr, X_va, X_te = preprocess_fold(X_tr_df, X_va_df, X_te_df, cols, impute="none", scale=False, svd_blocks=svd_blocks, seed=seed)
        dtr = xgb.DMatrix(X_tr, label=np.where(E_tr == 1, T_tr, -T_tr))
        dva = xgb.DMatrix(X_va)
        dte = xgb.DMatrix(X_te) if X_te is not None else None
        params = {
            "objective": "survival:cox",
            "eval_metric": "cox-nloglik",
            "learning_rate": spec.get("lr", 0.01),
            "max_depth": spec.get("depth", 2),
            "min_child_weight": spec.get("mcw", 20.0),
            "subsample": spec.get("subsample", 0.7),
            "colsample_bytree": spec.get("colsample", 0.3),
            "reg_alpha": spec.get("l1", 1.0),
            "reg_lambda": spec.get("l2", 30.0),
            "seed": seed,
            "nthread": 2,
            "verbosity": 0,
        }
        bst = xgb.train(params, dtr, num_boost_round=spec.get("rounds", 300))
        return bst.predict(dva, output_margin=True), (bst.predict(dte, output_margin=True) if dte is not None else None)

    if mtype == "xgb_aft":
        X_tr, X_va, X_te = preprocess_fold(X_tr_df, X_va_df, X_te_df, cols, impute="none", scale=False, svd_blocks=svd_blocks, seed=seed)
        shift = float(spec.get("shift", 0.0))
        T_use = np.maximum(T_tr - shift, 1.0)
        dtr = xgb.DMatrix(X_tr)
        dtr.set_float_info("label_lower_bound", T_use.astype(np.float32))
        dtr.set_float_info("label_upper_bound", np.where(E_tr == 1, T_use, np.inf).astype(np.float32))
        dva = xgb.DMatrix(X_va)
        dte = xgb.DMatrix(X_te) if X_te is not None else None
        params = {
            "objective": "survival:aft",
            "eval_metric": "aft-nloglik",
            "aft_loss_distribution": spec.get("dist", "normal"),
            "aft_loss_distribution_scale": spec.get("aft_scale", 1.2),
            "base_score": float(np.median(T_use)),
            "learning_rate": spec.get("lr", 0.01),
            "max_depth": spec.get("depth", 2),
            "min_child_weight": spec.get("mcw", 20.0),
            "subsample": spec.get("subsample", 0.7),
            "colsample_bytree": spec.get("colsample", 0.3),
            "reg_alpha": spec.get("l1", 1.0),
            "reg_lambda": spec.get("l2", 30.0),
            "seed": seed,
            "nthread": 2,
            "verbosity": 0,
        }
        bst = xgb.train(params, dtr, num_boost_round=spec.get("rounds", 300))
        p_va = -np.log(np.clip(bst.predict(dva), 1e-6, None))
        p_te = -np.log(np.clip(bst.predict(dte), 1e-6, None)) if dte is not None else None
        return p_va, p_te

    if mtype == "cb_aft":
        X_tr, X_va, X_te = preprocess_fold(X_tr_df, X_va_df, X_te_df, cols, impute="none", scale=False, svd_blocks=svd_blocks, seed=seed)
        shift = float(spec.get("shift", 0.0))
        T_use = np.maximum(T_tr - shift, 1.0)
        dist = spec.get("dist", "Normal")
        sc = spec.get("aft_scale", 1.2)
        y_aft = np.column_stack([T_use, np.where(E_tr == 1, T_use, -1.0)])
        m = CatBoostRegressor(
            loss_function=f"SurvivalAft:dist={dist};scale={sc}",
            iterations=spec.get("rounds", 450),
            learning_rate=spec.get("lr", 0.02),
            depth=spec.get("depth", 3),
            l2_leaf_reg=spec.get("l2", 30.0),
            subsample=spec.get("subsample", 0.75),
            rsm=spec.get("rsm", 0.35),
            random_seed=seed,
            thread_count=4,
            verbose=0,
            allow_writing_files=False,
        )
        m.fit(X_tr, y_aft)
        return -m.predict(X_va), (-m.predict(X_te) if X_te is not None else None)

    if mtype == "cb_cox":
        X_tr, X_va, X_te = preprocess_fold(X_tr_df, X_va_df, X_te_df, cols, impute="none", scale=False, svd_blocks=svd_blocks, seed=seed)
        y_cox = np.where(E_tr == 1, T_tr, -T_tr)
        m = CatBoostRegressor(
            loss_function="Cox",
            iterations=spec.get("rounds", 300),
            learning_rate=spec.get("lr", 0.015),
            depth=spec.get("depth", 2),
            l2_leaf_reg=spec.get("l2", 40.0),
            subsample=spec.get("subsample", 0.75),
            rsm=spec.get("rsm", 0.35),
            random_seed=seed,
            thread_count=4,
            verbose=0,
            allow_writing_files=False,
        )
        m.fit(X_tr, y_cox)
        return m.predict(X_va), (m.predict(X_te) if X_te is not None else None)

    if mtype == "lgb":
        X_tr, X_va, X_te = preprocess_fold(X_tr_df, X_va_df, X_te_df, cols, impute="none", scale=False, svd_blocks=svd_blocks, seed=seed)
        y = _get_target(spec["target"], T_tr, E_tr)
        m = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=spec.get("rounds", 300),
            learning_rate=spec.get("lr", 0.012),
            num_leaves=spec.get("leaves", 4),
            max_depth=spec.get("depth", 2),
            min_child_samples=spec.get("mcs", 50),
            subsample=spec.get("subsample", 0.7),
            subsample_freq=1,
            colsample_bytree=spec.get("colsample", 0.3),
            reg_alpha=spec.get("l1", 1.5),
            reg_lambda=spec.get("l2", 40.0),
            random_state=seed,
            n_jobs=2,
            verbose=-1,
        )
        m.fit(X_tr, y)
        return m.predict(X_va), (m.predict(X_te) if X_te is not None else None)

    if mtype == "et":
        X_tr, X_va, X_te = preprocess_fold(X_tr_df, X_va_df, X_te_df, cols, clip_q=clip_q, impute="median", scale=False, add_miss_flags=miss_flags, svd_blocks=svd_blocks, seed=seed)
        y = _get_target(spec["target"], T_tr, E_tr)
        m = ExtraTreesRegressor(
            n_estimators=spec.get("n_estimators", 250),
            max_depth=spec.get("depth", 10),
            min_samples_leaf=spec.get("leaf", 12),
            max_features=spec.get("mf", 0.22),
            random_state=seed,
            n_jobs=1,
        )
        m.fit(X_tr, y)
        return m.predict(X_va), (m.predict(X_te) if X_te is not None else None)

    raise ValueError(f"Unknown model type: {mtype}")
