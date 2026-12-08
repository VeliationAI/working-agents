"""Robust top push: CPU CatBoost/LGBM/XGB (+ optional Torch MLP) + OOF stack.

CatBoost GPU on RTX 4050 6GB OOM-kills the process (exit 4294967295) — forced CPU.
Torch is lazy-imported so GBDT training still works if CUDA is flaky.
"""

from __future__ import annotations

import gc
import json
import os
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostClassifier, Pool
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from .features import CAT_COLS, engineer

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submissions"
MODELS = ROOT / "models"
N_SPLITS = int(os.environ.get("SPACESHIP_FOLDS", "7"))
_SEEDS_ENV = os.environ.get("SPACESHIP_SEEDS", "42,7,2024,1337")
SEEDS = [int(x) for x in _SEEDS_ENV.split(",") if x.strip()]
USE_CATBOOST_GPU = False
USE_MLP = os.environ.get("SPACESHIP_USE_MLP", "0") != "0"
STRING_CATS = [
    "HomePlanet",
    "Destination",
    "Deck",
    "Side",
    "CabinSector",
    "AgeBin",
    "HomeDest",
    "DeckSide",
]


def _prepare_three(
    X_tr: pd.DataFrame, X_va: pd.DataFrame, X_te: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    tr, va, te = X_tr.copy(), X_va.copy(), X_te.copy()
    cats = [c for c in CAT_COLS if c in tr.columns]
    n1, n2 = len(tr), len(va)
    for c in cats:
        vals = pd.Categorical(pd.concat([tr[c], va[c], te[c]], ignore_index=True))
        codes = vals.codes.astype(np.float32)
        tr[c] = codes[:n1]
        va[c] = codes[n1 : n1 + n2]
        te[c] = codes[n1 + n2 :]
    for c in tr.columns:
        if c not in cats:
            tr[c] = pd.to_numeric(tr[c], errors="coerce").fillna(0.0).astype(np.float32)
            va[c] = pd.to_numeric(va[c], errors="coerce").fillna(0.0).astype(np.float32)
            te[c] = pd.to_numeric(te[c], errors="coerce").fillna(0.0).astype(np.float32)
    return tr, va, te


def _cat_kwargs(seed: int) -> dict:
    return dict(
        iterations=6000,
        learning_rate=0.02,
        depth=6,
        l2_leaf_reg=4.0,
        random_strength=0.3,
        bagging_temperature=0.2,
        border_count=128,
        random_seed=seed,
        verbose=False,
        loss_function="Logloss",
        eval_metric="Accuracy",
        early_stopping_rounds=300,
        allow_writing_files=False,
        task_type="CPU",
        thread_count=-1,
    )


_XGB_DEV: str | None = None


def _xgb_device() -> str:
    """Force CPU by default — XGB CUDA on RTX 4050 6GB hard-crashes this process."""
    global _XGB_DEV
    if _XGB_DEV is not None:
        return _XGB_DEV
    if os.environ.get("SPACESHIP_XGB_CUDA", "0") == "1":
        try:
            probe = XGBClassifier(n_estimators=1, tree_method="hist", device="cuda", max_depth=2)
            probe.fit(np.zeros((8, 2), dtype=np.float32), np.array([0, 1, 0, 1, 0, 1, 0, 1]))
            _XGB_DEV = "cuda"
            return _XGB_DEV
        except Exception:
            pass
    _XGB_DEV = "cpu"
    return _XGB_DEV


def _xgb_kwargs(seed: int) -> dict:
    return dict(
        n_estimators=5000,
        learning_rate=0.02,
        max_depth=5,
        min_child_weight=4,
        subsample=0.85,
        colsample_bytree=0.75,
        reg_alpha=0.2,
        reg_lambda=1.5,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=seed,
        n_jobs=-1,
        tree_method="hist",
        early_stopping_rounds=200,
        device=_xgb_device(),
    )


def _fit_predict_mlp(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_va: np.ndarray,
    y_va: np.ndarray,
    X_te: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Optional MLP. Returns (va_prob, te_prob). Falls back to 0.5 on failure."""
    try:
        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset
    except Exception as e:
        print(f"torch unavailable: {e}", flush=True)
        return np.full(len(X_va), 0.5), np.full(len(X_te), 0.5)

    class TabMLP(nn.Module):
        def __init__(self, n_in: int):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(n_in, 128),
                nn.BatchNorm1d(128),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(128, 64),
                nn.GELU(),
                nn.Dropout(0.15),
                nn.Linear(64, 1),
            )

        def forward(self, x):
            return self.net(x).squeeze(-1)

    device = torch.device("cpu")
    # Prefer CUDA only if explicitly allowed and healthy.
    # MLP CUDA optional; default CPU to avoid VRAM hard-crashes alongside GBDT.
    if os.environ.get("SPACESHIP_MLP_CUDA", "0") == "1" and torch.cuda.is_available():
        try:
            torch.zeros(1, device="cuda")
            device = torch.device("cuda")
        except Exception:
            device = torch.device("cpu")

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr).astype(np.float32)
    X_va_s = scaler.transform(X_va).astype(np.float32)
    X_te_s = scaler.transform(X_te).astype(np.float32)

    torch.manual_seed(seed)
    model = TabMLP(X_tr_s.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.BCEWithLogitsLoss()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr_s), torch.from_numpy(y_tr.astype(np.float32))),
        batch_size=256,
        shuffle=True,
    )
    best_state = None
    best_loss = float("inf")
    bad = 0
    xva = torch.from_numpy(X_va_s).to(device)
    yvt = torch.from_numpy(y_va.astype(np.float32)).to(device)
    for _ in range(80):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            crit(model(xb), yb).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            va_loss = float(crit(model(xva), yvt).item())
        if va_loss < best_loss - 1e-4:
            best_loss = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= 15:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_p = torch.sigmoid(model(xva)).detach().cpu().numpy()
        te_p = torch.sigmoid(model(torch.from_numpy(X_te_s).to(device))).detach().cpu().numpy()
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return va_p, te_p


def _fold_te(
    X: pd.DataFrame,
    y: pd.Series,
    X_test: pd.DataFrame,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    cols: list[str],
    smooth: float = 20.0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    X_tr = X.iloc[tr_idx].copy()
    X_va = X.iloc[va_idx].copy()
    Xt = X_test.copy()
    prior = float(y.iloc[tr_idx].mean())
    y_tr = y.iloc[tr_idx].to_numpy(dtype=float)
    for c in cols:
        if c not in X.columns:
            continue
        keys = X_tr[c].astype(str)
        stats = pd.DataFrame({"k": keys.values, "y": y_tr}).groupby("k")["y"].agg(["sum", "count"])
        s = keys.map(stats["sum"]).to_numpy(dtype=float)
        n = keys.map(stats["count"]).to_numpy(dtype=float)
        loo = (s - y_tr + smooth * prior) / (n - 1.0 + smooth)
        loo = np.where(n <= 1, prior, loo)
        name = f"TE_{c}"
        means = (stats["sum"] + smooth * prior) / (stats["count"] + smooth)
        X_tr[name] = loo.astype(np.float32)
        X_va[name] = X_va[c].astype(str).map(means).fillna(prior).astype(np.float32)
        Xt[name] = Xt[c].astype(str).map(means).fillna(prior).astype(np.float32)
    return X_tr, X_va, Xt


def train_top() -> dict:
    xgb_dev = _xgb_device()
    print(
        f"cat_gpu=False xgb={xgb_dev} use_mlp={USE_MLP} seeds={SEEDS} folds={N_SPLITS}",
        flush=True,
    )
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    ids = test["PassengerId"].copy()
    X, X_test, y = engineer(train, test)
    cat_features = [c for c in STRING_CATS if c in X.columns]
    te_cols = [c for c in ["Deck", "HomePlanet", "CabinSector", "HomeDest", "DeckSide"] if c in X.columns]

    model_keys = ["lgb", "xgb", "cat"] + (["mlp"] if USE_MLP else [])
    oof = {k: np.zeros(len(X)) for k in model_keys}
    pred = {k: np.zeros(len(X_test)) for k in model_keys}
    n_seeds = len(SEEDS)

    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
            X_tr_raw, X_va_raw, X_te_raw = _fold_te(X, y, X_test, tr_idx, va_idx, te_cols)
            X_tr_n, X_va_n, X_te_n = _prepare_three(X_tr_raw, X_va_raw, X_te_raw)
            y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
            cat_cols_fold = [c for c in cat_features if c in X_tr_raw.columns]

            cat = CatBoostClassifier(**_cat_kwargs(seed + fold))
            cat.fit(
                Pool(X_tr_raw, y_tr, cat_features=cat_cols_fold),
                eval_set=Pool(X_va_raw, y_va, cat_features=cat_cols_fold),
                use_best_model=True,
            )
            oof["cat"][va_idx] += cat.predict_proba(X_va_raw)[:, 1] / n_seeds
            pred["cat"] += cat.predict_proba(X_te_raw)[:, 1] / (N_SPLITS * n_seeds)

            lgb = LGBMClassifier(
                n_estimators=5000,
                learning_rate=0.02,
                num_leaves=48,
                min_child_samples=30,
                subsample=0.85,
                colsample_bytree=0.75,
                reg_alpha=0.2,
                reg_lambda=1.5,
                random_state=seed + fold,
                n_jobs=-1,
            )
            lgb.fit(
                X_tr_n,
                y_tr,
                eval_set=[(X_va_n, y_va)],
                callbacks=[early_stopping(200), log_evaluation(0)],
            )
            oof["lgb"][va_idx] += lgb.predict_proba(X_va_n)[:, 1] / n_seeds
            pred["lgb"] += lgb.predict_proba(X_te_n)[:, 1] / (N_SPLITS * n_seeds)

            xgb = XGBClassifier(**_xgb_kwargs(seed + fold))
            xgb.fit(X_tr_n, y_tr, eval_set=[(X_va_n, y_va)], verbose=False)
            oof["xgb"][va_idx] += xgb.predict_proba(X_va_n)[:, 1] / n_seeds
            pred["xgb"] += xgb.predict_proba(X_te_n)[:, 1] / (N_SPLITS * n_seeds)

            if USE_MLP:
                va_p, te_p = _fit_predict_mlp(
                    X_tr_n.to_numpy(),
                    y_tr.to_numpy(),
                    X_va_n.to_numpy(),
                    y_va.to_numpy(),
                    X_te_n.to_numpy(),
                    seed + fold,
                )
                oof["mlp"][va_idx] += va_p / n_seeds
                pred["mlp"] += te_p / (N_SPLITS * n_seeds)

            cat_acc = accuracy_score(y_va, (cat.predict_proba(X_va_raw)[:, 1] >= 0.5).astype(int))
            lgb_acc = accuracy_score(y_va, (lgb.predict_proba(X_va_n)[:, 1] >= 0.5).astype(int))
            del cat, lgb, xgb
            gc.collect()
            print(f"seed={seed} fold={fold} cat={cat_acc:.4f} lgb={lgb_acc:.4f}", flush=True)

    keys = list(oof.keys())
    oof_mat = np.column_stack([oof[k] for k in keys])
    pred_mat = np.column_stack([pred[k] for k in keys])
    stacker = LogisticRegression(C=1.0, max_iter=2000)
    stacker.fit(oof_mat, y)
    oof_stack = stacker.predict_proba(oof_mat)[:, 1]
    pred_stack = stacker.predict_proba(pred_mat)[:, 1]

    best: dict = {"mode": "stack", "acc": 0.0, "thr": 0.5, "w": None}
    for thr in np.linspace(0.45, 0.55, 41):
        acc = accuracy_score(y, (oof_stack >= thr).astype(int))
        if acc > best["acc"]:
            best = {"mode": "stack", "acc": float(acc), "thr": float(thr), "w": None}

    if "mlp" in oof:
        for w_lgb in np.linspace(0.05, 0.35, 7):
            for w_xgb in np.linspace(0.05, 0.35, 7):
                for w_cat in np.linspace(0.25, 0.6, 8):
                    w_mlp = 1.0 - w_lgb - w_xgb - w_cat
                    if not (0.0 <= w_mlp <= 0.3):
                        continue
                    blend = (
                        w_lgb * oof["lgb"]
                        + w_xgb * oof["xgb"]
                        + w_cat * oof["cat"]
                        + w_mlp * oof["mlp"]
                    )
                    for thr in np.linspace(0.46, 0.54, 17):
                        acc = accuracy_score(y, (blend >= thr).astype(int))
                        if acc > best["acc"]:
                            best = {
                                "mode": "blend",
                                "acc": float(acc),
                                "thr": float(thr),
                                "w": (float(w_lgb), float(w_xgb), float(w_cat), float(w_mlp)),
                            }
    else:
        for w_lgb in np.linspace(0.05, 0.4, 8):
            for w_xgb in np.linspace(0.05, 0.45, 9):
                w_cat = 1.0 - w_lgb - w_xgb
                if w_cat < 0.25:
                    continue
                blend = w_lgb * oof["lgb"] + w_xgb * oof["xgb"] + w_cat * oof["cat"]
                for thr in np.linspace(0.45, 0.55, 21):
                    acc = accuracy_score(y, (blend >= thr).astype(int))
                    if acc > best["acc"]:
                        best = {
                            "mode": "blend",
                            "acc": float(acc),
                            "thr": float(thr),
                            "w": (float(w_lgb), float(w_xgb), float(w_cat), 0.0),
                        }

    thr = best["thr"]
    if best["mode"] == "stack":
        test_prob = pred_stack
    else:
        w_lgb, w_xgb, w_cat, w_mlp = best["w"]
        test_prob = w_lgb * pred["lgb"] + w_xgb * pred["xgb"] + w_cat * pred["cat"]
        if "mlp" in pred and w_mlp:
            test_prob = test_prob + w_mlp * pred["mlp"]

    single = {k: float(accuracy_score(y, (oof[k] >= 0.5).astype(int))) for k in oof}
    print(
        "OOF "
        + " ".join(f"{k}={v:.5f}" for k, v in single.items())
        + f" stack={accuracy_score(y, (oof_stack >= 0.5).astype(int)):.5f}"
    )
    print(f"best mode={best['mode']} thr={thr:.3f} OOF={best['acc']:.5f} w={best['w']}")

    labels = (test_prob >= thr).astype(bool)
    OUT.mkdir(parents=True, exist_ok=True)
    sub_path = OUT / "submission_top.csv"
    pd.DataFrame({"PassengerId": ids, "Transported": labels}).to_csv(sub_path, index=False)
    pd.DataFrame({"PassengerId": ids, "Transported": labels}).to_csv(OUT / "submission.csv", index=False)

    meta = {
        "oof_acc": float(best["acc"]),
        "mode": best["mode"],
        "weights": None
        if best["w"] is None
        else {"lgb": best["w"][0], "xgb": best["w"][1], "cat": best["w"][2], "mlp": best["w"][3]},
        "threshold": thr,
        "seeds": SEEDS,
        "folds": N_SPLITS,
        "single_oof": single,
        "stack_coefs": stacker.coef_.ravel().tolist(),
        "catboost_gpu": False,
        "xgb_device": xgb_dev,
        "use_mlp": USE_MLP,
    }
    MODELS.mkdir(parents=True, exist_ok=True)
    (MODELS / "meta_top.json").write_text(json.dumps(meta, indent=2))
    np.save(MODELS / "oof_top.npy", oof_mat)
    np.save(MODELS / "pred_top.npy", pred_mat)
    print(f"wrote {sub_path}")
    return meta


if __name__ == "__main__":
    try:
        train_top()
    except Exception:
        traceback.print_exc()
        raise
