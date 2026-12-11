"""Mega push: richer FE + GBDT stack + Torch MLP + FLAML AutoML + Name text features.

Honest note: Spaceship Titanic public scores plateau ~0.81-0.82. This script
throws the kitchen sink at the problem; it will not magically reach 0.90.
"""

from __future__ import annotations

import json
import os
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from catboost import CatBoostClassifier, Pool
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset
from xgboost import XGBClassifier

from .features import CAT_COLS, engineer

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submissions"
MODELS = ROOT / "models"
LOG = MODELS / "train_mega.log"

N_SPLITS = int(os.environ.get("SPACESHIP_FOLDS", "5"))
SEEDS = [int(x) for x in os.environ.get("SPACESHIP_SEEDS", "42,7,2024").split(",") if x.strip()]
THREADS = int(os.environ.get("SPACESHIP_THREADS", "4"))
AUTOML_SEC = int(os.environ.get("SPACESHIP_AUTOML_SEC", "180"))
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


def _log(msg: str) -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    line = f"{time.strftime('%H:%M:%S')} {msg}"
    print(line, flush=True)
    with LOG.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _prepare_matrix(X: pd.DataFrame, X_test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    Xc, Xtc = X.copy(), X_test.copy()
    for c in [c for c in CAT_COLS if c in Xc.columns]:
        vals = pd.Categorical(pd.concat([Xc[c], Xtc[c]], ignore_index=True))
        codes = vals.codes.astype(np.float32)
        Xc[c] = codes[: len(Xc)]
        Xtc[c] = codes[len(Xc) :]
    for c in Xc.columns:
        if c not in CAT_COLS:
            Xc[c] = pd.to_numeric(Xc[c], errors="coerce").fillna(0).astype(np.float32)
            Xtc[c] = pd.to_numeric(Xtc[c], errors="coerce").fillna(0).astype(np.float32)
    return Xc, Xtc


def _name_text_features(train: pd.DataFrame, test: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Lightweight 'NLP' on Name — TF-IDF char n-grams (BERT-scale models add little here)."""
    tr = train["Name"].fillna("Unknown").astype(str)
    te = test["Name"].fillna("Unknown").astype(str)
    vec = TfidfVectorizer(analyzer="char", ngram_range=(2, 4), min_df=3, max_features=128)
    Xtr = vec.fit_transform(tr).toarray().astype(np.float32)
    Xte = vec.transform(te).toarray().astype(np.float32)
    return Xtr, Xte


def _extra_interactions(X: pd.DataFrame) -> pd.DataFrame:
    out = X.copy()
    if {"CryoSleep", "TotalSpend"}.issubset(out.columns):
        out["Cryo_x_Spend"] = out["CryoSleep"].astype(float) * out["TotalSpend"]
    if {"VIP", "LuxuryRatio"}.issubset(out.columns):
        out["VIP_x_Lux"] = out["VIP"].astype(float) * out["LuxuryRatio"]
    if {"GroupSize", "TotalSpend"}.issubset(out.columns):
        out["Spend_per_Group"] = out["TotalSpend"] / (out["GroupSize"] + 1.0)
    if {"Age", "LuxurySpend"}.issubset(out.columns):
        out["Age_x_Lux"] = out["Age"] * out["LuxurySpend"]
    if {"Deck", "Side"}.issubset(out.columns):
        # already have DeckSide; add ordinal-ish proxies after encoding elsewhere
        pass
    num = out.select_dtypes(include=[np.number]).columns
    out[num] = out[num].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out


class TabMLP(nn.Module):
    def __init__(self, n_in: int, hidden: tuple[int, ...] = (256, 128, 64), drop: float = 0.2):
        super().__init__()
        layers: list[nn.Module] = []
        d = n_in
        for h in hidden:
            layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(drop)]
            d = h
        layers.append(nn.Linear(d, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _train_mlp_oof(
    Xn: np.ndarray,
    y: np.ndarray,
    Xt: np.ndarray,
    seeds: list[int],
    n_splits: int,
) -> tuple[np.ndarray, np.ndarray]:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    oof = np.zeros(len(Xn), dtype=np.float64)
    pred = np.zeros(len(Xt), dtype=np.float64)
    for seed in seeds:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for fold, (tr, va) in enumerate(skf.split(Xn, y), 1):
            scaler = StandardScaler()
            xtr = scaler.fit_transform(Xn[tr]).astype(np.float32)
            xva = scaler.transform(Xn[va]).astype(np.float32)
            xte = scaler.transform(Xt).astype(np.float32)

            model = TabMLP(xtr.shape[1]).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
            loss_fn = nn.BCEWithLogitsLoss()
            ds = TensorDataset(torch.from_numpy(xtr), torch.from_numpy(y[tr].astype(np.float32)))
            loader = DataLoader(ds, batch_size=512, shuffle=True)

            best_state = None
            best_acc = -1.0
            patience = 0
            for epoch in range(80):
                model.train()
                for xb, yb in loader:
                    xb, yb = xb.to(device), yb.to(device)
                    opt.zero_grad(set_to_none=True)
                    loss = loss_fn(model(xb), yb)
                    loss.backward()
                    opt.step()
                model.eval()
                with torch.no_grad():
                    pva = torch.sigmoid(model(torch.from_numpy(xva).to(device))).cpu().numpy()
                acc = accuracy_score(y[va], (pva >= 0.5).astype(int))
                if acc > best_acc:
                    best_acc = acc
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    patience = 0
                else:
                    patience += 1
                    if patience >= 12:
                        break
            if best_state is not None:
                model.load_state_dict(best_state)
            model.eval()
            with torch.no_grad():
                oof[va] += (
                    torch.sigmoid(model(torch.from_numpy(xva).to(device))).cpu().numpy() / len(seeds)
                )
                pred += (
                    torch.sigmoid(model(torch.from_numpy(xte).to(device))).cpu().numpy()
                    / (n_splits * len(seeds))
                )
            _log(f"mlp seed={seed} fold={fold} acc={best_acc:.4f} device={device}")
    return oof, pred


def _run_automl(Xn: np.ndarray, y: np.ndarray, Xt: np.ndarray, budget: int) -> tuple[np.ndarray, np.ndarray]:
    if budget <= 0:
        _log('AutoML skipped (budget<=0)')
        return np.zeros(len(Xn)), np.zeros(len(Xt))
    try:
        from flaml import AutoML
    except Exception as exc:  # noqa: BLE001
        _log(f"AutoML unavailable: {exc}")
        return np.zeros(len(Xn)), np.zeros(len(Xt))

    oof = np.zeros(len(Xn))
    pred = np.zeros(len(Xt))
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)
    for fold, (tr, va) in enumerate(skf.split(Xn, y), 1):
        automl = AutoML()
        automl.fit(
            Xn[tr],
            y[tr],
            task="classification",
            metric="accuracy",
            time_budget=max(30, budget // N_SPLITS),
            estimator_list=["lgbm", "xgboost", "rf", "extra_tree"],
            verbose=0,
            seed=42 + fold,
        )
        oof[va] = automl.predict_proba(Xn[va])[:, 1]
        pred += automl.predict_proba(Xt)[:, 1] / N_SPLITS
        acc = accuracy_score(y[va], (oof[va] >= 0.5).astype(int))
        _log(f"automl fold={fold} acc={acc:.4f} best={automl.best_estimator}")
    return oof, pred


def train_mega() -> dict:
    os.environ.setdefault("SPACESHIP_MISS_FE", "0")
    _log(f"=== mega start seeds={SEEDS} folds={N_SPLITS} automl_sec={AUTOML_SEC} ===")
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    ids = test["PassengerId"].copy()

    X, Xt, y = engineer(train, test)
    X = _extra_interactions(X)
    Xt = _extra_interactions(Xt)
    name_tr, name_te = _name_text_features(train, test)
    _log(f"base features={X.shape[1]} name_tfidf={name_tr.shape[1]}")

    Xc, Xtc = _prepare_matrix(X, Xt)
    # Append name TF-IDF to numeric matrices for LGB/XGB/MLP/AutoML
    Xn = np.hstack([Xc.to_numpy(dtype=np.float32), name_tr])
    Xtn = np.hstack([Xtc.to_numpy(dtype=np.float32), name_te])
    y_np = y.to_numpy()

    string_cats = [c for c in STRING_CATS if c in X.columns]
    oof_cat = np.zeros(len(X))
    oof_lgb = np.zeros(len(X))
    oof_xgb = np.zeros(len(X))
    pred_cat = np.zeros(len(Xt))
    pred_lgb = np.zeros(len(Xt))
    pred_xgb = np.zeros(len(Xt))

    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for fold, (tr, va) in enumerate(skf.split(X, y), 1):
            ytr, yva = y.iloc[tr], y.iloc[va]
            cat = CatBoostClassifier(
                iterations=4000,
                learning_rate=0.025,
                depth=6,
                l2_leaf_reg=4.0,
                random_seed=seed + fold,
                verbose=False,
                early_stopping_rounds=200,
                allow_writing_files=False,
                eval_metric="Accuracy",
                task_type="CPU",
                thread_count=THREADS,
            )
            cat.fit(
                Pool(X.iloc[tr], ytr, cat_features=string_cats),
                eval_set=Pool(X.iloc[va], yva, cat_features=string_cats),
                use_best_model=True,
            )
            oof_cat[va] += cat.predict_proba(X.iloc[va])[:, 1] / len(SEEDS)
            pred_cat += cat.predict_proba(Xt)[:, 1] / (N_SPLITS * len(SEEDS))

            lgb = LGBMClassifier(
                n_estimators=4500,
                learning_rate=0.02,
                num_leaves=48,
                min_child_samples=30,
                subsample=0.85,
                colsample_bytree=0.75,
                reg_alpha=0.2,
                reg_lambda=1.5,
                random_state=seed + fold,
                n_jobs=THREADS,
                verbosity=-1,
            )
            lgb.fit(
                Xn[tr],
                ytr,
                eval_set=[(Xn[va], yva)],
                callbacks=[early_stopping(200), log_evaluation(0)],
            )
            oof_lgb[va] += lgb.predict_proba(Xn[va])[:, 1] / len(SEEDS)
            pred_lgb += lgb.predict_proba(Xtn)[:, 1] / (N_SPLITS * len(SEEDS))

            xgb = XGBClassifier(
                n_estimators=4500,
                learning_rate=0.02,
                max_depth=5,
                min_child_weight=4,
                subsample=0.85,
                colsample_bytree=0.75,
                reg_alpha=0.2,
                reg_lambda=1.5,
                objective="binary:logistic",
                eval_metric="logloss",
                random_state=seed + fold,
                n_jobs=THREADS,
                tree_method="hist",
                early_stopping_rounds=200,
                device="cpu",
            )
            xgb.fit(Xn[tr], ytr, eval_set=[(Xn[va], yva)], verbose=False)
            oof_xgb[va] += xgb.predict_proba(Xn[va])[:, 1] / len(SEEDS)
            pred_xgb += xgb.predict_proba(Xtn)[:, 1] / (N_SPLITS * len(SEEDS))
            _log(
                f"gbdt seed={seed} fold={fold} "
                f"cat={accuracy_score(yva,(cat.predict_proba(X.iloc[va])[:,1]>=0.5).astype(int)):.4f} "
                f"lgb={accuracy_score(yva,(lgb.predict_proba(Xn[va])[:,1]>=0.5).astype(int)):.4f}"
            )

    _log("training Torch tabular MLP...")
    oof_mlp, pred_mlp = _train_mlp_oof(Xn, y_np, Xtn, SEEDS[:2], N_SPLITS)

    _log("training FLAML AutoML...")
    oof_auto, pred_auto = _run_automl(Xn, y_np, Xtn, AUTOML_SEC)

    # Stack all model probs
    oof_mat = np.column_stack([oof_cat, oof_lgb, oof_xgb, oof_mlp, oof_auto])
    pred_mat = np.column_stack([pred_cat, pred_lgb, pred_xgb, pred_mlp, pred_auto])
    names = ["cat", "lgb", "xgb", "mlp", "automl"]
    single = {
        n: float(accuracy_score(y, (oof_mat[:, i] >= 0.5).astype(int)))
        for i, n in enumerate(names)
    }
    _log(f"single OOF {single}")

    # 1) Cat-heavy recipe (historically best LB)
    w_cat = np.array([0.70, 0.20, 0.10, 0.0, 0.0])
    oof_win = oof_mat @ w_cat
    pred_win = pred_mat @ w_cat
    best_win = {"acc": 0.0, "thr": 0.5}
    for thr in np.linspace(0.46, 0.54, 33):
        acc = accuracy_score(y, (oof_win >= thr).astype(int))
        if acc > best_win["acc"]:
            best_win = {"acc": float(acc), "thr": float(thr)}

    # 2) Equal avg of alive models
    alive = [i for i, n in enumerate(names) if single[n] > 0.5]
    oof_eq = oof_mat[:, alive].mean(axis=1)
    pred_eq = pred_mat[:, alive].mean(axis=1)
    best_eq = {"acc": 0.0, "thr": 0.5}
    for thr in np.linspace(0.46, 0.54, 33):
        acc = accuracy_score(y, (oof_eq >= thr).astype(int))
        if acc > best_eq["acc"]:
            best_eq = {"acc": float(acc), "thr": float(thr)}

    # 3) LogReg stack
    lr = LogisticRegression(C=0.7, max_iter=4000)
    lr.fit(oof_mat, y)
    oof_lr = lr.predict_proba(oof_mat)[:, 1]
    pred_lr = lr.predict_proba(pred_mat)[:, 1]
    best_lr = {"acc": 0.0, "thr": 0.5}
    for thr in np.linspace(0.45, 0.55, 41):
        acc = accuracy_score(y, (oof_lr >= thr).astype(int))
        if acc > best_lr["acc"]:
            best_lr = {"acc": float(acc), "thr": float(thr)}

    candidates = {
        "win": (pred_win, best_win["thr"], best_win["acc"]),
        "equal": (pred_eq, best_eq["thr"], best_eq["acc"]),
        "logreg": (pred_lr, best_lr["thr"], best_lr["acc"]),
    }
    # Prefer historically LB-safe win if within 0.002 of best OOF
    best_name = max(candidates, key=lambda k: candidates[k][2])
    if candidates["win"][2] + 0.002 >= candidates[best_name][2]:
        best_name = "win"
    test_p, thr, oof_acc = candidates[best_name]
    labels = (test_p >= thr).astype(bool)

    OUT.mkdir(parents=True, exist_ok=True)
    sub = pd.DataFrame({"PassengerId": ids, "Transported": labels})
    sub.to_csv(OUT / "submission_mega.csv", index=False)
    sub.to_csv(OUT / "submission.csv", index=False)

    # Also dump each candidate
    for name, (p, t, a) in candidates.items():
        lab = (p >= t).astype(bool)
        pd.DataFrame({"PassengerId": ids, "Transported": lab}).to_csv(
            OUT / f"submission_mega_{name}.csv", index=False
        )

    meta = {
        "chosen": best_name,
        "oof_acc": oof_acc,
        "threshold": thr,
        "single_oof": single,
        "win_oof": best_win,
        "equal_oof": best_eq,
        "logreg_oof": best_lr,
        "seeds": SEEDS,
        "folds": N_SPLITS,
        "n_features_base": int(X.shape[1]),
        "name_tfidf_dim": int(name_tr.shape[1]),
        "note": "BERT/RoBERTa not used as primary models — tabular task; Name uses TF-IDF char n-grams. 0.90 not expected.",
    }
    (MODELS / "meta_mega.json").write_text(json.dumps(meta, indent=2))
    np.save(MODELS / "oof_mega.npy", oof_mat)
    np.save(MODELS / "pred_mega.npy", pred_mat)
    _log(f"wrote submission_mega.csv chosen={best_name} OOF={oof_acc:.5f} thr={thr:.3f}")
    return meta


if __name__ == "__main__":
    train_mega()
