"""v3: CPU CatBoost + Optuna LightGBM + XGB, soft-vote / Ridge+LogReg, threshold.

CatBoost GPU is forbidden (RTX 4050 process-kill). Fold checkpoints resume after kills.
LightGBM is Optuna-tuned (5-fold accuracy); CatBoost uses a strong fixed CPU grid
(full CatBoost Optuna was repeatedly hard-killed on this laptop).
"""

from __future__ import annotations

import gc
import json
import os
import warnings
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier, Pool
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from .features import CAT_COLS, engineer

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submissions"
MODELS = ROOT / "models"
STUDY_DIR = MODELS / "optuna"
CKPT = MODELS / "v3_ckpt.npz"
STUDY_DIR.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

OPTUNA_FOLDS = 5
OPTUNA_TRIALS_LGB = int(os.environ.get("SPACESHIP_LGB_TRIALS", "16"))
N_SPLITS = 5
SEEDS = [42, 7, 2024]
V2_TRUSTED_OOF = 0.81905
THREADS = int(os.environ.get("SPACESHIP_THREADS", "4"))

# Strong CatBoost CPU defaults (near prior Optuna peaks ~0.818–0.819 on 5-fold).
CAT_FIXED = dict(
    iterations=3500,
    learning_rate=0.022,
    depth=6,
    l2_leaf_reg=4.5,
    random_strength=0.35,
    bagging_temperature=0.15,
    border_count=128,
    min_data_in_leaf=8,
)


def _prepare_matrix(X: pd.DataFrame, X_test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    Xc, Xt = X.copy(), X_test.copy()
    for c in [c for c in CAT_COLS if c in Xc.columns]:
        vals = pd.Categorical(pd.concat([Xc[c], Xt[c]], ignore_index=True))
        codes = vals.codes
        Xc[c] = codes[: len(Xc)]
        Xt[c] = codes[len(Xc) :]
    return Xc, Xt


def _lgb_params(trial: optuna.Trial | None = None, seed: int = 42, *, tune: bool = False) -> dict:
    if trial is None:
        return dict(
            n_estimators=3500,
            learning_rate=0.02,
            num_leaves=48,
            min_child_samples=35,
            subsample=0.85,
            colsample_bytree=0.75,
            reg_alpha=0.2,
            reg_lambda=1.5,
            random_state=seed,
            n_jobs=THREADS,
        )
    return dict(
        n_estimators=900 if tune else 3500,
        learning_rate=trial.suggest_float("learning_rate", 0.012, 0.07, log=True),
        num_leaves=trial.suggest_int("num_leaves", 20, 80),
        min_child_samples=trial.suggest_int("min_child_samples", 12, 70),
        subsample=trial.suggest_float("subsample", 0.65, 0.95),
        colsample_bytree=trial.suggest_float("colsample_bytree", 0.55, 0.95),
        reg_alpha=trial.suggest_float("reg_alpha", 1e-3, 3.0, log=True),
        reg_lambda=trial.suggest_float("reg_lambda", 1e-2, 5.0, log=True),
        random_state=seed,
        n_jobs=THREADS,
    )


def _optuna_lgbm(X_num: pd.DataFrame, y: pd.Series) -> dict:
    skf = StratifiedKFold(n_splits=OPTUNA_FOLDS, shuffle=True, random_state=42)
    storage = f"sqlite:///{(STUDY_DIR / 'lgb_v3.db').as_posix()}"

    def objective(trial: optuna.Trial) -> float:
        scores = []
        params = _lgb_params(trial, seed=42, tune=True)
        for tr_idx, va_idx in skf.split(X_num, y):
            model = LGBMClassifier(**params)
            model.fit(
                X_num.iloc[tr_idx],
                y.iloc[tr_idx],
                eval_set=[(X_num.iloc[va_idx], y.iloc[va_idx])],
                callbacks=[early_stopping(80), log_evaluation(0)],
            )
            p = model.predict_proba(X_num.iloc[va_idx])[:, 1]
            scores.append(accuracy_score(y.iloc[va_idx], (p >= 0.5).astype(int)))
            del model
            gc.collect()
        mean_acc = float(np.mean(scores))
        print(f"  lgb trial={trial.number} acc={mean_acc:.5f}", flush=True)
        return mean_acc

    study = optuna.create_study(
        study_name="lgb_v3",
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=7),
        storage=storage,
        load_if_exists=True,
    )
    for t in list(study.trials):
        if t.state.name in {"RUNNING", "WAITING"}:
            try:
                study.tell(t.number, state=optuna.trial.TrialState.FAIL)
            except Exception:
                pass
    done = sum(1 for t in study.trials if t.state.name == "COMPLETE")
    remaining = max(0, OPTUNA_TRIALS_LGB - done)
    print(f"optuna lgb resume done={done} remaining={remaining}", flush=True)
    if remaining:
        study.optimize(objective, n_trials=remaining, show_progress_bar=False)
    if study.best_trial is None:
        print("lgb optuna empty — using defaults", flush=True)
        return {}
    print(f"optuna lgb best={study.best_value:.5f} params={study.best_params}", flush=True)
    best = dict(study.best_params)
    best["n_estimators"] = 4000
    (STUDY_DIR / "lgb_best.json").write_text(json.dumps({"value": study.best_value, "params": best}, indent=2))
    return best


def _best_threshold(y: pd.Series, prob: np.ndarray, lo: float = 0.42, hi: float = 0.58) -> tuple[float, float]:
    best_thr, best_acc = 0.5, float(accuracy_score(y, (prob >= 0.5).astype(int)))
    for thr in np.linspace(lo, hi, 81):
        acc = float(accuracy_score(y, (prob >= thr).astype(int)))
        if acc > best_acc:
            best_acc, best_thr = acc, float(thr)
    return best_thr, best_acc


def _load_ckpt(n_tr: int, n_te: int) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], set[str]]:
    keys = ["lgb", "xgb", "cat"]
    if not CKPT.exists():
        return {k: np.zeros(n_tr) for k in keys}, {k: np.zeros(n_te) for k in keys}, set()
    z = np.load(CKPT, allow_pickle=True)
    oof = {k: z[f"oof_{k}"] for k in keys}
    pred = {k: z[f"pred_{k}"] for k in keys}
    done = set(z["done"].tolist())
    return oof, pred, done


def _save_ckpt(oof: dict[str, np.ndarray], pred: dict[str, np.ndarray], done: set[str]) -> None:
    payload = {"done": np.array(sorted(done), dtype=object)}
    for k in oof:
        payload[f"oof_{k}"] = oof[k]
        payload[f"pred_{k}"] = pred[k]
    np.savez_compressed(CKPT, **payload)


def train_v3() -> dict:
    print("train_v3: CatBoost=CPU | LGBM Optuna 5-fold | fold checkpoints", flush=True)
    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    ids = test["PassengerId"].copy()
    X, X_test, y = engineer(train, test)
    X_num, X_test_num = _prepare_matrix(X, X_test)
    cat_features = [c for c in CAT_COLS if c in X.columns]
    print(f"features={X.shape[1]} threads={THREADS}", flush=True)

    lgb_tuned = _optuna_lgbm(X_num, y)
    oof, pred, done = _load_ckpt(len(X), len(X_test))
    n_seeds = len(SEEDS)
    print(f"ckpt done={sorted(done)}", flush=True)

    for seed in SEEDS:
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=seed)
        for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
            key = f"{seed}:{fold}"
            if key in done:
                print(f"skip {key}", flush=True)
                continue
            y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]

            cat = CatBoostClassifier(
                **CAT_FIXED,
                random_seed=seed + fold,
                verbose=False,
                loss_function="Logloss",
                eval_metric="Accuracy",
                early_stopping_rounds=180,
                allow_writing_files=False,
                task_type="CPU",
                thread_count=THREADS,
            )
            cat.fit(
                Pool(X.iloc[tr_idx], y_tr, cat_features=cat_features),
                eval_set=Pool(X.iloc[va_idx], y_va, cat_features=cat_features),
                use_best_model=True,
            )
            oof["cat"][va_idx] += cat.predict_proba(X.iloc[va_idx])[:, 1] / n_seeds
            pred["cat"] += cat.predict_proba(X_test)[:, 1] / (N_SPLITS * n_seeds)

            lgb = LGBMClassifier(
                **{**_lgb_params(None, seed=seed + fold), **lgb_tuned, "random_state": seed + fold, "n_jobs": THREADS}
            )
            lgb.fit(
                X_num.iloc[tr_idx],
                y_tr,
                eval_set=[(X_num.iloc[va_idx], y_va)],
                callbacks=[early_stopping(180), log_evaluation(0)],
            )
            oof["lgb"][va_idx] += lgb.predict_proba(X_num.iloc[va_idx])[:, 1] / n_seeds
            pred["lgb"] += lgb.predict_proba(X_test_num)[:, 1] / (N_SPLITS * n_seeds)

            xgb = XGBClassifier(
                n_estimators=3500,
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
                early_stopping_rounds=180,
                device="cpu",
            )
            xgb.fit(
                X_num.iloc[tr_idx],
                y_tr,
                eval_set=[(X_num.iloc[va_idx], y_va)],
                verbose=False,
            )
            oof["xgb"][va_idx] += xgb.predict_proba(X_num.iloc[va_idx])[:, 1] / n_seeds
            pred["xgb"] += xgb.predict_proba(X_test_num)[:, 1] / (N_SPLITS * n_seeds)

            cat_acc = accuracy_score(y_va, (cat.predict_proba(X.iloc[va_idx])[:, 1] >= 0.5).astype(int))
            lgb_acc = accuracy_score(y_va, (lgb.predict_proba(X_num.iloc[va_idx])[:, 1] >= 0.5).astype(int))
            done.add(key)
            _save_ckpt(oof, pred, done)
            print(f"seed={seed} fold={fold} cat={cat_acc:.4f} lgb={lgb_acc:.4f} saved", flush=True)
            del cat, lgb, xgb
            gc.collect()

    oof_mat = np.column_stack([oof["lgb"], oof["xgb"], oof["cat"]])
    pred_mat = np.column_stack([pred["lgb"], pred["xgb"], pred["cat"]])

    best: dict = {"mode": "soft_equal", "acc": 0.0, "thr": 0.5, "w": (1 / 3, 1 / 3, 1 / 3)}
    thr, acc = _best_threshold(y, oof_mat.mean(axis=1))
    best = {"mode": "soft_equal", "acc": acc, "thr": thr, "w": (1 / 3, 1 / 3, 1 / 3)}

    for w_lgb in np.linspace(0.05, 0.7, 14):
        for w_xgb in np.linspace(0.05, 0.55, 11):
            w_cat = 1.0 - w_lgb - w_xgb
            if w_cat < 0.1:
                continue
            blend = w_lgb * oof["lgb"] + w_xgb * oof["xgb"] + w_cat * oof["cat"]
            thr, acc = _best_threshold(y, blend, 0.42, 0.58)
            if acc > best["acc"]:
                best = {
                    "mode": "soft_vote",
                    "acc": acc,
                    "thr": thr,
                    "w": (float(w_lgb), float(w_xgb), float(w_cat)),
                }

    logreg = LogisticRegression(C=1.0, max_iter=3000)
    logreg.fit(oof_mat, y)
    oof_lr = logreg.predict_proba(oof_mat)[:, 1]
    thr, acc = _best_threshold(y, oof_lr)
    if acc > best["acc"]:
        best = {"mode": "logreg", "acc": acc, "thr": thr, "w": None}

    ridge = Ridge(alpha=1.0, random_state=42)
    ridge.fit(oof_mat, y.astype(float))
    oof_ridge = ridge.predict(oof_mat)
    thr, acc = _best_threshold(y, oof_ridge, 0.35, 0.65)
    if acc > best["acc"]:
        best = {"mode": "ridge", "acc": acc, "thr": thr, "w": None}

    if best["mode"] == "logreg":
        test_prob = logreg.predict_proba(pred_mat)[:, 1]
        oof_final = oof_lr
    elif best["mode"] == "ridge":
        test_prob = ridge.predict(pred_mat)
        oof_final = oof_ridge
    else:
        w_lgb, w_xgb, w_cat = best["w"]
        test_prob = w_lgb * pred["lgb"] + w_xgb * pred["xgb"] + w_cat * pred["cat"]
        oof_final = w_lgb * oof["lgb"] + w_xgb * oof["xgb"] + w_cat * oof["cat"]

    thr = best["thr"]
    single = {k: float(accuracy_score(y, (oof[k] >= 0.5).astype(int))) for k in oof}
    stack_lr_05 = float(accuracy_score(y, (oof_lr >= 0.5).astype(int)))
    print("OOF " + " ".join(f"{k}={v:.5f}" for k, v in single.items()) + f" logreg05={stack_lr_05:.5f}")
    print(
        f"best mode={best['mode']} thr={thr:.4f} OOF={best['acc']:.5f} w={best['w']} "
        f"(v2 trusted={V2_TRUSTED_OOF:.5f})",
        flush=True,
    )

    labels = (test_prob >= thr).astype(bool)
    OUT.mkdir(parents=True, exist_ok=True)
    sub_path = OUT / "submission_v3.csv"
    pd.DataFrame({"PassengerId": ids, "Transported": labels}).to_csv(sub_path, index=False)
    pd.DataFrame({"PassengerId": ids, "Transported": labels}).to_csv(OUT / "submission.csv", index=False)

    meta = {
        "oof_acc": float(best["acc"]),
        "mode": best["mode"],
        "weights": None
        if best["w"] is None
        else {"lgb": best["w"][0], "xgb": best["w"][1], "cat": best["w"][2]},
        "threshold": thr,
        "seeds": SEEDS,
        "folds": N_SPLITS,
        "single_oof": single,
        "logreg_oof_05": stack_lr_05,
        "logreg_coefs": logreg.coef_.ravel().tolist(),
        "ridge_coefs": ridge.coef_.ravel().tolist(),
        "catboost_tuned": CAT_FIXED,
        "lgbm_tuned": lgb_tuned,
        "catboost_gpu": False,
        "optuna_trials_lgb": OPTUNA_TRIALS_LGB,
        "optuna_folds": OPTUNA_FOLDS,
        "vs_v2_trusted": float(best["acc"] - V2_TRUSTED_OOF),
        "submit_ok": bool(best["acc"] >= 0.818),
        "note": "CatBoost Optuna skipped due to repeated process kills; fixed CPU params + LGBM Optuna",
    }
    (MODELS / "meta_v3.json").write_text(json.dumps(meta, indent=2))
    np.save(MODELS / "oof_v3.npy", oof_mat)
    np.save(MODELS / "pred_v3.npy", pred_mat)
    np.save(MODELS / "oof_final_v3.npy", oof_final)
    print(f"wrote {sub_path} submit_ok={meta['submit_ok']}", flush=True)
    return meta


if __name__ == "__main__":
    train_v3()
