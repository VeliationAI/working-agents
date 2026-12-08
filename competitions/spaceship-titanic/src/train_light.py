"""Light CPU-only trainer: Optuna CatBoost (20 trials) + single-seed 5-fold Cat+LGBM.

Designed for a 16GB laptop where heavy multi-seed trains get killed mid-run.
Progress is flushed to logs/train_light.log and models/meta_light.json after each stage.
No CatBoost GPU. No parallel job spawning.
"""

from __future__ import annotations

import json
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from catboost import CatBoostClassifier, Pool
from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold

from .features import CAT_COLS, engineer

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "submissions"
MODELS = ROOT / "models"
LOG_DIR = ROOT / "logs"
LOG_PATH = LOG_DIR / "train_light.log"

N_SPLITS = 5
SEED = 42
OPTUNA_TRIALS = 20
OPTUNA_FOLDS = 3
# Keep thread pressure low on 16GB machines.
CAT_THREADS = 4
LGB_JOBS = 2


class Tee:
    def __init__(self, path: Path) -> None:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.path = path
        self._fh = path.open("a", encoding="utf-8")

    def write(self, s: str) -> None:
        sys.__stdout__.write(s)
        sys.__stdout__.flush()
        self._fh.write(s)
        self._fh.flush()

    def flush(self) -> None:
        sys.__stdout__.flush()
        self._fh.flush()

    def close(self) -> None:
        self._fh.close()


def log(msg: str) -> None:
    ts = datetime.now(timezone.utc).strftime("%H:%M:%S")
    print(f"[{ts}] {msg}", flush=True)


def _prepare_matrix(X: pd.DataFrame, X_test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    Xc, Xt = X.copy(), X_test.copy()
    for c in [c for c in CAT_COLS if c in Xc.columns]:
        vals = pd.Categorical(pd.concat([Xc[c], Xt[c]], ignore_index=True))
        codes = vals.codes
        Xc[c] = codes[: len(Xc)]
        Xt[c] = codes[len(Xc) :]
    return Xc, Xt


def _save_meta(payload: dict) -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    path = MODELS / "meta_light.json"
    path.write_text(json.dumps(payload, indent=2))
    log(f"checkpoint -> {path}")


def _cat_params(trial: optuna.Trial | None = None, seed: int = 42, **overrides) -> dict:
    if trial is None:
        base = dict(
            iterations=2000,
            learning_rate=0.03,
            depth=6,
            l2_leaf_reg=5.0,
            random_strength=0.5,
            bagging_temperature=0.2,
            border_count=128,
            min_data_in_leaf=1,
        )
    else:
        # Shorter trials for Optuna so a 20-trial study fits RAM/time budget.
        base = dict(
            iterations=900,
            learning_rate=trial.suggest_float("learning_rate", 0.015, 0.08, log=True),
            depth=trial.suggest_int("depth", 4, 7),
            l2_leaf_reg=trial.suggest_float("l2_leaf_reg", 1.0, 10.0, log=True),
            random_strength=trial.suggest_float("random_strength", 0.0, 1.2),
            bagging_temperature=trial.suggest_float("bagging_temperature", 0.0, 0.8),
            border_count=trial.suggest_categorical("border_count", [64, 128]),
            min_data_in_leaf=trial.suggest_int("min_data_in_leaf", 1, 30),
        )
    base.update(
        random_seed=seed,
        verbose=False,
        loss_function="Logloss",
        eval_metric="Accuracy",
        early_stopping_rounds=120 if trial is not None else 150,
        allow_writing_files=False,
        task_type="CPU",
        thread_count=CAT_THREADS,
    )
    base.update(overrides)
    return base


def _optuna_catboost(X: pd.DataFrame, y: pd.Series, cat_features: list[str]) -> dict:
    skf = StratifiedKFold(n_splits=OPTUNA_FOLDS, shuffle=True, random_state=SEED)
    done = {"n": 0}

    def objective(trial: optuna.Trial) -> float:
        scores = []
        params = _cat_params(trial, seed=SEED)
        for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
            model = CatBoostClassifier(**params)
            model.fit(
                Pool(X.iloc[tr_idx], y.iloc[tr_idx], cat_features=cat_features),
                eval_set=Pool(X.iloc[va_idx], y.iloc[va_idx], cat_features=cat_features),
                use_best_model=True,
            )
            p = model.predict_proba(X.iloc[va_idx])[:, 1]
            scores.append(accuracy_score(y.iloc[va_idx], (p >= 0.5).astype(int)))
        mean = float(np.mean(scores))
        done["n"] += 1
        log(f"optuna trial={done['n']}/{OPTUNA_TRIALS} mean={mean:.5f} folds={scores}")
        return mean

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=OPTUNA_TRIALS, show_progress_bar=False)
    log(f"optuna best={study.best_value:.5f} params={study.best_params}")
    best = dict(study.best_params)
    best["iterations"] = 2500
    _save_meta(
        {
            "stage": "optuna_done",
            "optuna_best": study.best_value,
            "optuna_params": study.best_params,
            "final_cat_params": best,
            "ts": datetime.now(timezone.utc).isoformat(),
        }
    )
    return best


def train_light() -> dict:
    t0 = time.time()
    log("=== train_light start (CPU only, 1 job) ===")
    log(f"config trials={OPTUNA_TRIALS} optuna_folds={OPTUNA_FOLDS} final_folds={N_SPLITS} seed={SEED}")

    train = pd.read_csv(DATA / "train.csv")
    test = pd.read_csv(DATA / "test.csv")
    ids = test["PassengerId"].copy()
    X, X_test, y = engineer(train, test)
    X_num, X_test_num = _prepare_matrix(X, X_test)
    cat_features = [c for c in CAT_COLS if c in X.columns]
    log(f"data train={X.shape} test={X_test.shape} cats={len(cat_features)}")

    tuned = _optuna_catboost(X, y, cat_features)

    oof_cat = np.zeros(len(X))
    oof_lgb = np.zeros(len(X))
    pred_cat = np.zeros(len(X_test))
    pred_lgb = np.zeros(len(X_test))

    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
        y_tr, y_va = y.iloc[tr_idx], y.iloc[va_idx]
        log(f"fold {fold}/{N_SPLITS} catboost...")

        cat = CatBoostClassifier(**_cat_params(None, seed=SEED + fold, **tuned))
        cat.fit(
            Pool(X.iloc[tr_idx], y_tr, cat_features=cat_features),
            eval_set=Pool(X.iloc[va_idx], y_va, cat_features=cat_features),
            use_best_model=True,
        )
        oof_cat[va_idx] = cat.predict_proba(X.iloc[va_idx])[:, 1]
        pred_cat += cat.predict_proba(X_test)[:, 1] / N_SPLITS
        cat_acc = accuracy_score(y_va, (oof_cat[va_idx] >= 0.5).astype(int))

        log(f"fold {fold}/{N_SPLITS} lightgbm...")
        lgb = LGBMClassifier(
            n_estimators=2500,
            learning_rate=0.03,
            num_leaves=40,
            min_child_samples=35,
            subsample=0.85,
            colsample_bytree=0.75,
            reg_alpha=0.2,
            reg_lambda=1.5,
            random_state=SEED + fold,
            n_jobs=LGB_JOBS,
        )
        lgb.fit(
            X_num.iloc[tr_idx],
            y_tr,
            eval_set=[(X_num.iloc[va_idx], y_va)],
            callbacks=[early_stopping(150), log_evaluation(0)],
        )
        oof_lgb[va_idx] = lgb.predict_proba(X_num.iloc[va_idx])[:, 1]
        pred_lgb += lgb.predict_proba(X_test_num)[:, 1] / N_SPLITS
        lgb_acc = accuracy_score(y_va, (oof_lgb[va_idx] >= 0.5).astype(int))
        log(f"fold={fold} cat={cat_acc:.4f} lgb={lgb_acc:.4f}")

        _save_meta(
            {
                "stage": f"fold_{fold}_done",
                "folds_done": fold,
                "fold_cat": cat_acc,
                "fold_lgb": lgb_acc,
                "optuna_params": tuned,
                "elapsed_sec": round(time.time() - t0, 1),
                "ts": datetime.now(timezone.utc).isoformat(),
            }
        )

    best = {"w_cat": 0.6, "acc": 0.0, "thr": 0.5}
    for w_cat in np.linspace(0.4, 0.8, 9):
        blend = w_cat * oof_cat + (1.0 - w_cat) * oof_lgb
        for thr in np.linspace(0.46, 0.54, 17):
            acc = accuracy_score(y, (blend >= thr).astype(int))
            if acc > best["acc"]:
                best = {"w_cat": float(w_cat), "acc": float(acc), "thr": float(thr)}

    w_cat = best["w_cat"]
    w_lgb = 1.0 - w_cat
    thr = best["thr"]
    log(
        f"OOF cat={accuracy_score(y, (oof_cat >= 0.5).astype(int)):.5f} "
        f"lgb={accuracy_score(y, (oof_lgb >= 0.5).astype(int)):.5f}"
    )
    log(f"best blend w_cat={w_cat:.2f} w_lgb={w_lgb:.2f} thr={thr:.3f} OOF={best['acc']:.5f}")

    test_blend = w_cat * pred_cat + w_lgb * pred_lgb
    labels = (test_blend >= thr).astype(bool)
    OUT.mkdir(parents=True, exist_ok=True)
    sub_path = OUT / "submission_light.csv"
    pd.DataFrame({"PassengerId": ids, "Transported": labels}).to_csv(sub_path, index=False)

    meta = {
        "stage": "complete",
        "oof_acc": best["acc"],
        "oof_cat": float(accuracy_score(y, (oof_cat >= 0.5).astype(int))),
        "oof_lgb": float(accuracy_score(y, (oof_lgb >= 0.5).astype(int))),
        "weights": {"cat": w_cat, "lgb": w_lgb},
        "threshold": thr,
        "seed": SEED,
        "folds": N_SPLITS,
        "optuna_trials": OPTUNA_TRIALS,
        "optuna_params": tuned,
        "elapsed_sec": round(time.time() - t0, 1),
        "submission": str(sub_path),
        "baseline_lb": 0.80570,
        "ts": datetime.now(timezone.utc).isoformat(),
    }
    _save_meta(meta)
    log(f"wrote {sub_path}")
    log(f"=== train_light done in {meta['elapsed_sec']}s OOF={meta['oof_acc']:.5f} ===")
    return meta


if __name__ == "__main__":
    tee = Tee(LOG_PATH)
    sys.stdout = tee  # type: ignore[assignment]
    sys.stderr = tee  # type: ignore[assignment]
    try:
        train_light()
    except Exception as exc:
        log(f"FATAL: {type(exc).__name__}: {exc}")
        raise
    finally:
        tee.close()
