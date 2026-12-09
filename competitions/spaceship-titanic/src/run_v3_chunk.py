"""Run a few Optuna trials then exit (resume-safe). Use until studies are full, then train_v3."""

from __future__ import annotations

import argparse
import sys

import optuna
import pandas as pd

from .features import CAT_COLS, engineer
from . import train_v3 as tv


def _n_complete(url: str, name: str) -> int:
    try:
        s = optuna.load_study(study_name=name, storage=url)
        return sum(1 for t in s.trials if t.state.name == "COMPLETE")
    except Exception:
        return 0


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--chunk", type=int, default=3, help="max new trials this process")
    p.add_argument("--final", action="store_true", help="run full train_v3 after optuna ready")
    args = p.parse_args()

    cat_db = f"sqlite:///{(tv.STUDY_DIR / 'cat_v3.db').as_posix()}"
    lgb_db = f"sqlite:///{(tv.STUDY_DIR / 'lgb_v3.db').as_posix()}"
    nc = _n_complete(cat_db, "cat_v3")
    nl = _n_complete(lgb_db, "lgb_v3")
    print(f"status cat={nc}/{tv.OPTUNA_TRIALS_CAT} lgb={nl}/{tv.OPTUNA_TRIALS_LGB}", flush=True)

    if nc >= tv.OPTUNA_TRIALS_CAT and nl >= tv.OPTUNA_TRIALS_LGB:
        if args.final:
            tv.train_v3()
            return 0
        print("OPTUNA_READY", flush=True)
        return 0

    if args.chunk <= 0:
        print("OPTUNA_PENDING", flush=True)
        return 0

    train = pd.read_csv(tv.DATA / "train.csv")
    test = pd.read_csv(tv.DATA / "test.csv")
    X, X_test, y = engineer(train, test)
    X_num, _ = tv._prepare_matrix(X, X_test)
    cat_features = [c for c in CAT_COLS if c in X.columns]

    if nc < tv.OPTUNA_TRIALS_CAT:
        tv.OPTUNA_TRIALS_CAT = min(tv.OPTUNA_TRIALS_CAT, nc + args.chunk)
        tv._optuna_catboost(X, y, cat_features)
    else:
        tv.OPTUNA_TRIALS_LGB = min(tv.OPTUNA_TRIALS_LGB, nl + args.chunk)
        tv._optuna_lgbm(X_num, y)
    return 0


if __name__ == "__main__":
    sys.exit(main())
