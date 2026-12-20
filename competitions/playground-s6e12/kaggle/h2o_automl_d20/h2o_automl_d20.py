"""H2O AutoML on canonical 5-fold CV. Saves OOF and test predictions. Does not submit."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "h2o"])

import h2o  # noqa: E402
from h2o.automl import H2OAutoML  # noqa: E402

INPUT = Path("/kaggle/input")
OUT = Path("/kaggle/working")


def find_csv(name: str) -> Path:
    matches = list(INPUT.rglob(name))
    comp = [p for p in matches if "playground-series-s6e12" in str(p)]
    if comp:
        return comp[0]
    if matches:
        return matches[0]
    raise FileNotFoundError(name)


def main() -> None:
    t0 = time.time()
    train = pd.read_csv(find_csv("train.csv"))
    test = pd.read_csv(find_csv("test.csv"))
    y = (train["attrition"].astype(str) == "Yes").to_numpy(int)
    features = [c for c in train.columns if c not in {"id", "attrition"}]
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=42).split(train, y))

    h2o.init(max_mem_size="12G", nthreads=-1)
    oof = np.zeros(len(train), dtype=np.float64)
    test_pred = np.zeros(len(test), dtype=np.float64)
    fold_scores = []
    leaders = []

    test_h = h2o.H2OFrame(test[features])
    for fold, (tr, va) in enumerate(folds):
        fit_df = train.iloc[tr][features + ["attrition"]].copy()
        val_df = train.iloc[va][features].copy()
        fit_h = h2o.H2OFrame(fit_df)
        val_h = h2o.H2OFrame(val_df)
        fit_h["attrition"] = fit_h["attrition"].asfactor()

        aml = H2OAutoML(
            max_runtime_secs=12 * 60,
            seed=42,
            sort_metric="AUC",
            nfolds=3,
            verbosity="info",
            project_name=f"s6e12_h2o_fold{fold}",
        )
        aml.train(x=features, y="attrition", training_frame=fit_h)
        p_va = aml.leader.predict(val_h).as_data_frame()["Yes"].to_numpy()
        p_te = aml.leader.predict(test_h).as_data_frame()["Yes"].to_numpy()
        oof[va] = p_va
        test_pred += p_te / len(folds)
        auc = float(roc_auc_score(y[va], p_va))
        fold_scores.append(auc)
        leaders.append(str(aml.leader.model_id))
        print(f"fold {fold}: AUC {auc:.6f} leader={aml.leader.model_id} elapsed={time.time()-t0:.0f}s", flush=True)
        lb = aml.leaderboard.as_data_frame()
        lb.to_csv(OUT / f"h2o_leaderboard_fold{fold}.csv", index=False)
        h2o.remove(fit_h)
        h2o.remove(val_h)

    np.save(OUT / "oof_h2o_automl.npy", oof)
    np.save(OUT / "test_h2o_automl.npy", test_pred)
    pd.DataFrame({"id": train["id"], "attrition": oof}).to_csv(OUT / "oof_h2o_automl.csv", index=False)
    pd.DataFrame({"id": test["id"], "attrition": test_pred}).to_csv(OUT / "submission_h2o_automl.csv", index=False)
    summary = {
        "oof_auc": float(roc_auc_score(y, oof)),
        "fold_auc": fold_scores,
        "leaders": leaders,
        "split": "StratifiedKFold(5, shuffle=True, random_state=42)",
        "seconds": time.time() - t0,
        "submitted": False,
    }
    (OUT / "h2o_automl_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    h2o.cluster().shutdown()


if __name__ == "__main__":
    main()
