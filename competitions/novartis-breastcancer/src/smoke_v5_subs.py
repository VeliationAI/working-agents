"""Smoke & stress test Sub 4, Sub 5, Sub 6 on the 920-row synthetic STUDYTYPE=1/2 shift suite + 6-row dummy test.
Also verifies UTF-8 without BOM for kernel-metadata.json, zero NaNs/infs, non-constant, low tie rate, ID order,
and pairwise prediction diversity between Sub 4 / 5 / 6 on STUDYTYPE=1 and STUDYTYPE=2.
"""
import importlib
import json
import os
import sys
import time
import numpy as np
import pandas as pd

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

BASE = r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\novartis-breastcancer"
STRESS_DIR = os.path.join(BASE, "models", "stress_920")
DATA_DIR = os.path.join(BASE, "data")


def check_metadata(name):
    mp = os.path.join(BASE, "notebooks", f"{name}_nb", "kernel-metadata.json")
    raw = open(mp, "rb").read()
    assert not raw.startswith(b"\xef\xbb\xbf"), f"{name} metadata has UTF-8 BOM!"
    meta = json.loads(raw.decode("utf-8"))
    assert meta["enable_internet"] in ("false", False), f"{name} internet must be disabled!"
    assert meta["enable_gpu"] in ("false", False), f"{name} gpu should be disabled!"
    assert meta["kernel_type"] == "notebook"
    nbp = os.path.join(BASE, "notebooks", f"{name}_nb", meta["code_file"])
    assert os.path.exists(nbp), f"Missing {nbp}"
    print(f"  [{name}] metadata OK (no BOM, internet=false, slug={meta['id']})")


def run_one(name, data_dir, n_rep, n_spl):
    nb_py_dir = os.path.join(BASE, "notebooks", name)
    if nb_py_dir not in sys.path:
        sys.path.insert(0, nb_py_dir)
    mod_name = f"novartis_{name}"
    if mod_name in sys.modules:
        del sys.modules[mod_name]
    mod = importlib.import_module(mod_name)
    full_folds = mod.N_REPEATS * mod.N_SPLITS
    mod.N_REPEATS = n_rep
    mod.N_SPLITS = n_spl
    mod.find_data_dir = lambda: data_dir
    out = os.path.join(BASE, "submissions", f"{name}_tmp_check.csv")
    os.environ["NBC_OUT"] = out
    os.environ.pop("NBC_OOF_OUT", None)
    t0 = time.time()
    mod.main()
    dt = time.time() - t0
    sub = pd.read_csv(out)
    te = pd.read_csv(os.path.join(data_dir, "test.csv"))
    ss = pd.read_csv(os.path.join(data_dir, "sample_submission.csv"))
    assert list(sub.columns) == ["USUBJID", "prediction"], f"Bad cols: {sub.columns}"
    assert len(sub) == len(te) == len(ss), "Row count mismatch"
    assert (sub["USUBJID"].astype(str).values == ss["USUBJID"].astype(str).values).all(), "USUBJID order mismatch!"
    p = sub["prediction"].to_numpy(float)
    assert np.all(np.isfinite(p)), "Non-finite prediction!"
    assert np.std(p) > 1e-4, "Constant prediction!"
    tie_rate = 1.0 - sub["prediction"].nunique() / len(sub)
    st = te["STUDYTYPE"].to_numpy()
    s1_std = np.std(p[st == 1]) if (st == 1).sum() > 1 else 0.0
    s2_std = np.std(p[st == 2]) if (st == 2).sum() > 1 else 0.0
    est_full = dt * (full_folds / max(n_rep * n_spl, 1))
    print(f"  [{name}] OK on {os.path.basename(data_dir)} ({len(sub)} rows, {n_rep}x{n_spl} in {dt:.1f}s -> est full {full_folds} folds ~{est_full/60:.1f} min) | min={p.min():.3f} max={p.max():.3f} s1_std={s1_std:.3f} s2_std={s2_std:.3f} tie={tie_rate:.4f}")
    os.remove(out)
    return p, st


def main():
    print("=== 1. Checking kernel-metadata.json (UTF-8 no BOM, offline) ===")
    for nm in ("sub4", "sub5", "sub6"):
        check_metadata(nm)

    print("\n=== 2. Running 920-row synthetic shift stress test (1x2-fold) ===")
    preds = {}
    st = None
    for nm in ("sub4", "sub5", "sub6"):
        p, st = run_one(nm, STRESS_DIR, 1, 2)
        preds[nm] = p

    print("\n=== 3. Running 6-row dummy Kaggle test check (1x2-fold, n<15 fallback) ===")
    for nm in ("sub4", "sub5", "sub6"):
        run_one(nm, DATA_DIR, 1, 2)

    print("\n=== 4. Pairwise Spearman/Pearson Diversity on 920-row Stress Test ===")
    from scipy.stats import spearmanr
    for label, m in [("STUDYTYPE=1 (n=346)", st == 1), ("STUDYTYPE=2 (n=574)", st == 2)]:
        print(f"  {label}:")
        for a, b in [("sub4", "sub5"), ("sub4", "sub6"), ("sub5", "sub6")]:
            r_s = spearmanr(preds[a][m], preds[b][m]).statistic
            print(f"    {a} vs {b}: spearman r = {r_s:.4f}")


if __name__ == "__main__":
    main()
