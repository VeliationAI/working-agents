import os, sys, time
import numpy as np
import pandas as pd

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

BASE = r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\novartis-breastcancer"
sys.path.insert(0, os.path.join(BASE, "notebooks", "sub2"))
import novartis_sub2 as s2

# 1. Check feature building on real train/test and stress_920
for label, ddir in [("real", os.path.join(BASE, "data")), ("stress_920", os.path.join(BASE, "models", "stress_920"))]:
    ft, mt = s2.build_features(ddir, "test")
    ft = s2.add_v3_features(ft, mt, ddir, "test")
    n_inf = int(np.isinf(ft.select_dtypes(include=[np.number]).to_numpy()).sum())
    print(f"[{label}] test shape={ft.shape}, n_inf={n_inf}, STUDYTYPE={mt['STUDYTYPE'].value_counts().to_dict()}")
    assert len(ft) == len(mt) and n_inf == 0

# 2. Check 1x2-fold end-to-end run on stress_920!
s2.N_REPEATS = 1
s2.N_SPLITS = 2
orig_find = s2.find_data_dir
s2.find_data_dir = lambda: os.path.join(BASE, "models", "stress_920")
os.environ["NBC_OUT"] = os.path.join(BASE, "submissions", "sub2_stress_tmp.csv")
t0 = time.time()
s2.main()
sub = pd.read_csv(os.environ["NBC_OUT"])
print(f"Stress 1x2-fold OK in {time.time()-t0:.1f}s | rows={len(sub)}, min={sub['prediction'].min():.4f}, max={sub['prediction'].max():.4f}, std={sub['prediction'].std():.4f}")
assert len(sub) == 920 and np.all(np.isfinite(sub["prediction"]))
os.remove(os.environ["NBC_OUT"])
