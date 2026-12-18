import os, sys, time
import numpy as np
import pandas as pd
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
BASE = r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\novartis-breastcancer"
sys.path.insert(0, os.path.join(BASE, "notebooks", "sub3"))
import novartis_sub3 as s3
s3.N_REPEATS = 1
s3.N_SPLITS = 2
s3.find_data_dir = lambda: os.path.join(BASE, "models", "stress_920")
out = os.path.join(BASE, "submissions", "sub3_stress_tmp.csv")
os.environ["NBC_OUT"] = out
os.environ.pop("NBC_OOF_OUT", None)
t0 = time.time()
s3.main()
sub = pd.read_csv(out)
assert len(sub) == 920 and np.all(np.isfinite(sub["prediction"]))
print(f"Sub3 stress 1x2-fold OK in {time.time()-t0:.1f}s | min={sub['prediction'].min():.4f} max={sub['prediction'].max():.4f}")
os.remove(out)
