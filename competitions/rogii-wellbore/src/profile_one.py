"""Profile exact ms breakdown of load_rgb, downsample, GPU forward, naive_cc, tracker on 1 b12 well."""
import math, sys, time
from pathlib import Path
import numpy as np
import torch

ROOT = Path(r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\rogii-wellbore")
sys.path.insert(0, str(ROOT))
from src.prep_cache_eda import downsample_2x_min_mean, load_rgb
from src.eval_and_infer import load_models, predict_window_batch
from src.tracker import extract_curves_window_naive_cc, extract_curves_window_tracker

tifs = sorted((Path(r"C:\Users\akhil\AppData\Local\rogii_data\train\train_images_b12")).glob("*.tif"))
print("First 5 b12 TIFFs:", [(p.name, round(p.stat().st_size/1e6, 2)) for p in tifs[:5]], flush=True)
p = tifs[0]

t0 = time.time()
img = load_rgb(p)
t1 = time.time()
print(f"load_rgb({p.name}): shape={img.shape} {t1-t0:.2f}s", flush=True)

img6 = downsample_2x_min_mean(img)
t2 = time.time()
print(f"downsample_2x: shape={img6.shape} {t2-t1:.2f}s", flush=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
models = load_models([ROOT / "checkpoints/baseline_r18_3ch.pt"], device)

h2, w2 = img6.shape[:2]
win_h, pad_y = 800, 64
pw = (32 - w2 % 32) % 32
padded = np.pad(img6[:min(h2, 4000)], ((pad_y, pad_y), (0, pw), (0, 0)), mode="edge")
n_wins = min(4, math.ceil(min(h2, 3200) / win_h))
tiles = [padded[wi * win_h : wi * win_h + win_h + 2 * pad_y] for wi in range(n_wins)]

t3 = time.time()
probs, _ = predict_window_batch(models, tiles, device, need_emb=False)
torch.cuda.synchronize()
t4 = time.time()
print(f"GPU forward ({n_wins} tiles of {tiles[0].shape}): {t4-t3:.2f}s ({(t4-t3)/n_wins:.3f}s/win)", flush=True)

t5 = time.time()
c_cc = extract_curves_window_naive_cc(probs[0, pad_y:pad_y+win_h, :w2], mask_thr=0.5)
t6 = time.time()
c_tr = extract_curves_window_tracker(probs[0, pad_y:pad_y+win_h, :w2], img6[:win_h, :w2, 0:3], None, mask_thr=0.5)
t7 = time.time()
print(f"naive_cc: {t6-t5:.3f}s ({len(c_cc)} curves) | tracker: {t7-t6:.3f}s ({len(c_tr)} curves)", flush=True)
