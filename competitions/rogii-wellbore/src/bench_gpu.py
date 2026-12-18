import time, torch, segmentation_models_pytorch as smp
import numpy as np, cv2
from pathlib import Path
import sys
sys.path.insert(0, r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\rogii-wellbore")
from src.prep_cache_eda import downsample_2x_min_mean

# Test new downsample speed
dummy = np.random.randint(0, 255, (26042, 1960, 3), dtype=np.uint8)
t0 = time.time()
d6 = downsample_2x_min_mean(dummy)
print(f"NEW downsample_2x (26042x1960): {time.time()-t0:.3f}s", flush=True)
del dummy, d6

device = torch.device("cuda")
torch.backends.cudnn.benchmark = True
for name, arch, ch in [
    ("resnet18", "unet", 6),
    ("mobilenet_v2", "unet", 6),
    ("timm-mobilenetv3_large_100", "unet", 6),
    ("resnet34", "unet", 6),
]:
    m = smp.Unet(encoder_name=name, encoder_weights=None, in_channels=ch, classes=10).to(device).eval()
    x = torch.randn(4, ch, 928, 864, device=device)  # ~1700/2 = 850 -> 864
    with torch.no_grad(), torch.amp.autocast("cuda"):
        for _ in range(3):
            _ = m(x)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(10):
            _ = m(x)
        torch.cuda.synchronize()
        dt = time.time() - t0
    tiles_per_s = 40.0 / dt
    mp_per_s = tiles_per_s * (800 * 850) / 1e6
    est_min_1000 = 24530.0 / mp_per_s / 60.0
    print(f"{name:30s} | {dt/10*1000:6.1f} ms/batch4 | {tiles_per_s:5.1f} tiles/s | {mp_per_s:5.1f} MP/s | est 1000 test = {est_min_1000:5.1f} min", flush=True)
