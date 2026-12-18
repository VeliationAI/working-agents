"""Inspect dtypes, min/max, and photometric interpretation of 1-channel & CCITT-4 TIFFs."""
from pathlib import Path
import numpy as np
import tifffile

for label, root in [
    ("train", Path(r"C:\Users\akhil\AppData\Local\rogii_data\train")),
    ("test", Path(r"C:\Users\akhil\AppData\Local\rogii_data\test")),
]:
    combos = {}
    samples = {}
    for p in sorted(root.rglob("*.tif")):
        with tifffile.TiffFile(str(p)) as tf:
            pg = tf.pages[0]
            key = (pg.samplesperpixel, pg.bitspersample, str(pg.dtype), str(pg.photometric), str(pg.compression))
            combos[key] = combos.get(key, 0) + 1
            if key not in samples:
                samples[key] = p
    print(f"\n=== {label.upper()} ===")
    for k, cnt in sorted(combos.items(), key=lambda x: -x[1]):
        p = samples[k]
        arr = tifffile.imread(str(p))
        print(f"  cnt={cnt:4d} | ch={k[0]} bps={k[1]} dtype={k[2]} photo={k[3]} comp={k[4]} | ex={p.name} arr.dtype={arr.dtype} min={arr.min()} max={arr.max()} mean={arr.mean():.3f}")
