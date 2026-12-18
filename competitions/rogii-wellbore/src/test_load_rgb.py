from pathlib import Path
import numpy as np
import tifffile
from PIL import Image
Image.MAX_IMAGE_PIXELS = None

def load_rgb_fixed(path: Path) -> np.ndarray:
    with tifffile.TiffFile(str(path)) as tf:
        pg = tf.pages[0]
        photo = int(pg.photometric)
        cmap = pg.colormap
        arr = tf.asarray()
    if photo == 3 and cmap is not None:
        # TIFF palette: (3, 2**bps) uint16 -> (2**bps, 3) uint8
        lut = (cmap.T >> 8).astype(np.uint8) if cmap.max() > 255 else cmap.T.astype(np.uint8)
        arr = lut[arr.astype(np.int32)]
    else:
        if arr.dtype == np.bool_:
            arr = arr.astype(np.uint8) * 255
        elif arr.dtype == np.uint16:
            arr = (arr >> 8).astype(np.uint8)
        elif arr.dtype != np.uint8:
            mx = float(arr.max())
            if mx <= 1.0:
                arr = (arr * 255.0).clip(0, 255).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            if photo == 0:  # MINISWHITE
                arr = 255 - arr
            arr = np.stack([arr, arr, arr], axis=-1)
        elif arr.shape[-1] == 4:
            # Alpha composite over white if alpha exists
            alpha = arr[..., 3:4].astype(np.float32) / 255.0
            arr = (arr[..., :3].astype(np.float32) * alpha + 255.0 * (1.0 - alpha)).astype(np.uint8)
    return np.ascontiguousarray(arr)

for p_str in [
    r"C:\Users\akhil\AppData\Local\rogii_data\test\test_images_01\0122b4c7.tif",
    r"C:\Users\akhil\AppData\Local\rogii_data\test\test_images_01\010427c0.tif",
    r"C:\Users\akhil\AppData\Local\rogii_data\test\test_images_01\003bf3a0.tif",
]:
    p = Path(p_str)
    if not p.exists():
        hits = list(Path(r"C:\Users\akhil\AppData\Local\rogii_data").rglob(p.name))
        if not hits:
            continue
        p = hits[0]
    a = load_rgb_fixed(p)
    b = np.asarray(Image.open(p).convert("RGB"))
    diff = np.abs(a.astype(int) - b.astype(int)).mean()
    print(f"{p.name}: shape={a.shape} mean_fixed={a.mean():.2f} mean_pil={b.mean():.2f} max_diff={np.abs(a.astype(int)-b.astype(int)).max()} mean_diff={diff:.4f}")
