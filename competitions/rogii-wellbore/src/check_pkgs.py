import importlib
for pkg in ["torch","torchvision","segmentation_models_pytorch","timm","cv2","tifffile","imagecodecs","PIL","skimage","scipy","matplotlib","albumentations","numba","sklearn"]:
    try:
        m = importlib.import_module(pkg)
        print(f"{pkg}: {getattr(m, '__version__', 'ok')}")
    except Exception as e:
        print(f"{pkg}: MISSING ({e})")
