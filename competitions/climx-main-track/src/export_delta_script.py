import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
nb = json.loads((root / "notebooks" / "climx-baseline-lb-0-03368.ipynb").read_text(encoding="utf-8"))
parts = []
for c in nb["cells"]:
    if c["cell_type"] != "code":
        continue
    parts.append("".join(c.get("source", [])))
code = "\n\n".join(parts)

lite = str(root / "repo" / "ClimX" / "data" / "lite")
work = str(root / "work")
out_dir = str(root / "submissions")

replacements = [
    ("LITE_DIR      = None", f"LITE_DIR      = r'{lite}'"),
    ("WORK_DIR      = '/tmp/climx'", f"WORK_DIR      = r'{work}'"),
    ("OUT_DIR       = '/kaggle/working' if ON_KAGGLE else '.'", f"OUT_DIR       = r'{out_dir}'"),
    ("RUN_FULL_VALIDATION=True", "RUN_FULL_VALIDATION=False"),
    ("RUN_FULL_VALIDATION = True", "RUN_FULL_VALIDATION = False"),
]
for a, b in replacements:
    if a in code:
        code = code.replace(a, b)
        print("patched", a[:40])
    else:
        print("missing", a[:40])

out = root / "src" / "delta_map_fullres.py"
out.write_text(code, encoding="utf-8")
print("wrote", out, out.stat().st_size)
