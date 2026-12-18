import json
from pathlib import Path

nb_path = Path(r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\name-that-llm\kaggle\ntl_top_stack\ntl-top-stack-calibration.ipynb")
nb = json.loads(nb_path.read_text(encoding="utf-8"))
print(f"Total cells: {len(nb['cells'])}")
for i, c in enumerate(nb["cells"]):
    src = "".join(c["source"])
    first_lines = "\n".join(src.splitlines()[:8])
    print(f"\n--- Cell {i} ({c['cell_type']}, {len(src)} chars, {len(src.splitlines())} lines) ---")
    print(first_lines)
