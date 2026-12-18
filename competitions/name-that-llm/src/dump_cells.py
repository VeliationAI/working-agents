import json
from pathlib import Path

nb_path = Path(r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\name-that-llm\kaggle\ntl_top_stack\ntl-top-stack-calibration.ipynb")
nb = json.loads(nb_path.read_text(encoding="utf-8"))
for idx in [13, 15, 56]:
    print(f"================ CELL {idx} ================")
    print("".join(nb["cells"][idx]["source"]))
