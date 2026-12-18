import json
import uuid
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

folder = Path(__file__).resolve().parent
nb_path = folder / "furfund-validation.ipynb"
nb = json.loads(nb_path.read_text(encoding="utf-8"))

new_setup = '''from pathlib import Path
import json, math
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

def find_csv(name_parts):
    roots = [Path('/kaggle/input'), Path('../data'), Path('data')]
    for root in roots:
        if not root.exists():
            continue
        for p in root.rglob('*.csv'):
            s = str(p).replace('\\\\', '/').lower()
            if all(part.lower() in s for part in name_parts):
                return p
    return None

print('input tree:')
inp = Path('/kaggle/input')
if inp.exists():
    for p in sorted(inp.rglob('*'))[:60]:
        print(' ', p)

PAW = find_csv(['pawpularity', 'train.csv'])
ADO = find_csv(['adoption-prediction', 'train', 'train.csv'])
if ADO is None:
    ADO = find_csv(['adoption', 'train.csv'])
print('PAW', PAW)
print('ADO', ADO)
assert PAW is not None and ADO is not None, 'Could not locate starter CSVs'
'''

for cell in nb["cells"]:
    if cell.get("cell_type") == "code" and any(
        "ROOT = Path" in line or "find_csv" in line for line in cell.get("source", [])
    ):
        if any("import lightgbm" in line for line in cell.get("source", [])):
            cell["source"] = [line + "\n" for line in new_setup.splitlines()]
            # keep trailing newline style
            cell["source"] = [l if l.endswith("\n") else l + "\n" for l in new_setup.splitlines(True)]
            break

for cell in nb["cells"]:
    cell.setdefault("id", uuid.uuid4().hex[:12])

nb_path.write_text(json.dumps(nb, indent=1), encoding="utf-8")

meta = {
    "id": "akhilchintu987/furfund-petfinder-ai-fur-good-validation",
    "title": "FurFund PetFinder AI Fur Good Validation",
    "code_file": "furfund-validation.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": False,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [],
    "competition_sources": ["petfinder-ai-fur-good"],
    "kernel_sources": [],
    "model_sources": [],
}
(folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

api = KaggleApi()
api.authenticate()
resp = api.kernels_push(str(folder))
print("url", resp.url)
print("version", resp.version_number)
print("error", resp.error)
