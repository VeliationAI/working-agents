"""Quick inspection of train_manifest.csv and first rows of train_curves_b01/b12."""
from __future__ import annotations
import json
from pathlib import Path
import pandas as pd

ROOT = Path(r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\rogii-wellbore")
man = pd.read_csv(ROOT / "data/train/train_manifest.csv", dtype=str)
print("Manifest shape:", man.shape)
print("Columns:", list(man.columns))
print(man.head(10))
print("\nPart counts:")
print(man[man.columns[1]].value_counts().sort_index())

sub = pd.read_csv(ROOT / "data/meta/sample_submission.csv", dtype=str)
print("\nSample sub shape:", sub.shape)
print("Overlap train/test IDs:", len(set(man["id"]) & set(sub["id"])))
print("Duplicate train IDs:", man["id"].duplicated().sum())
print("Duplicate test IDs:", sub["id"].duplicated().sum())

# Inspect 3 rows of b12
b12 = pd.read_csv(ROOT / "data/train/train_curves_b12.csv", dtype={"id": str}, nrows=5)
print("\nb12 columns:", list(b12.columns))
for _, r in b12.iterrows():
    curves = json.loads(r["curves"])
    zone = json.loads(r["zone"]) if pd.notna(r["zone"]) else None
    n_pts = sum(sum(1 for p in c if p is not None) for c in curves)
    n_gaps = sum(sum(1 for p in c if p is None) for c in curves)
    print(f"  id={r['id']} n_curves={len(curves)} n_pts={n_pts} n_gaps={n_gaps} zone={zone}")

# Check partial zip file content
pp = ROOT / "data/test/rogii-wellbore-test.zip.kaggle-partial"
if pp.exists():
    print("\n.kaggle-partial:", pp.read_text(errors="replace"))
