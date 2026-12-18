import json, os

BASE = r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\novartis-breastcancer\reports"
nb1 = json.load(open(os.path.join(BASE, "tmp_ref1", "novartis-lb-0-71-clinical-cox-domain-ranks.ipynb"), encoding="utf-8"))
nb2 = json.load(open(os.path.join(BASE, "tmp_ref2", "day-99-ranking-breast-cancer-progression.ipynb"), encoding="utf-8"))

print("=== REF1 Cell 23 (trial_shift) ===")
print("".join(nb1["cells"][23]["source"])[:2500])
print("\n=== REF1 Cell 34 (DomainBlend) ===")
print("".join(nb1["cells"][34]["source"])[:2500])
print("\n=== REF2 Cell 9 (horizon_risk) ===")
print("".join(nb2["cells"][9]["source"])[:2500])
print("\n=== REF2 Cell 11 & 22 & 24 (weights & clinical_views) ===")
print("".join(nb2["cells"][11]["source"])[:1500])
print("".join(nb2["cells"][22]["source"])[:1000])
print("".join(nb2["cells"][24]["source"])[:2000])
