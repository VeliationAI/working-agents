import json, os

for d, fn in [
    ("tmp_ref1", "novartis-lb-0-71-clinical-cox-domain-ranks.ipynb"),
    ("tmp_ref2", "day-99-ranking-breast-cancer-progression.ipynb"),
]:
    p = os.path.join(r"C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\novartis-breastcancer\reports", d, fn)
    nb = json.load(open(p, encoding="utf-8"))
    print(f"\n==================== {fn} ({len(nb['cells'])} cells) ====================")
    for i, c in enumerate(nb["cells"]):
        src = "".join(c["source"])
        if c["cell_type"] == "markdown":
            print(f"[MD {i}] {src[:300].strip()}")
        else:
            lines = [l for l in src.splitlines() if l.strip()]
            head = [l for l in lines if l.startswith(("def ", "class ", "# ", "import ", "from ")) or "C-index" in l or "CV" in l or "alpha" in l or "weights" in l][:12]
            print(f"[CODE {i} ({len(lines)}L)] " + " | ".join(head)[:350])
