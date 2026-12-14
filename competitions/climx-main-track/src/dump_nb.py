import json
import sys
from pathlib import Path

nb = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
limit = int(sys.argv[2]) if len(sys.argv) > 2 else 30
for i, c in enumerate(nb["cells"][:limit]):
    src = "".join(c.get("source", []))
    if not src.strip():
        continue
    print(f"--- cell {i} ({c['cell_type']}) {len(src)} chars ---")
    print(src[:1200])
    print()
