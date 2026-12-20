"""Extract notebook markdown/code and dump agent-like cells."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFS = ROOT / "refs"
OUT = ROOT / "refs" / "_extracted"


def cell_source(cell) -> str:
    src = cell.get("source", "")
    if isinstance(src, list):
        return "".join(src)
    return str(src)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    extra = [
        "busyaprime/ptcg-bo3-agent-one-line-seat-fix-lb-1132-4",
        "longnguyen3774/rule-based-agent-for-dhelmise",
        "busyaprime/pokemon-tcg-ai-battle-live-meta",
    ]
    print("refs dirs:")
    for d in sorted(REFS.iterdir()):
        if d.is_dir():
            print(" ", d.name, [p.name for p in d.iterdir()])

    for nb_path in sorted(REFS.rglob("*.ipynb")):
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        cells = nb.get("cells", [])
        dest = OUT / (nb_path.parent.name + ".txt")
        parts = [f"# {nb_path}\n# cells={len(cells)}\n"]
        print(f"\n===== {nb_path.parent.name} cells={len(cells)} =====")
        for i, cell in enumerate(cells):
            src = cell_source(cell)
            kind = cell.get("cell_type")
            preview = src.strip().replace("\n", " | ")[:180]
            print(f"  [{i:02d} {kind}] {preview}")
            parts.append(f"\n\n===== CELL {i} ({kind}) =====\n{src}")
        dest.write_text("".join(parts), encoding="utf-8")
        print("  wrote", dest, "chars", dest.stat().st_size)


if __name__ == "__main__":
    main()
