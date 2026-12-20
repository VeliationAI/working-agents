"""Extract verifier/rules text from public notebooks and fetch Kaggle overview pages."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFS = ROOT / "refs"
OUT = ROOT / "tmp_lb" / "extracted"
OUT.mkdir(parents=True, exist_ok=True)


def cells_text(nb_path: Path) -> str:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    parts = []
    for i, c in enumerate(nb.get("cells", [])):
        src = "".join(c.get("source", []))
        parts.append(f"\n\n===== CELL {i} ({c.get('cell_type')}) =====\n{src}")
    return "".join(parts)


def main():
    notebooks = [
        REFS / "getting-started" / "getting-started.ipynb",
        REFS / "santa-2026-public-program-portfolio" / "santa-2026-public-program-portfolio.ipynb",
        REFS / "santa-2026-132391-step-public-baseline" / "santa-2026-132391-step-public-baseline.ipynb",
        REFS / "santa-2026-open-frontier-lb-124-191" / "santa-2026-open-frontier-lb-124-191.ipynb",
        REFS / "santa-2026-inside-the-elf-s-calculator" / "santa-2026-inside-the-elf-s-calculator.ipynb",
        REFS / "rudolph-the-red-nosed-register-allocator" / "rudolph-the-red-nosed-register-allocator.ipynb",
    ]
    for nb in notebooks:
        if not nb.exists():
            print("missing", nb)
            continue
        text = cells_text(nb)
        dest = OUT / (nb.stem + ".txt")
        dest.write_text(text, encoding="utf-8")
        print(nb.name, "chars", len(text), "->", dest)

    # Pull replay() from portfolio notebook
    port = (OUT / "santa-2026-public-program-portfolio.txt").read_text(encoding="utf-8")
    m = re.search(r"def replay\(.*?(?=\ndef |\Z)", port, re.S)
    if m:
        (OUT / "replay.py").write_text(m.group(0), encoding="utf-8")
        print("\n=== REPLAY ===")
        print(m.group(0)[:4000])

    # Try Kaggle pages via requests + kaggle credentials if available
    try:
        import requests
        from kaggle.api.kaggle_api_extended import KaggleApi

        api = KaggleApi()
        api.authenticate()
        sess = requests.Session()
        # public pages
        for url in (
            "https://www.kaggle.com/competitions/santa-2026/overview",
            "https://www.kaggle.com/competitions/santa-2026/overview/evaluation",
            "https://www.kaggle.com/competitions/santa-2026/overview/description",
            "https://www.kaggle.com/competitions/santa-2026/data",
            "https://www.kaggle.com/competitions/santa-2026/rules",
        ):
            r = sess.get(url, timeout=30, headers={"User-Agent": "Mozilla/5.0"})
            print(f"\nGET {url} status={r.status_code} len={len(r.text)}")
            dest = OUT / (url.rstrip("/").split("/")[-1] + ".html")
            dest.write_text(r.text, encoding="utf-8")
            # crude text extract
            txt = re.sub(r"<script[\s\S]*?</script>", " ", r.text, flags=re.I)
            txt = re.sub(r"<style[\s\S]*?</style>", " ", txt, flags=re.I)
            txt = re.sub(r"<[^>]+>", " ", txt)
            txt = re.sub(r"\s+", " ", txt)
            print(txt[:2500])
    except Exception as e:
        print("page fetch err", type(e).__name__, e)


if __name__ == "__main__":
    main()
