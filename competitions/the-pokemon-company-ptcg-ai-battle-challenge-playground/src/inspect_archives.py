"""Verify public submission archives: hashes, members, decks."""
from __future__ import annotations

import hashlib
import tarfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "refs" / "outputs"
CARDS = ROOT / "data" / "comp" / "EN_Card_Data_R2_full.csv"

ARCHIVES = [
    OUT / "matterhorn3838__pokemon-challenge-updated-dsubmission-1175-2-lb" / "submission.tar.gz",
    OUT / "pablodiegoo__ptcg-ai-battle-playground-starter-notebook" / "submission.tar.gz",
    OUT / "busyaprime__lb-1074-1-same-agent-as-public-1-better-deck" / "submission.tar.gz",
    OUT / "yinghualengyue__ptcg-strong-agent-build" / "submission.tar.gz",
    OUT / "mansiaggarwal88__ptcg-ladder-to-arena-which-top-deck-wins-lb-928" / "submission.tar.gz",
    OUT / "dennis6886__ptcg-action-and-deck-lab" / "submission.tar.gz",
    OUT / "matterhorn3838__pokemon-challenge-ultra-900" / "submission.tar.gz",
    OUT / "ryuenk__ptcg-lb-1053-agent-ladder-eda-win-prob-model" / "submission.tar.gz",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_cards() -> dict[int, str]:
    names = {}
    import csv

    with CARDS.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            names[int(row["Card ID"])] = row["Card Name"]
    return names


def main() -> None:
    cards = load_cards()
    expected = "65205e1085a0dbcc4b3ee92fc7ba6fc63379c13330ad51a5fb0ff3002f89543d"
    for path in ARCHIVES:
        print("\n====", path.parent.name, "====")
        if not path.exists():
            print(" MISSING")
            continue
        digest = sha256(path)
        print(" size", path.stat().st_size, "sha256", digest)
        if "1175" in path.parent.name:
            print(" matches_proof", digest == expected)
        try:
            with tarfile.open(path, "r:gz") as tf:
                names = tf.getnames()
                print(" members", len(names))
                print(" top", names[:12], "..." if len(names) > 12 else "")
                nested = any("/" in n and n.split("/")[0] not in {"cg", "ptcg", "data"} and not n.startswith("cg/") and not n.startswith("ptcg/") and not n.startswith("data/") for n in names)
                print(" has_main", "main.py" in names, "has_deck", "deck.csv" in names)
                if "main.py" not in names:
                    print(" NESTED_OR_MISSING_MAIN")
                if "deck.csv" in names:
                    deck = tf.extractfile("deck.csv").read().decode("utf-8").strip().splitlines()
                    ids = [int(x) for x in deck if x.strip()]
                    print(" deck_n", len(ids), "fp", hashlib.sha1(",".join(map(str, sorted(ids))).encode()).hexdigest()[:10])
                    cnt = Counter(ids)
                    pretty = [f"{cards.get(i, '?')} x{c}" for i, c in cnt.most_common(12)]
                    print(" top_cards", pretty)
                if "main.py" in names:
                    main_py = tf.extractfile("main.py").read().decode("utf-8", errors="replace")
                    print(" main_bytes", len(main_py), "has_pimc", "PIMC" in main_py or "pimc" in main_py.lower())
                    print(" main_head", main_py[:240].replace("\n", " | "))
                    print(" entry_defs", [ln.strip() for ln in main_py.splitlines() if ln.startswith("def ") or ln.startswith("SA ") or "agent" in ln[:40]][:12])
        except Exception as e:
            print(" TAR_ERR", type(e).__name__, e)


if __name__ == "__main__":
    main()
