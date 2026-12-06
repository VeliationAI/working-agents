from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TRAIN = DATA / "train"
TEST = DATA / "test"
CKPT = ROOT / "checkpoints"
SUBMISSIONS = ROOT / "submissions"
CONFIG = ROOT / "configs" / "default.yaml"


def ensure_dirs() -> None:
    for p in (DATA, TRAIN, TEST, CKPT, SUBMISSIONS):
        p.mkdir(parents=True, exist_ok=True)
