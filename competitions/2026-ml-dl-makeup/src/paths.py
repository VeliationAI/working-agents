from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TRAIN_IMAGES = DATA / "train" / "images"
TRAIN_LABELS = DATA / "train" / "labels"
UNLABELED = DATA / "unlabeled"
TEST_IMAGES = DATA / "test" / "images"
PREDS = ROOT / "preds"
MODELS = ROOT / "models"
SUBMISSIONS = ROOT / "submissions"
SAMPLE_SUB = DATA / "sample_submission.csv"

COMPETITION = "2026-ml-dl-final-project-make-up-competition"
NUM_CLASSES = 4  # wall, small, medium, large
IGNORE_INDEX = 255
TILE = 384
