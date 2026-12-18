"""FurFund reproducible validation notebook script.

Run in Kaggle or locally after placing starter CSVs under data/.
Produces CV metrics, baselines, and exports model artifacts used by the live app.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from train_export import main as train_main  # noqa: E402


def summarize(report_path: Path) -> None:
    report = json.loads(report_path.read_text(encoding="utf-8"))
    appeal = report["appeal"]
    urgency = report["urgency"]
    print("=== FurFund Validation Summary ===")
    print("Appeal (Pawpularity regression)")
    print("  mean baseline RMSE:", round(appeal["baselines"]["mean_rmse"], 3))
    print("  linear OOF RMSE:", round(appeal["linear"]["rmse"], 3))
    print("  LightGBM OOF RMSE:", round(appeal["lightgbm"]["rmse"], 3))
    print("  LightGBM OOF corr:", round(appeal["lightgbm"]["corr"], 4))
    print("Urgency (AdoptionSpeed classification)")
    print("  majority baseline acc:", round(urgency["baselines"]["majority_accuracy"], 3))
    print("  logistic OOF acc:", round(urgency["logistic"]["accuracy"], 3))
    print("  LightGBM OOF acc:", round(urgency["lightgbm"]["accuracy"], 3))
    print("  LightGBM OOF MAE:", round(urgency["lightgbm"]["mae"], 3))
    print("Fundability blend:", report["fundability"]["blend"])
    print("Honest note: photo-flag-only appeal signal is weak; product weights urgency higher and uses flags for actionable tips.")


if __name__ == "__main__":
    train_main()
    summarize(ROOT / "reports" / "cv_report.json")
