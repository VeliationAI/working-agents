"""Submit latest submission.csv to Kaggle."""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SUB = ROOT / "submissions" / "submission.csv"


def main() -> None:
    from kaggle.api.kaggle_api_extended import KaggleApi

    if not SUB.exists():
        raise SystemExit(f"Missing {SUB}; run python -m src.train first")
    api = KaggleApi()
    api.authenticate()
    api.competition_submit(
        file_name=str(SUB),
        message="lgb+xgb+catblend FE v1",
        competition="spaceship-titanic",
    )
    print("submitted", SUB)


if __name__ == "__main__":
    main()
