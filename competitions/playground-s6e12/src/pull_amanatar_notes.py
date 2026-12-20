"""Pull amanatar S6E12 notebook sources for v20 stacking notes."""

from __future__ import annotations

from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "nb_out_d20" / "amanatar_src"
DEST.mkdir(parents=True, exist_ok=True)

REFS = [
    "amanatar/s6e12-quick-deep-eda-baseline-notes",
    "amanatar/s6e12-gpu-causal-gentf-field-llr-1m-pretrain-5f",
]


def main() -> None:
    api = KaggleApi()
    api.authenticate()
    for ref in REFS:
        slug = ref.split("/")[-1]
        dest = DEST / slug
        dest.mkdir(parents=True, exist_ok=True)
        try:
            api.kernels_pull(ref, path=str(dest), metadata=True)
            print("pulled", ref, [p.name for p in dest.iterdir()])
        except Exception as e:
            print("pull failed", ref, repr(e))
        try:
            api.kernels_output(ref, path=str(dest / "out"), quiet=True)
            out = dest / "out"
            if out.exists():
                print(" output", [p.name for p in out.iterdir()])
        except Exception as e:
            print(" output failed", ref, repr(e))


if __name__ == "__main__":
    main()
