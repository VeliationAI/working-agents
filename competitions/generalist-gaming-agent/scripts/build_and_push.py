"""Build submit notebook + push Kaggle kernel for GGA private top-1 campaign."""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

ROOT = Path(__file__).resolve().parents[1]
NB = ROOT / "notebooks" / "submit_gga.ipynb"
PUSH_DIR = ROOT / "kaggle" / "push"


def main() -> None:
    subprocess.check_call([sys.executable, str(ROOT / "scripts" / "build_notebook.py")])
    PUSH_DIR.mkdir(parents=True, exist_ok=True)
    target = PUSH_DIR / "submit_gga.ipynb"
    target.write_bytes(NB.read_bytes())

    meta = {
        "id": "akhilchintu987/gga-private-top1-actor-coach",
        "title": "GGA Private Top1 Actor Coach",
        "code_file": "submit_gga.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": False,
        "enable_gpu": True,
        "enable_tpu": False,
        "enable_internet": False,
        "keywords": ["gpu", "competition"],
        "dataset_sources": ["dfranzen/pennyroyal-v253"],
        "competition_sources": ["generalist-gaming-agent"],
        "kernel_sources": ["ozertuu/gga-0-397-sglang-cache-builder"],
        "model_sources": [
            "dfranzen/albucino-qwen3-8-flash-next-drafter/Transformers/default/1",
            "dfranzen/intel-qwen3.8-flash-next-w4a16-autoround/Transformers/default/1",
        ],
        "machine_shape": "NvidiaRtxPro6000",
    }
    (PUSH_DIR / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    api = KaggleApi()
    api.authenticate()
    resp = api.kernels_push(str(PUSH_DIR))
    print("url", getattr(resp, "url", resp))
    print("version", getattr(resp, "version_number", None))
    print("error", getattr(resp, "error", None))

    status_path = ROOT / "STATUS.md"
    text = status_path.read_text(encoding="utf-8")
    if "https://www.kaggle.com/code/akhilchintu987/gga-private-top1-actor-coach" not in text:
        text = text.replace(
            "(after push)",
            f"— pushed v{getattr(resp, 'version_number', '?')}",
        )
        status_path.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
