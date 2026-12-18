"""Download lightweight competition metadata & harness source files (excludes 751MB Linux Chromium kit)."""
from __future__ import annotations

import zipfile
from pathlib import Path
from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "generalist-gaming-agent"
ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "comp_meta"
OUT.mkdir(parents=True, exist_ok=True)

SMALL_FILES = [
    "games.json",
    "dataset_provenance.json",
    "assets.sha256",
    "submission/agent.py",
    "gga/__init__.py",
    "gga/protocol.py",
    "gga/spec.py",
    "gga/scoring.py",
    "gga/inputs.py",
    "gga/lockstep.py",
    "gga/state.py",
    "gga/runner.py",
    "gga/game.py",
    "gga/agent_worker.py",
    "gga/replay.py",
    "gga/gateway.py",
    "gga/client.py",
    "gga/assets.py",
]


def main():
    api = KaggleApi()
    api.authenticate()
    for rel in SMALL_FILES:
        dest = OUT / rel
        if dest.exists() and dest.stat().st_size > 0:
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        try:
            api.competition_download_file(COMP, rel, path=str(dest.parent), quiet=True, force=False)
            # Kaggle API sometimes zips single files or puts basename
            zp = dest.parent / (dest.name + ".zip")
            if zp.exists():
                with zipfile.ZipFile(zp) as zf:
                    zf.extractall(dest.parent)
                zp.unlink()
            print(f"OK: {rel} ({dest.stat().st_size if dest.exists() else 'missing'} bytes)")
        except Exception as e:
            print(f"ERR: {rel}: {e}")

    # Unzip LB
    lb_zip = ROOT / "kaggle" / "_lb" / "generalist-gaming-agent.zip"
    if lb_zip.exists():
        with zipfile.ZipFile(lb_zip) as zf:
            zf.extractall(lb_zip.parent)
        print("LB files:", [p.name for p in lb_zip.parent.glob("*")])


if __name__ == "__main__":
    main()
