"""Build submit_gga.ipynb from the dennis baseline + our patched cells/solvers."""
from __future__ import annotations

import json
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "refs" / "dennis_qwen" / "gga-agent-qwen-actor-and-background-coach.ipynb"
OUT = ROOT / "notebooks" / "submit_gga.ipynb"
CELLS = ROOT / "src" / "kaggle_cells"
SOLVERS = ROOT / "sample_solvers"
O1 = ROOT / "src" / "agent"


def _src(text: str) -> list[str]:
    if not text.endswith("\n"):
        text += "\n"
    return [text]


def _code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _src(text),
        "id": uuid.uuid4().hex[:12],
    }


def _md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": _src(text),
        "id": uuid.uuid4().hex[:12],
    }


def _writefile(path: str, body: str) -> str:
    body = body if body.endswith("\n") else body + "\n"
    return f"%%writefile {path}\n{body}"


def main() -> None:
    base = json.loads(REF.read_text(encoding="utf-8"))
    # Keep structure of dennis notebook but swap patched cells and solver sources.
    cells: list[dict] = []
    cells.append(
        _md(
            "# GGA Private Top-1 | Actor + Coach\n\n"
            "Private-LB campaign notebook. Baseline lineage (Apache-2.0 public notebooks):\n"
            "- `dennis6886/gga-agent-qwen-actor-and-background-coach`\n"
            "- `nihilisticneuralnet/gga-qwenfn-agent`, `ozertuu/gga-agent-0-429`\n\n"
            "Local patches (v3): `ACT_SECONDS=0.0`, recency-preserving tail-clause LEARNED buffer, "
            "markdown/case-tolerant coach parser, digit hotkeys, RMB round-trip, protocol schema/MAX_KEYS/ASCII "
            "guards, 50ms frame-aligned sequence timings, early-freeze UNSTICK, "
            "`GGA_ENABLE_SAMPLE_SOLVERS` private-proxy flag.\n"
        )
    )
    cells.append(
        _md(
            "Attach: competition dataset, `dfranzen/pennyroyal-v253`, "
            "Flash-Next W4A16 + MTP drafter models, `ozertuu/gga-sglang-cache-builder`.\n"
            "Internet off. GPU: NVIDIA RTX Pro 6000.\n"
        )
    )

    # Config / SGLang / backend / agent harness from patched cells
    for name in ("cell_02.py", "cell_03.py", "cell_04.py", "cell_05.py"):
        cells.append(_code((CELLS / name).read_text(encoding="utf-8")))

    cells.append(_code("Path('/kaggle/working/o1').mkdir(parents=True, exist_ok=True)\nsys.path.insert(0, '/kaggle/working/o1')\n"))

    for fname in ("o1_perception.py", "o1_actions.py", "o1_pickers.py", "o1_agent.py"):
        body = (O1 / fname).read_text(encoding="utf-8")
        cells.append(_code(_writefile(f"/kaggle/working/o1/{fname}", body)))

    cells.append(_code((CELLS / "cell_11.py").read_text(encoding="utf-8")))

    cells.append(_code("os.makedirs('/kaggle/working/solvers', exist_ok=True)\nsys.path.insert(0, '/kaggle/working')\n"))

    # Patched dispatch + solvers
    for fname in (
        "__init__.py",
        "dispatch.py",
        "asteroid_capitalist.py",
        "blarglike.py",
        "cavebots.py",
        "generic.py",
        "off_line.py",
    ):
        body = (SOLVERS / fname).read_text(encoding="utf-8")
        # Notebook solvers live under /kaggle/working/solvers and import as solvers.*
        if fname == "dispatch.py":
            body = body.replace('importlib.import_module("solvers.', 'importlib.import_module("solvers.')
        cells.append(_code(_writefile(f"/kaggle/working/solvers/{fname}", body)))

    cells.append(
        _code(
            '%%writefile /kaggle/working/scripted_agent.py\n'
            '"""Submission agent for local runs: scripted solvers for the sample games."""\n'
            "import os\nimport sys\n\n"
            "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\n\n"
            "from solvers.dispatch import Agent  # noqa: E402,F401\n"
        )
    )
    cells.append(_code((CELLS / "cell_21.py").read_text(encoding="utf-8")))
    cells.append(_code((CELLS / "cell_22.py").read_text(encoding="utf-8")))
    cells.append(
        _code(
            "from pathlib import Path as _proof_path\n"
            "import hashlib as _proof_hash, json as _proof_json\n"
            "_proof_file = _proof_path('/kaggle/working') / 'submission.parquet'\n"
            "assert _proof_file.is_file() and _proof_file.stat().st_size > 0\n"
            "with _proof_file.open('rb') as _proof_handle:\n"
            "    _proof_sha = _proof_hash.file_digest(_proof_handle, 'sha256').hexdigest()\n"
            "_proof_doc = dict(tag='gga-private-top1-v3', filename=_proof_file.name, "
            "sha256=_proof_sha, size=_proof_file.stat().st_size)\n"
            "print(_proof_doc)\n"
        )
    )

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": base.get("metadata", {}),
        "cells": cells,
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("wrote", OUT, "cells", len(cells))


if __name__ == "__main__":
    main()
