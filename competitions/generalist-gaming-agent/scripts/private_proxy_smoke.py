"""Private-proxy helpers: solver-off dispatch checks + genre heuristic unit smoke.

Does not require the competition dataset. For real sample games:
  GGA_ENABLE_SAMPLE_SOLVERS=0 GGA_HEADLESS=1 python -m gga.game --game off_line --agent ...
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sample_solvers"))


def test_solver_flag_off() -> None:
    os.environ["GGA_ENABLE_SAMPLE_SOLVERS"] = "0"
    # Re-import dispatch under flag
    if "dispatch" in sys.modules:
        del sys.modules["dispatch"]
    # Minimal stub of gga.protocol for import
    import types

    proto = types.ModuleType("gga")
    protocol = types.ModuleType("gga.protocol")

    class Action:
        def __init__(self, tool, params=None):
            self.tool, self.params = tool, params or {}

    class Observation:
        pass

    class ToolSpec:
        pass

    protocol.Action = Action
    protocol.Observation = Observation
    protocol.ToolSpec = ToolSpec
    sys.modules["gga"] = proto
    sys.modules["gga.protocol"] = protocol

    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "dispatch_proxy", ROOT / "sample_solvers" / "dispatch.py"
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    assert mod.ENABLE_SAMPLE_SOLVERS is False

    class FakeObs:
        info = {"game_id": "off_line", "description": "Stay on the green line to preserve health"}
        elapsed_s = 1.0
        last_action = {}

    assert mod.game_of(FakeObs()) is None
    print("OK: solver-off ignores known sample game_id")


def test_genre_heuristics() -> None:
    """Lightweight brief → MODE hint (used by private generalization notes)."""
    turn_markers = ("puzzle", "turn-based", "chess", "card", "board", "limited moves")
    live_markers = ("shoot", "race", "platform", "dodge", "real-time", "wave")

    def mode_for(brief: str) -> str:
        b = brief.lower()
        if any(m in b for m in turn_markers):
            return "turns"
        if any(m in b for m in live_markers):
            return "live"
        return "live"

    assert mode_for("Turn-based dungeon crawl with limited moves") == "turns"
    assert mode_for("Dodge asteroids and shoot enemies") == "live"
    print("OK: genre heuristics")


if __name__ == "__main__":
    test_solver_flag_off()
    test_genre_heuristics()
    print("private_proxy_smoke passed")
