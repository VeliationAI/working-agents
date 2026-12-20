"""Self-play validation episode: the 1175 agent vs a copy of itself."""
from __future__ import annotations

import importlib.util
import os
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGENT_DIR = ROOT / "agent"
MAX_STEPS = 4000


def load_agent(tag: str):
    spec = importlib.util.spec_from_file_location(tag, AGENT_DIR / "main.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod.max_search_agent


def main() -> None:
    os.chdir(AGENT_DIR)
    sys.path.insert(0, str(AGENT_DIR))
    print("loading two independent agent copies...")
    t0 = time.time()
    a0 = load_agent("agent_seat0")
    a1 = load_agent("agent_seat1")
    print("load_s", round(time.time() - t0, 2))

    from cg import game as game_mod

    deck = a0({"select": None, "logs": [], "current": None})
    print("deck_n", len(deck))
    obs, start = game_mod.battle_start(deck, deck)
    if obs is None:
        raise SystemExit(f"battle_start failed {start}")
    steps = 0
    t1 = time.time()
    try:
        while steps < MAX_STEPS:
            steps += 1
            current = obs.get("current") or {}
            result = current.get("result", -1)
            if result is not None and result != -1:
                print(
                    {
                        "result": result,
                        "steps": steps,
                        "seconds": round(time.time() - t1, 3),
                    }
                )
                print("SELFPLAY_OK")
                return
            seat = current.get("yourIndex")
            actor = a0 if seat == 0 else a1
            try:
                choice = actor(obs)
            except Exception:
                print(traceback.format_exc())
                raise SystemExit("SELFPLAY_FAIL")
            obs = game_mod.battle_select(choice)
        raise SystemExit("SELFPLAY_MAX_STEPS")
    finally:
        game_mod.battle_finish()


if __name__ == "__main__":
    main()
