"""Extract the 1175 public agent and play local BO1 games vs the random sample."""
from __future__ import annotations

import importlib.util
import os
import shutil
import sys
import tarfile
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = (
    ROOT
    / "refs"
    / "outputs"
    / "matterhorn3838__pokemon-challenge-updated-dsubmission-1175-2-lb"
    / "submission.tar.gz"
)
AGENT_DIR = ROOT / "agent"
SAMPLE_MAIN = (
    ROOT
    / "data"
    / "comp"
    / "sample_submission"
    / "sample_submission"
    / "sample_submission"
    / "main.py"
)
SAMPLE_DECK = SAMPLE_MAIN.parent / "deck.csv"
N_GAMES = 2
MAX_STEPS = 4000


def extract_archive() -> None:
    if AGENT_DIR.exists():
        shutil.rmtree(AGENT_DIR)
    AGENT_DIR.mkdir(parents=True)
    with tarfile.open(ARCHIVE, "r:gz") as tf:
        tf.extractall(AGENT_DIR)
    print("extracted", ARCHIVE.name, "->", AGENT_DIR)
    print("files", sorted(p.relative_to(AGENT_DIR).as_posix() for p in AGENT_DIR.rglob("*") if p.is_file())[:40])


def load_module(name: str, path: Path, extra_path: Path | None = None):
    if extra_path is not None:
        sys.path.insert(0, str(extra_path))
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def last_callable(mod):
    fn = None
    for name in dir(mod):
        obj = getattr(mod, name)
        if callable(obj) and not name.startswith("_"):
            fn = obj
            last_name = name
    # Kaggle uses the last callable in file order, not dir() order.
    src = Path(mod.__file__).read_text(encoding="utf-8", errors="replace")
    last = None
    last_name = None
    for line in src.splitlines():
        if line.startswith("def "):
            last_name = line.split("(")[0][4:].strip()
    if last_name and hasattr(mod, last_name):
        return last_name, getattr(mod, last_name)
    return last_name, fn


def play_game(agent0, agent1, deck0, deck1, game_mod):
    obs, start = game_mod.battle_start(deck0, deck1)
    if obs is None:
        raise RuntimeError(f"battle_start failed: {start}")
    steps = 0
    t0 = time.time()
    try:
        while steps < MAX_STEPS:
            steps += 1
            current = obs.get("current") or {}
            result = current.get("result", -1)
            if result is not None and result != -1:
                return {
                    "result": result,
                    "steps": steps,
                    "seconds": time.time() - t0,
                    "error": None,
                }
            select_player = None
            # Observation does not always include selectPlayer; infer from yourIndex when present.
            if obs.get("current") and obs["current"].get("yourIndex") is not None:
                select_player = obs["current"]["yourIndex"]
            actor = agent0 if select_player == 0 else agent1
            try:
                choice = actor(obs)
            except Exception:
                return {
                    "result": None,
                    "steps": steps,
                    "seconds": time.time() - t0,
                    "error": traceback.format_exc(),
                    "player": select_player,
                }
            obs = game_mod.battle_select(choice)
        return {
            "result": None,
            "steps": steps,
            "seconds": time.time() - t0,
            "error": "max_steps",
        }
    finally:
        try:
            game_mod.battle_finish()
        except Exception:
            pass


def main() -> None:
    extract_archive()
    os.chdir(AGENT_DIR)
    sys.path.insert(0, str(AGENT_DIR))

    print("loading strong agent...")
    t0 = time.time()
    strong = load_module("strong_main", AGENT_DIR / "main.py", AGENT_DIR)
    name, fn = last_callable(strong)
    print("strong entry", name, "load_s", round(time.time() - t0, 3))
    print("has max_search_agent", hasattr(strong, "max_search_agent"))
    print("has agent", hasattr(strong, "agent"))

    sample_dir = ROOT / "agent_sample"
    if sample_dir.exists():
        shutil.rmtree(sample_dir)
    sample_dir.mkdir()
    shutil.copy2(SAMPLE_MAIN, sample_dir / "main.py")
    shutil.copy2(SAMPLE_DECK, sample_dir / "deck.csv")
    shutil.copytree(AGENT_DIR / "cg", sample_dir / "cg")

    # Sample agent imports cg.api from its own folder.
    sys.path.insert(0, str(sample_dir))
    sample = load_module("sample_main", sample_dir / "main.py", sample_dir)
    sname, sfn = last_callable(sample)
    print("sample entry", sname)

    from cg import game as game_mod

    deck_strong = strong.agent({"select": None, "logs": [], "current": None})
    # Prefer dedicated search entry if present; deck return still uses agent().
    play_fn = getattr(strong, "max_search_agent", None) or fn
    print("using play_fn", getattr(play_fn, "__name__", play_fn))
    print("strong deck_n", len(deck_strong), "head", deck_strong[:8])

    deck_sample = sample.agent({"select": None, "logs": [], "current": None})
    print("sample deck_n", len(deck_sample))

    wins = 0
    for i in range(N_GAMES):
        # Alternate seats.
        if i % 2 == 0:
            a0, a1 = play_fn, sfn
            d0, d1 = deck_strong, deck_sample
            strong_seat = 0
        else:
            a0, a1 = sfn, play_fn
            d0, d1 = deck_sample, deck_strong
            strong_seat = 1
        print(f"\n=== game {i+1} strong_seat={strong_seat} ===")
        out = play_game(a0, a1, d0, d1, game_mod)
        print(out)
        if out["error"]:
            raise SystemExit("SMOKE_FAIL")
        if out["result"] == strong_seat:
            wins += 1
    print(f"\nSMOKE_OK wins={wins}/{N_GAMES}")


if __name__ == "__main__":
    main()
