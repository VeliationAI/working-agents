"""Genre-agnostic MODE hints from the game brief (private generalization aid)."""
from __future__ import annotations

TURN_MARKERS = (
    "puzzle",
    "turn-based",
    "turn based",
    "chess",
    "card",
    "board",
    "limited moves",
    "few moves",
)
LIVE_MARKERS = (
    "shoot",
    "race",
    "platform",
    "dodge",
    "real-time",
    "realtime",
    "wave",
    "arcade",
    "runner",
)


def mode_hint(description: str, controls: str = "") -> str:
    """Return 'turns' or 'live' from brief text. Default live (real-time games dominate)."""
    brief = f"{description}\n{controls}".lower()
    if any(m in brief for m in TURN_MARKERS):
        return "turns"
    if any(m in brief for m in LIVE_MARKERS):
        return "live"
    return "live"


def opening_probe_keys(controls: str) -> list[str]:
    """Cheap menu-escape key candidates from the controls string."""
    c = controls.lower()
    keys: list[str] = []
    for name, aliases in (
        ("Space", ("space", "jump", "confirm")),
        ("Enter", ("enter", "start", "select")),
        ("Escape", ("esc", "pause", "menu")),
        ("ArrowRight", ("right", "move")),
    ):
        if any(a in c for a in aliases):
            keys.append(name)
    if not keys:
        keys = ["Space", "Enter"]
    return keys
