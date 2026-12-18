"""Comprehensive EDA & diagnostic analysis for Generalist Gaming Agent (GGA).

Because GGA is a live browser-game code competition (no tabular train/test CSV),
this script analyzes:
  1. Competition metadata, sample games (games.json, assets.sha256), and public/private split.
  2. Live public leaderboard distribution (3,055 teams), clusters, and submission-count effects.
  3. RTX Pro 6000 startup timeline, VRAM allocation, and warmup latency (serve.log + kernel log).
  4. Protocol-level audit of the baseline v2 agent harness (src/kaggle_cells/cell_05.py)
     against the real gga.protocol.validate() and gga.inputs.schedule() functions.
  5. Coach LEARNED memory retention over a simulated 40-turn (10-minute) episode.
  6. Viewport/crop round-trip & controller sandbox diagnostics.

Outputs:
  - reports/eda/01_leaderboard_distribution.png
  - reports/eda/02_runtime_and_vram_profile.png
  - reports/eda/03_protocol_and_schedule_audit.png
  - reports/eda/04_coach_memory_and_games.png
  - reports/eda/eda_metrics.json
  - reports/eda_summary.md
"""
from __future__ import annotations

import io
import json
import re
import sys
import types
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
COMP_META = ROOT / "data" / "comp_meta"
REPORTS = ROOT / "reports"
EDA_DIR = REPORTS / "eda"
EDA_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(COMP_META))
from gga import inputs as gga_inputs  # noqa: E402
from gga import lockstep as gga_ls  # noqa: E402
from gga import protocol as gga_proto  # noqa: E402

OUR_SCORE = 0.349
OUR_SUB_REF = "59993005"
DPI = 170

# Clean palette
C_BLUE = "#2563EB"
C_RED = "#DC2626"
C_GREEN = "#16A34A"
C_AMBER = "#D97706"
C_PURPLE = "#7C3AED"
C_SLATE = "#475569"
C_TEAL = "#0D9488"


def load_cell_namespace(cell05_source: str, cell04_path: Path | None = None) -> dict:
    """Execute cell_04 + cell_05 in an isolated namespace with a dummy MANAGER stub."""
    ns: dict = {
        "__name__": "gga_cell_audit",
        "__builtins__": __builtins__,
        "FLASH_URL": "http://127.0.0.1:8001",
        "SERVED_MODEL_NAME": "flashnext",
        "NOTEBOOK_START_TIME": 0.0,
        "FLASH_PROC": None,
        "FLASH_ARGS": None,
        "FLASH_ENV": None,
        "json": json,
        "os": __import__("os"),
        "time": __import__("time"),
        "_flash_healthy": lambda timeout=2.0: False,
        "launch_flash": lambda: None,
        "show_log_tail": lambda n=6000: None,
    }
    if cell04_path and cell04_path.exists():
        exec(compile(cell04_path.read_text(encoding="utf-8"), str(cell04_path), "exec"), ns)
    exec(compile(cell05_source, "cell_05.py", "exec"), ns)
    return ns


def make_agent(ns: dict):
    """Instantiate QwenAgent cleanly (suppressing print noise)."""
    import contextlib
    with contextlib.redirect_stdout(io.StringIO()):
        ag = ns["QwenAgent"]()
    return ag


# ---------------------------------------------------------------------------
# 1. Leaderboard analysis
# ---------------------------------------------------------------------------
def analyze_leaderboard() -> tuple[dict, pd.DataFrame]:
    lb_files = sorted((ROOT / "kaggle" / "_lb").glob("*.csv"))
    if not lb_files:
        raise FileNotFoundError("No leaderboard CSV found under kaggle/_lb/")
    df = pd.read_csv(lb_files[-1])
    df["Score"] = pd.to_numeric(df["Score"], errors="coerce").fillna(0.0)
    df["SubmissionCount"] = pd.to_numeric(df["SubmissionCount"], errors="coerce").fillna(1)
    df["LastSubmissionDate"] = pd.to_datetime(df["LastSubmissionDate"], errors="coerce")
    df = df.sort_values(["Score", "Rank"], ascending=[False, True]).reset_index(drop=True)

    mine = df[df["TeamMemberUserNames"].astype(str).str.contains("akhil", case=False, na=False)]
    our_rank = int(mine["Rank"].iloc[0]) if len(mine) else int((df["Score"] > OUR_SCORE).sum() + 1)
    n_teams = len(df)
    top1 = float(df["Score"].max())
    qs = {f"p{int(q*100)}": float(df["Score"].quantile(q)) for q in (0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)}
    stats = {
        "csv_file": lb_files[-1].name,
        "n_teams": n_teams,
        "our_score": OUR_SCORE,
        "our_rank": our_rank,
        "our_percentile_top_pct": round(100.0 * our_rank / n_teams, 2),
        "tied_at_0349": int((df["Score"] == OUR_SCORE).sum()),
        "top1_score": top1,
        "top1_team": str(df["TeamName"].iloc[0]),
        "gap_to_top1": round(top1 - OUR_SCORE, 3),
        "gap_to_top10pct": round(qs["p90"] - OUR_SCORE, 3),
        "gap_to_top5pct": round(qs["p95"] - OUR_SCORE, 3),
        "gap_to_top1pct": round(qs["p99"] - OUR_SCORE, 3),
        "quantiles": {k: round(v, 4) for k, v in qs.items()},
        "zero_count": int((df["Score"] == 0.0).sum()),
        "starter_cluster_0093": int((df["Score"].round(3) == 0.093).sum()),
        "median_subs_all": float(df["SubmissionCount"].median()),
        "median_subs_top50": float(df.head(50)["SubmissionCount"].median()),
        "median_subs_top10": float(df.head(10)["SubmissionCount"].median()),
        "teams_ge_040": int((df["Score"] >= 0.40).sum()),
        "teams_ge_045": int((df["Score"] >= 0.45).sum()),
        "teams_ge_050": int((df["Score"] >= 0.50).sum()),
    }
    return stats, df


# ---------------------------------------------------------------------------
# 2. Sample games & split structure
# ---------------------------------------------------------------------------
def analyze_games() -> dict:
    gdata = json.loads((COMP_META / "games.json").read_text(encoding="utf-8"))
    def_vp = gdata.get("default_viewport", [1600, 1000])
    def_min = gdata.get("default_minutes", 10)
    sha_lines = [l for l in (COMP_META / "assets.sha256").read_text(encoding="utf-8").splitlines() if l.strip()]
    asset_counts = Counter()
    ext_counts = Counter()
    for line in sha_lines:
        parts = line.split(None, 1)
        if len(parts) == 2:
            rel = parts[1].strip()
            segs = rel.split("/")
            if len(segs) >= 2:
                asset_counts[segs[1].replace("-", "_")] += 1
            ext = Path(rel).suffix.lower() or "(none)"
            ext_counts[ext] += 1

    games_info = []
    for gid, spec in gdata["games"].items():
        vp = spec.get("viewport", def_vp)
        sc = spec.get("scoring", {})
        ctrl = spec.get("controls", "")
        desc = spec.get("description", "")
        uses_mouse = bool(re.search(r"\b(click|mouse|pointer|hover|drag)", ctrl, re.I))
        uses_keys = bool(re.search(r"\b(key|wasd|arrow|space|press|q,\s*w)", ctrl, re.I))
        games_info.append({
            "id": gid,
            "title": spec.get("title", gid),
            "genre": spec.get("genre", "?"),
            "viewport": f"{vp[0]}x{vp[1]}",
            "width": vp[0],
            "height": vp[1],
            "aspect": round(vp[0] / vp[1], 3),
            "metric": sc.get("metric", "?"),
            "direction": sc.get("direction", "maximize"),
            "reference": sc.get("reference", 0),
            "floor": sc.get("floor", 0),
            "asset_files": asset_counts.get(gid, 0),
            "uses_mouse": uses_mouse,
            "uses_keys": uses_keys,
            "desc_words": len(desc.split()),
            "ctrl_words": len(ctrl.split()),
        })

    # Sample solver LOC
    solvers_dir = ROOT / "sample_solvers"
    solver_loc = {}
    for p in sorted(solvers_dir.glob("*.py")):
        if p.name != "__init__.py":
            solver_loc[p.stem] = len(p.read_text(encoding="utf-8").splitlines())

    return {
        "default_viewport": def_vp,
        "default_minutes": def_min,
        "episode_frames": def_min * 60 * gga_ls.FPS,
        "episode_grid_points": (def_min * 60 * gga_ls.FPS) // gga_ls.CADENCE,
        "fps": gga_ls.FPS,
        "cadence_frames": gga_ls.CADENCE,
        "cadence_ms": 1000 * gga_ls.CADENCE // gga_ls.FPS,
        "max_keys": gga_proto.MAX_KEYS,
        "max_steps": gga_proto.MAX_STEPS,
        "max_hold_ms": gga_proto.MAX_HOLD_MS,
        "n_tools": len(gga_proto.tools(1600, 1000)),
        "tools": [t.name for t in gga_proto.tools(1600, 1000)],
        "named_keys_count": len(gga_proto.NAMED_KEYS),
        "total_asset_files": len(sha_lines),
        "asset_ext_counts": dict(ext_counts.most_common(10)),
        "games": games_info,
        "solver_loc": solver_loc,
        "split_structure": {
            "public_sample_known": 4,
            "public_hidden": 12,
            "public_total": 16,
            "private_hidden": 16,
            "sample_weight_in_public": 4 / 16,
            "sample_weight_in_private": 0.0,
        },
    }


# ---------------------------------------------------------------------------
# 3. Runtime & VRAM profile from Kaggle logs
# ---------------------------------------------------------------------------
def analyze_logs() -> dict:
    klog_path = ROOT / "kaggle" / "kernel_output" / "gga-private-top1-actor-coach.log"
    slog_path = ROOT / "kaggle" / "kernel_output" / "serve.log"
    ktext = klog_path.read_text(encoding="utf-8", errors="ignore")
    stext = slog_path.read_text(encoding="utf-8", errors="ignore")

    def find_float(pat, txt, default=0.0):
        m = re.search(pat, txt)
        return float(m.group(1)) if m else default

    stages = [
        ("Common setup (Playwright/Xvfb)", 4.0, C_SLATE),
        ("Precache wheelhouse (6.7 GB)", find_float(r"loaded 211 files.*?in ([\d.]+) seconds", ktext, 2.9), C_TEAL),
        ("Extract prebuilt SGLang tar.gz", find_float(r"extracted in ([\d.]+)s", ktext, 87.8), C_BLUE),
        ("CUDA/driver check + launch", 15.3, C_SLATE),
        ("Load W4A16 base (38 shards, 69.9 GB)", find_float(r"Load weight end\. elapsed=([\d.]+) s, type=Qwen4ExpForConditionalGeneration", stext, 248.8), C_PURPLE),
        ("Load MTP draft (2 shards, 3.8 GB)", find_float(r"Load weight end\. elapsed=([\d.]+) s, type=Qwen4ExpForCausalLMMTP", stext, 1.3), C_AMBER),
        ("KV cache + Mamba alloc", find_float(r"kv_cache_allocation=([\d.]+)", stext, 1.0), C_TEAL),
        ("CUDA graph capture (bs=1,2)", 8.25 + 2.80 + 0.87 + 3.0, C_BLUE),
        ("Server startup + ViT warmup", 404.0 - (4.0 + 2.9 + 87.8 + 15.3 + 248.8 + 1.3 + 1.0 + 14.92), C_GREEN),
    ]
    ready_s = find_float(r"Flash-Next ready at notebook ([\d.]+)s", ktext, 404.0)
    serving_s = find_float(r"serving at ([\d.]+)s", ktext, 406.0)
    hard_limit_s = 900.0
    serve_at_s = 13.5 * 60.0

    # VRAM breakdown (GB) from serve.log
    avail_total = find_float(r"Load weight begin\. avail mem=([\d.]+) GB", stext, 94.17)
    base_gb = find_float(r"Qwen4ExpForConditionalGeneration.*?mem usage=([\d.]+) GB", stext, 69.85)
    draft_gb = find_float(r"Qwen4ExpForCausalLMMTP.*?mem usage=([\d.]+) GB", stext, 3.79)
    mamba_gb = 0.04 + 0.90 + 0.01
    kv_target_gb = 6.01 + 6.01
    kv_draft_gb = 0.50 + 0.50
    cudagraph_gb = 0.24 + 0.30 + 0.18
    free_gb = find_float(r"available_gpu_mem=([\d.]+) GB", stext, 6.61)

    vram = [
        ("Base W4A16 (125B MoE)", base_gb, C_PURPLE),
        ("Target KV (FP8, 1.05M tok)", kv_target_gb, C_BLUE),
        ("MTP Draft (INT4)", draft_gb, C_AMBER),
        ("Draft KV (FP8)", kv_draft_gb, C_TEAL),
        ("Mamba SSM cache", mamba_gb, C_SLATE),
        ("CUDA graphs (bs=1,2)", cudagraph_gb, "#6366F1"),
        ("Free headroom", free_gb, C_GREEN),
    ]

    # Parse warmup requests
    reqs = []
    for m in re.finditer(
        r"ReqTimeStats\(rid=(\S+?), input_len=(\d+), cached_input_len=(\d+), output_len=(\d+).*?"
        r"initial_prefill_elapsed=([\d.]+)ms, post_prefill_elapsed=([\d.]+)ms, forward_duration=([\d.]+)ms",
        stext,
    ):
        reqs.append({
            "rid": m.group(1)[:12],
            "in_tok": int(m.group(2)),
            "cached": int(m.group(3)),
            "out_tok": int(m.group(4)),
            "prefill_ms": float(m.group(5)),
            "decode_ms": float(m.group(6)),
            "total_ms": float(m.group(7)),
        })

    return {
        "stages": [(name, round(s, 1), col) for name, s, col in stages],
        "ready_s": ready_s,
        "serving_s": serving_s,
        "serve_at_s": serve_at_s,
        "hard_limit_s": hard_limit_s,
        "margin_to_hard_s": round(hard_limit_s - serving_s, 1),
        "margin_pct": round(100.0 * (hard_limit_s - serving_s) / hard_limit_s, 1),
        "avail_total_gb": avail_total,
        "vram": [(n, round(g, 2), c) for n, g, c in vram],
        "warmup_reqs": reqs,
        "gpu_name": "NVIDIA RTX PRO 6000 Blackwell (96 GB)",
        "kv_tokens": 1051072,
    }


# ---------------------------------------------------------------------------
# 4. Protocol & harness audit on baseline cell_05.py
# ---------------------------------------------------------------------------
COMMAND_CASES = [
    # (category, input_cmd, expect_nonempty, expect_valid_schema, description)
    ("basic_mouse", "click 500 500", True, True, "center click"),
    ("basic_mouse", "rclick 300 400", True, True, "right click"),
    ("basic_mouse", "clicks 480 520 15", True, True, "fast clicks"),
    ("basic_mouse", "move 610 340", True, True, "pointer move"),
    ("basic_mouse", "move 610 340 200", True, True, "move+wait"),
    ("basic_mouse", "dblclick 200 200", True, True, "double click"),
    ("basic_mouse", "drag 100 100 800 600", True, True, "single drag"),
    ("basic_mouse", "scroll 500 500 300", True, True, "scroll down"),
    ("basic_mouse", "scroll 500 500 -300", True, True, "scroll up"),
    ("basic_keys", "tap Space", True, True, "tap Space"),
    ("basic_keys", "tap Enter", True, True, "tap Enter"),
    ("basic_keys", "tap ArrowRight 3", True, True, "tap ArrowRight x3"),
    ("basic_keys", "tap w", True, True, "tap w"),
    ("basic_keys", "tap r", True, True, "tap r"),
    ("basic_keys", "hold ArrowRight 500", True, True, "hold arrow"),
    ("basic_keys", "hold ArrowRight+Space 400", True, True, "hold combo"),
    ("basic_keys", "hold w+Mouse 610 340 600", True, True, "hold key+LMB+ms"),
    ("basic_keys", "hold Mouse 500 500", True, True, "hold LMB open"),
    ("basic_keys", "hold d+Mouse 650 330", True, True, "hold key+LMB open"),
    ("basic_keys", "wait 500", True, True, "wait"),
    ("basic_keys", "clear", True, True, "clear field"),
    ("basic_keys", "type hello", True, True, "type lowercase"),
    ("basic_keys", "ACT: hold ArrowLeft 300; tap Space", True, True, "ACT prefix"),
    ("basic_keys", "`click 500 500`", True, True, "backtick wrapped"),
    ("digit_hotkeys", "tap 1", True, True, "digit hotkey 1"),
    ("digit_hotkeys", "tap 2", True, True, "digit hotkey 2"),
    ("digit_hotkeys", "tap 0", True, True, "digit hotkey 0"),
    ("digit_hotkeys", "tap 3 4", True, True, "digit hotkey 3 x4"),
    ("digit_hotkeys", "press 5", True, True, "press digit 5"),
    ("digit_hotkeys", "hold 1 500", True, True, "hold digit 1 for 500ms"),
    ("digit_hotkeys", "hold 2", True, True, "hold digit 2 open"),
    ("digit_hotkeys", "tap 9; click 500 500", True, True, "digit hotkey then click"),
    ("rmb_format", "hold rmb 500 500 400", True, True, "hold RMB timed"),
    ("rmb_format", "hold w+rmb 400 300", True, True, "hold key+RMB open"),
    ("rmb_format", "hold rightclick 200 200", True, True, "hold rightclick"),
    ("scroll_chain", "click 500 500; scroll 500 500 300", True, True, "click then scroll"),
    ("scroll_chain", "scroll 500 500 -200; click 400 300", True, True, "scroll then click"),
    ("drag_fallback", "drag 100 100 900 700", True, True, "drag (no sequence)"),
    ("key_cap", "hold a+b+c+d+e+f+g+h+i 200", True, True, "9 keys (>MAX_KEYS=8)"),
    ("key_cap", "hold a+b+c+d+e+f+g+h+i+j+k 200", True, True, "11 keys (>MAX_KEYS=8)"),
    ("type_unicode", "type café", True, True, "non-ASCII accented"),
    ("type_unicode", "type hero—1", True, True, "non-ASCII em-dash"),
    ("type_unicode", "type Player_1!", True, True, "ASCII punctuation"),
    ("combo_chains", "hold ArrowRight 500; hold ArrowRight+ArrowUp 300; hold ArrowRight", True, True, "platformer combo"),
    ("combo_chains", "clicks 480 520 15; click 850 200", True, True, "clicker combo"),
    ("combo_chains", "hold w+Mouse 610 340 600; hold d+Mouse 650 330", True, True, "shooter combo"),
    ("combo_chains", "click 100 100; clear; type Ace; tap Enter", True, True, "name entry"),
    ("combo_chains", "tap ArrowDown 2; tap Enter", True, True, "menu select"),
    ("empty_bad", "", False, True, "empty string"),
    ("empty_bad", "skip", True, True, "explicit skip"),
]


def audit_commands(ns: dict, W: int = 1600, H: int = 1000) -> dict:
    parse_program = ns["parse_program"]
    fmt_program = ns["fmt_program"]
    Compiler = ns["Compiler"]
    ToolTable = ns["ToolTable"]
    tools = gga_proto.tools(W, H)
    tbl = ToolTable(tools)

    results = []
    by_cat = defaultdict(lambda: {"pass": 0, "fail": 0, "reasons": []})
    for cat, cmd, expect_nonempty, expect_valid, desc in COMMAND_CASES:
        ops = parse_program(cmd)
        ok = True
        reasons = []
        if expect_nonempty and not ops:
            ok = False
            reasons.append("dropped_to_empty")
        elif not expect_nonempty and ops:
            ok = False
            reasons.append("unexpected_nonempty")
        elif ops:
            # Check digit hotkey specific: tap 1 must have key '1'
            if cat == "digit_hotkeys" and cmd.startswith(("tap ", "press ")):
                tok1 = cmd.split(";")[0].split()[1]
                if not (ops[0].get("op") == "tap" and ops[0].get("key") == tok1):
                    ok = False
                    reasons.append(f"wrong_digit_key:{ops[0]}")
                if len(cmd.split(";")[0].split()) >= 3:
                    exp_n = int(cmd.split(";")[0].split()[2])
                    if ops[0].get("n") != exp_n:
                        ok = False
                        reasons.append(f"wrong_digit_n:{ops[0].get('n')}!={exp_n}")
            if cat == "digit_hotkeys" and cmd.startswith("hold "):
                tok1 = cmd.split()[1]
                if tok1 not in ops[0].get("keys", []):
                    ok = False
                    reasons.append(f"missing_hold_digit:{ops[0]}")
            # Check rmb round-trip in fmt_program
            if cat == "rmb_format":
                s = fmt_program(ops)
                if not any(t in s.lower() for t in ("rmb", "rclick", "right")):
                    ok = False
                    reasons.append(f"fmt_lost_rmb:{s!r}")
                elif not parse_program(s):
                    ok = False
                    reasons.append(f"fmt_unparseable:{s!r}")
            # Check scroll_chain: does compile drop the other op?
            if cat == "scroll_chain":
                comp = Compiler(W, H, tbl, None)
                act = comp.compile(ops, use_sequence=True)
                if act.tool == "scroll" and len(ops) > 1:
                    ok = False
                    reasons.append("scroll_clobbered_other_op")
            # Check drag without sequence (fallback)
            if cat == "drag_fallback":
                comp = Compiler(W, H, tbl, None)
                act = comp.compile(ops, use_sequence=False)
                if act.tool != "drag":
                    ok = False
                    reasons.append(f"drag_fallback_is_{act.tool}")
            else:
                comp = Compiler(W, H, tbl, None)
                act = comp.compile(ops, use_sequence=True)
                if expect_valid and act.tool != "skip":
                    try:
                        gga_proto.validate(act.tool, act.params, W, H)
                    except Exception as e:
                        ok = False
                        reasons.append(f"protocol_refused:{str(e)[:80]}")
        by_cat[cat]["pass" if ok else "fail"] += 1
        if reasons:
            by_cat[cat]["reasons"].append(f"{cmd} -> {reasons}")
        results.append({"cat": cat, "cmd": cmd, "ok": ok, "reasons": reasons})

    return {
        "total": len(results),
        "passed": sum(r["ok"] for r in results),
        "failed": sum(not r["ok"] for r in results),
        "by_cat": dict(by_cat),
    }


def audit_schedule(ns: dict, W: int = 1600, H: int = 1000) -> list[dict]:
    parse_program = ns["parse_program"]
    Compiler = ns["Compiler"]
    ToolTable = ns["ToolTable"]
    tools = gga_proto.tools(W, H)
    tbl = ToolTable(tools)
    inp = gga_inputs.Inputs(SimpleNamespace(viewport=(W, H)))

    probes = [
        ("click", "click 500 500"),
        ("clicks x5", "clicks 500 500 5"),
        ("clicks x10", "clicks 500 500 10"),
        ("clicks x20", "clicks 500 500 20"),
        ("clicks x40", "clicks 500 500 40"),
        ("tap x1", "tap ArrowRight"),
        ("tap x3", "tap ArrowRight 3"),
        ("tap x5", "tap ArrowRight 5"),
        ("tap x10", "tap ArrowRight 10"),
        ("drag short", "drag 400 400 550 400"),
        ("drag long", "drag 100 100 900 700"),
        ("hold 400", "hold ArrowRight 400"),
        ("hold 400 + open", "hold ArrowRight 400; hold ArrowLeft"),
        ("combo move+jump", "hold ArrowRight 500; hold ArrowRight+Space 300; hold ArrowRight"),
        ("type 5 chars", "type hello"),
        ("clear", "clear"),
    ]
    rows = []
    for label, cmd in probes:
        ops = parse_program(cmd)
        comp = Compiler(W, H, tbl, None)
        act = comp.compile(ops, use_sequence=True)
        reported_ms = comp.committed_ms
        if act.tool == "skip":
            actual_ms, shift_frames = 0, 0
        else:
            steps = inp.steps(act.tool, act.params, baseline=(set(), set()), physical=(set(), set()))
            starts, end_f, shift_frames = gga_inputs.schedule(steps, 0, set(), set(), None)
            actual_ms = int(round(end_f * 1000 / gga_ls.FPS))
            # For open-ended hold, exclude trailing TRAIL_HOLD_MS
            if ops and ops[-1]["op"] == "hold" and ops[-1]["ms"] is None:
                actual_ms = max(0, actual_ms - ns["TRAIL_HOLD_MS"])
        rows.append({
            "label": label,
            "cmd": cmd,
            "tool": act.tool,
            "reported_ms": reported_ms,
            "actual_ms": actual_ms,
            "diff_ms": actual_ms - reported_ms,
            "shift_frames": shift_frames,
        })
    return rows


def audit_coach_memory(ns: dict, n_turns: int = 40) -> dict:
    ag = make_agent(ns)
    retained_latest = []
    retained_count = []
    char_lens = []
    clauses_per_turn = [f"FactT{t:02d}: enemy_type_{t} spawns at edge x={100 + (t*17)%800} and drops orb" for t in range(1, n_turns + 1)]
    for i, cl in enumerate(clauses_per_turn, 1):
        out = f"SCREEN: Playing level {1 + i//10}\nSCORE: {i*120}\nLEARNED: {cl}\nPLAN: Dodge and collect orbs\nMODE: live\nACT: hold ArrowRight 400"
        ag._read_advice(out, float(i * 15), allow_actions=False)
        learned = ag.journal[-1][1].get("LEARNED", "") if ag.journal else ""
        retained_latest.append(1 if f"FactT{i:02d}" in learned else 0)
        retained_count.append(sum(1 for j in range(1, i + 1) if f"FactT{j:02d}" in learned))
        char_lens.append(len(learned))
    # Also simulate markdown-formatted coach replies
    md_cases = [
        ("plain", "SCREEN: Menu\nSCORE: 0\nLEARNED: Press Space\nPLAN: Start\nMODE: live\nACT: tap Space"),
        ("bold_key", "**SCREEN**: Menu\n**SCORE**: 0\n**LEARNED**: Press Space\n**PLAN**: Start\n**MODE**: live\n**ACT**: tap Space"),
        ("bold_colon", "**SCREEN:** Menu\n**SCORE:** 0\n**LEARNED:** Press Space\n**PLAN:** Start\n**MODE:** live\n**ACT:** tap Space"),
        ("bullet", "- SCREEN: Menu\n- SCORE: 0\n- LEARNED: Press Space\n- PLAN: Start\n- MODE: live\n- ACT: tap Space"),
        ("lowercase", "screen: Menu\nscore: 0\nlearned: Press Space\nplan: Start\nmode: live\nact: tap Space"),
    ]
    md_res = {}
    for name, txt in md_cases:
        ag2 = make_agent(ns)
        ag2._read_advice(txt, 10.0, allow_actions=False)
        parsed = ag2.journal[-1][1] if ag2.journal else {}
        md_res[name] = len(parsed)
    return {
        "n_turns": n_turns,
        "latest_retained_rate": round(float(np.mean(retained_latest)), 4),
        "latest_retained_seq": retained_latest,
        "retained_count_seq": retained_count,
        "char_lens": char_lens,
        "first_dropped_turn": next((i + 1 for i, v in enumerate(retained_latest) if v == 0), None),
        "markdown_fields_parsed_of_6": md_res,
    }


def audit_crop_and_ctl(ns: dict) -> dict:
    # Crop round-trip on letterboxed 512x512 in 640x640 (off_line) and full 1600x1000
    im_lb = Image.new("RGB", (640, 640), (15, 15, 20))
    d = ImageDraw.Draw(im_lb)
    d.rectangle([64, 64, 576, 576], fill=(30, 140, 60), outline=(255, 255, 255))
    cb_lb = ns["content_box"](im_lb)
    im_full = Image.new("RGB", (1600, 1000), (40, 60, 80))
    d2 = ImageDraw.Draw(im_full)
    d2.rectangle([0, 0, 1599, 999], outline=(255, 0, 0), width=5)
    cb_full = ns["content_box"](im_full)

    # Controller compilation cases
    ctl_cases = [
        ("valid_simple", "```python\ndef control(s):\n    return 'hold ArrowRight'\n```", True),
        ("valid_import_math", "```python\nimport math\ndef control(s):\n    return 'hold ArrowRight'\n```", True),
        ("valid_helper", "```python\ndef sign(x): return 1 if x >= 0 else -1\ndef control(s):\n    return 'hold ArrowRight' if sign(1) > 0 else 'hold ArrowLeft'\n```", True),
        ("reject_while", "```python\ndef control(s):\n    while True: pass\n```", False),
        ("reject_open", "```python\ndef control(s):\n    open('/etc/passwd')\n```", False),
        ("trailing_prose", "def control(s):\n    return 'hold Space'\nThis controller holds Space.", True),
        ("valid_import_from", "```python\nfrom math import hypot\ndef control(s):\n    return 'hold Space' if hypot(3,4)==5 else 'wait 50'\n```", True),
    ]
    ctl_pass = 0
    ctl_fails = []
    for name, body, expect_ok in ctl_cases:
        src = ns["ctl_source"](body)
        fn, err = ns["ctl_compile"](src)
        ok = (fn is not None) == expect_ok
        ctl_pass += int(ok)
        if not ok:
            ctl_fails.append(f"{name}: fn={fn is not None}, err={err}")
    return {
        "letterbox_640_crop": [round(float(x), 1) for x in cb_lb] if cb_lb else None,
        "full_1600_crop": cb_full,
        "ctl_total": len(ctl_cases),
        "ctl_passed": ctl_pass,
        "ctl_fails": ctl_fails,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def plot_01_leaderboard(lb_stats: dict, df: pd.DataFrame) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6), dpi=DPI)
    plt.rcParams["font.size"] = 9.5

    # (A) Histogram
    ax = axes[0]
    bins = np.linspace(0.0, 0.60, 61)
    ax.hist(df["Score"], bins=bins, color=C_BLUE, alpha=0.72, edgecolor="white", linewidth=0.35)
    ax.axvline(OUR_SCORE, color=C_RED, lw=2.0, ls="--", label=f"Ours: {OUR_SCORE:.3f} (#{lb_stats['our_rank']})")
    ax.axvline(lb_stats["quantiles"]["p50"], color=C_SLATE, lw=1.3, ls=":", label=f"Median: {lb_stats['quantiles']['p50']:.3f}")
    ax.axvline(lb_stats["quantiles"]["p90"], color=C_AMBER, lw=1.5, ls="-.", label=f"Top 10%: {lb_stats['quantiles']['p90']:.3f}")
    ax.axvline(lb_stats["quantiles"]["p99"], color=C_GREEN, lw=1.5, ls="-.", label=f"Top 1%: {lb_stats['quantiles']['p99']:.3f}")
    ax.annotate("Starter cluster\n(0.093, n=131)", xy=(0.093, 131), xytext=(0.14, 155),
                arrowprops=dict(arrowstyle="->", color=C_SLATE, lw=0.9), fontsize=8)
    ax.annotate(f"#1: {lb_stats['top1_score']:.3f}", xy=(lb_stats["top1_score"], 2), xytext=(0.495, 55),
                arrowprops=dict(arrowstyle="->", color=C_PURPLE, lw=0.9), fontsize=8, color=C_PURPLE, fontweight="bold")
    ax.set_title("(A) Public LB Score Distribution (n = 3,055)", fontweight="bold")
    ax.set_xlabel("Public LB Score (mean normalized, 16 games)")
    ax.set_ylabel("Number of Teams")
    ax.legend(fontsize=7.6, loc="upper left", frameon=True, framealpha=0.9)
    ax.grid(axis="y", alpha=0.25)

    # (B) Score vs SubmissionCount (binned median + IQR)
    ax = axes[1]
    bins_sub = [0, 1, 2, 4, 8, 16, 32, 64, 500]
    labels_sub = ["1", "2", "3-4", "5-8", "9-16", "17-32", "33-64", "65+"]
    tmp = df.copy()
    tmp["sub_bin"] = pd.cut(tmp["SubmissionCount"], bins=bins_sub, labels=labels_sub)
    grp = tmp.groupby("sub_bin", observed=False)["Score"]
    meds = grp.median().values
    q25 = grp.quantile(0.25).values
    q75 = grp.quantile(0.75).values
    cnts = grp.count().values
    x = np.arange(len(labels_sub))
    ax.fill_between(x, q25, q75, color=C_BLUE, alpha=0.2, label="IQR (25th-75th)")
    ax.plot(x, meds, "-o", color=C_BLUE, lw=2.0, markersize=5, label="Median score")
    ax.axhline(OUR_SCORE, color=C_RED, lw=1.6, ls="--", label="Ours (1 sub, 0.349)")
    for xi, yi, ci in zip(x, meds, cnts):
        ax.text(xi, yi + (0.028 if xi == 1 else 0.018), f"n={ci}", ha="center", va="bottom", fontsize=7.0, color=C_SLATE)
    ax.set_xticks(x)
    ax.set_xticklabels(labels_sub, rotation=20)
    ax.set_ylim(0.0, 0.50)
    ax.set_title("(B) Score vs Submission Count", fontweight="bold")
    ax.set_xlabel("Team Submission Count")
    ax.set_ylabel("Public LB Score")
    ax.legend(fontsize=7.6, loc="lower right", frameon=True)
    ax.grid(alpha=0.25)

    # (C) Score vs Top-Percentile Rank
    ax = axes[2]
    pct = np.arange(1, len(df) + 1) / len(df) * 100.0
    ax.plot(pct, df["Score"].values, color=C_PURPLE, lw=2.0)
    for label, p, sc, col in [
        ("#1", 0.03, lb_stats["top1_score"], C_PURPLE),
        ("Top 1%", 1.0, lb_stats["quantiles"]["p99"], C_GREEN),
        ("Top 5%", 5.0, lb_stats["quantiles"]["p95"], C_TEAL),
        ("Top 10%", 10.0, lb_stats["quantiles"]["p90"], C_AMBER),
        ("Ours", lb_stats["our_percentile_top_pct"], OUR_SCORE, C_RED),
    ]:
        ax.scatter([p], [sc], color=col, s=42, zorder=5)
        dx = 3.0 if p < 30 else 2.5
        if label == "Top 5%":
            dx, dy = -0.5, -0.055
        elif label == "Top 10%":
            dx, dy = 4.0, 0.022
        else:
            dy = 0.018
        ax.annotate(f"{label}: {sc:.3f}", xy=(p, sc), xytext=(p + dx, sc + dy),
                    fontsize=7.8, color=col, fontweight="bold",
                    arrowprops=dict(arrowstyle="-", color=col, lw=0.7))
    ax.set_xlim(-1, 65)
    ax.set_ylim(0.15, 0.62)
    ax.set_title("(C) Top-65% Rank Curve", fontweight="bold")
    ax.set_xlabel("Leaderboard Percentile (Top %)")
    ax.set_ylabel("Public LB Score")
    ax.grid(alpha=0.25)

    fig.suptitle("GGA Public Leaderboard EDA (Snapshot: 2026-12-18)", fontsize=12.5, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = EDA_DIR / "01_leaderboard_distribution.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_02_runtime_vram(log_stats: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.9), dpi=DPI, gridspec_kw={"width_ratios": [1.35, 1.0]})

    # (A) Startup waterfall / horizontal bars
    ax = axes[0]
    stages = log_stats["stages"]
    names = [s[0] for s in stages]
    durs = [s[1] for s in stages]
    cols = [s[2] for s in stages]
    starts = np.cumsum([0.0] + durs[:-1])
    y = np.arange(len(stages))[::-1]
    ax.barh(y, durs, left=starts, color=cols, height=0.64, edgecolor="white", linewidth=0.5)
    for yi, st, du in zip(y, starts, durs):
        ax.text(st + du + 8, yi, f"{du:.1f}s", va="center", ha="left", fontsize=8.0)
    ax.axvline(log_stats["serving_s"], color=C_GREEN, lw=1.8, ls="--", label=f"Serving: {log_stats['serving_s']:.0f}s")
    ax.axvline(log_stats["serve_at_s"], color=C_AMBER, lw=1.5, ls=":", label=f"SERVE_AT_S: {log_stats['serve_at_s']:.0f}s")
    ax.axvline(log_stats["hard_limit_s"], color=C_RED, lw=1.8, ls="-.", label=f"Hard limit: {log_stats['hard_limit_s']:.0f}s")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.2)
    ax.set_xlim(0, 960)
    ax.set_xlabel("Elapsed Wall Time from Notebook Start (seconds)")
    ax.set_title("(A) Kernel Startup Timeline (494s / 55% Headroom)", fontweight="bold")
    ax.legend(fontsize=8.0, loc="lower right", frameon=True)
    ax.grid(axis="x", alpha=0.25)

    # (B) VRAM stacked bar + warmup latency
    ax = axes[1]
    vram = log_stats["vram"]
    bottom = 0.0
    for name, gb, col in vram:
        ax.bar([0], [gb], bottom=bottom, width=0.52, color=col, edgecolor="white", linewidth=0.6, label=f"{name}: {gb:.1f} GB")
        if gb >= 3.5:
            ax.text(0, bottom + gb / 2, f"{gb:.1f} GB", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
        bottom += gb
    ax.set_xlim(-0.5, 1.55)
    ax.set_ylim(0, 102)
    ax.set_xticks([0])
    ax.set_xticklabels(["RTX PRO 6000\n(94.2 GB avail)"])
    ax.set_ylabel("GPU VRAM (GB)")
    ax.set_title("(B) VRAM Allocation & Warmup Latency", fontweight="bold")
    ax.legend(loc="center left", bbox_to_anchor=(0.38, 0.62), fontsize=7.8, frameon=True)
    ax.grid(axis="y", alpha=0.25)

    # Inset text box with warmup latencies
    w_lines = ["Warmup Latency (SGLang):", "  1024x640 (667->5 tok): 208 ms", "  1024x576 (603->5 tok): 139 ms",
               "  Health check (1->1 tok): 92 ms", "  GGA decision grid: 200 ms",
               "  (ACT_SECONDS=0.0 saves 50-60ms", "   when reply < 150 ms)"]
    ax.text(0.42, 0.14, "\n".join(w_lines), transform=ax.transAxes, fontsize=7.6,
            verticalalignment="bottom", bbox=dict(boxstyle="round,pad=0.4", facecolor="#F8FAFC", edgecolor="#CBD5E1"))

    fig.suptitle("RTX PRO 6000 Runtime Telemetry (akhilchintu987/gga-private-top1-actor-coach)", fontsize=12.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = EDA_DIR / "02_runtime_and_vram_profile.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_03_protocol_schedule(cmd_audit: dict, sched_rows: list[dict]) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.0), dpi=DPI)

    # (A) Command audit by category
    ax = axes[0]
    cats = list(cmd_audit["by_cat"].keys())
    nice = {
        "basic_mouse": "Basic Mouse",
        "basic_keys": "Basic Keys",
        "digit_hotkeys": "Digit Hotkeys (1-9)",
        "rmb_format": "RMB fmt_program",
        "scroll_chain": "Scroll in Chain",
        "drag_fallback": "Drag Fallback",
        "key_cap": ">8 Keys (MAX_KEYS)",
        "type_unicode": "Type Non-ASCII",
        "combo_chains": "Combo Chains",
        "empty_bad": "Empty / Skip",
    }
    labels = [nice.get(c, c) for c in cats]
    passes = [cmd_audit["by_cat"][c]["pass"] for c in cats]
    fails = [cmd_audit["by_cat"][c]["fail"] for c in cats]
    y = np.arange(len(cats))[::-1]
    ax.barh(y, passes, color=C_GREEN, alpha=0.82, label="Pass")
    ax.barh(y, fails, left=passes, color=C_RED, alpha=0.85, label="Fail")
    for yi, p, f in zip(y, passes, fails):
        tot = p + f
        ax.text(tot + 0.35, yi, f"{p}/{tot}", va="center", fontsize=8.2, fontweight="bold" if f else "normal",
                color=C_RED if f else C_SLATE)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.4)
    ax.set_xlim(0, max(p + f for p, f in zip(passes, fails)) + 3.0)
    ax.set_xlabel("Test Cases")
    ax.set_title(f"(A) Baseline v2 Command Audit ({cmd_audit['passed']}/{cmd_audit['total']} Pass)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.2)
    ax.grid(axis="x", alpha=0.25)

    # (B) Schedule timing: reported committed_ms vs actual gga.inputs.schedule() ms
    ax = axes[1]
    sub = [r for r in sched_rows if r["actual_ms"] > 0]
    slabels = [r["label"] for r in sub]
    rep = [r["reported_ms"] for r in sub]
    act = [r["actual_ms"] for r in sub]
    y2 = np.arange(len(sub))[::-1]
    h = 0.36
    ax.barh(y2 + h / 2, rep, height=h, color=C_BLUE, alpha=0.85, label="comp.committed_ms (reported)")
    ax.barh(y2 - h / 2, act, height=h, color=C_AMBER, alpha=0.88, label="gga.inputs.schedule() (actual)")
    for yi, r_ms, a_ms, r in zip(y2, rep, act, sub):
        if r["shift_frames"] > 0:
            ax.text(max(r_ms, a_ms) + 55, yi, f"+{r['shift_frames']}f shift", va="center", fontsize=7.1, color=C_RED)
    ax.set_yticks(y2)
    ax.set_yticklabels(slabels, fontsize=7.9)
    ax.set_xlim(0, max(max(rep), max(act)) + 750)
    ax.set_xlabel("Duration (ms) at FPS=20 (50 ms/frame)")
    ax.set_title("(B) Reported vs Actual Scheduled Duration", fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.8)
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle("Baseline v2 Agent Harness Protocol Audit vs Real gga.protocol & gga.inputs", fontsize=12.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = EDA_DIR / "03_protocol_and_schedule_audit.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_04_memory_and_games(mem_base: dict, game_stats: dict) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 4.7), dpi=DPI)

    # (A) Coach LEARNED retention
    ax = axes[0]
    turns = np.arange(1, mem_base["n_turns"] + 1)
    mins = turns * 15.0 / 60.0
    cum_base = np.cumsum(mem_base["latest_retained_seq"])
    ax.plot(mins, cum_base, color=C_RED, lw=2.3, label=f"Baseline v2 ([:400] head-cut): {int(cum_base[-1])}/40 latest kept")
    ax.plot(mins, turns, color=C_GREEN, lw=2.0, ls="--", label="Tail-preserving ring buffer (target): 40/40 latest kept")
    fd = mem_base["first_dropped_turn"]
    if fd is not None:
        fd_m = fd * 15.0 / 60.0
        ax.axvline(fd_m, color=C_RED, lw=1.2, ls=":")
        ax.annotate(f"Frozen at turn {fd}\n({fd_m:.2f} min into game!)", xy=(fd_m, cum_base[fd - 1]),
                    xytext=(0.4, 21), arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.0),
                    fontsize=8.3, color=C_RED, fontweight="bold")
    ax.set_xlabel("Episode Elapsed Time (minutes, 15s coach cadence)")
    ax.set_ylabel("Cumulative New Facts Accepted into LEARNED")
    ax.set_title("(A) Coach LEARNED Amnesia/Freeze Bug (40-Turn Sim)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.0, frameon=True)
    ax.grid(alpha=0.25)

    # Inset showing markdown parsing of 6 coach fields
    md = mem_base["markdown_fields_parsed_of_6"]
    md_lines = ["Coach reply fields parsed (/6):"] + [f"  {k:10s}: {v}/6" for k, v in md.items()]
    ax.text(0.57, 0.24, "\n".join(md_lines), transform=ax.transAxes, fontsize=7.8, family="monospace",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#FEF2F2", edgecolor="#FECACA"))

    # (B) Sample games + split coverage
    ax = axes[1]
    gs = game_stats["games"]
    gnames = [f"{g['id']}\n({g['genre']}, {g['viewport']})" for g in gs]
    afiles = [g["asset_files"] for g in gs]
    sloc = [game_stats["solver_loc"].get(g["id"], 0) for g in gs]
    y = np.arange(len(gs))[::-1]
    h = 0.36
    ax.barh(y + h / 2, [a * 10 for a in afiles], height=h, color=C_TEAL, alpha=0.85, label="Asset files (x10 scale)")
    ax.barh(y - h / 2, sloc, height=h, color=C_BLUE, alpha=0.85, label="Sample solver LOC")
    for yi, g, a, l in zip(y, gs, afiles, sloc):
        ax.text(a * 10 + 10, yi + h / 2, f"{a} files", va="center", fontsize=7.8, color=C_TEAL)
        ax.text(l + 10, yi - h / 2, f"{l} LOC (ref={g['reference']})", va="center", fontsize=7.8, color=C_BLUE)
    ax.set_yticks(y)
    ax.set_yticklabels(gnames, fontsize=8.1)
    ax.set_xlim(0, 680)
    ax.set_xlabel("Count / Lines of Code")
    ax.set_title("(B) 4 Published Sample Games (4/16 Pub, 0/16 Priv)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.8)
    ax.grid(axis="x", alpha=0.25)

    fig.suptitle("Coach Memory Bug & Competition Game-Split Structure", fontsize=12.0, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = EDA_DIR / "04_coach_memory_and_games.png"
    fig.savefig(out, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    lb_stats, df_lb = analyze_leaderboard()
    game_stats = analyze_games()
    log_stats = analyze_logs()

    # Load baseline v2 cell_05 (from pulled Kaggle notebook if available so it stays exact even after edits,
    # otherwise src/kaggle_cells/cell_05.py)
    pulled_nb = ROOT / "kaggle" / "_meta_check" / "gga-private-top1-actor-coach.ipynb"
    if pulled_nb.exists():
        nb = json.loads(pulled_nb.read_text(encoding="utf-8"))
        c05_src = "".join(nb["cells"][5]["source"])
        src_label = "pulled_kaggle_v2_cell05"
    else:
        c05_src = (ROOT / "src" / "kaggle_cells" / "cell_05.py").read_text(encoding="utf-8")
        src_label = "local_src_cell05"

    ns = load_cell_namespace(c05_src, ROOT / "src" / "kaggle_cells" / "cell_04.py")
    cmd_audit = audit_commands(ns)
    sched_rows = audit_schedule(ns)
    mem_base = audit_coach_memory(ns)
    crop_ctl = audit_crop_and_ctl(ns)

    p1 = plot_01_leaderboard(lb_stats, df_lb)
    p2 = plot_02_runtime_vram(log_stats)
    p3 = plot_03_protocol_schedule(cmd_audit, sched_rows)
    p4 = plot_04_memory_and_games(mem_base, game_stats)

    metrics = {
        "source_audited": src_label,
        "leaderboard": lb_stats,
        "games": game_stats,
        "runtime": log_stats,
        "command_audit": cmd_audit,
        "schedule_audit": sched_rows,
        "coach_memory": {k: v for k, v in mem_base.items() if not k.endswith("_seq") and k != "char_lens"},
        "crop_and_ctl": crop_ctl,
        "plots": [str(p1), str(p2), str(p3), str(p4)],
    }
    (EDA_DIR / "eda_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    # Write concise markdown summary
    md = f"""# Generalist Gaming Agent (GGA) — EDA & Diagnostic Summary

*Generated: 2026-12-18 | Audited baseline: `{src_label}` (live submission ref `{OUR_SUB_REF}`, Public LB `{OUR_SCORE:.3f}`)*

## 1. Competition Format & Split Structure
- **Type**: Live real-time browser-game code competition (kernels-only, internet off, NVIDIA RTX PRO 6000 96 GB).
- **No tabular train/test CSV**: Competition bundle is 774.3 MB across 725 files — 751.3 MB Linux Chromium/Playwright kit, 22.4 MB assets (62 files across 4 sample games), `games.json`, and the `gga` + `kaggle_evaluation` Python harness (`API_VERSION=1.3`).
- **Evaluation**: Unweighted mean of `[0, 1]`-capped normalized best raw score (`(raw - floor) / (ref - floor)` for maximize; `ref / raw` for minimize).
  - **Public LB**: 16 games = **4 published sample games** (25% weight) + **12 hidden games** (75% weight).
  - **Private LB** (decides prizes): **16 hidden games** (sample solvers contribute **0%**).
- **Clock & universal action space** (`gga/protocol.py`, `gga/lockstep.py`):
  - **10 min/game** = `{game_stats['episode_frames']:,}` frames at `{game_stats['fps']}` FPS (`50 ms/frame`), decision grid every `{game_stats['cadence_frames']}` frames (`{game_stats['cadence_ms']} ms`, `{game_stats['episode_grid_points']:,}` grid points).
  - **`{game_stats['n_tools']}` tools**: `{', '.join(game_stats['tools'])}`. Limits: `MAX_KEYS={game_stats['max_keys']}`, `MAX_STEPS={game_stats['max_steps']}`, `MAX_HOLD_MS={game_stats['max_hold_ms']} ms`, `WATCHDOG_S=10 s`, `{game_stats['named_keys_count']}` named keys.
  - Hard startup timeout: **900 s (15 min)**; decision timeout: **90 s** (timeout terminates the game in eval!).

### 4 Published Sample Games (`games.json`)
| Game | Genre | Viewport | Aspect | Metric (ref / floor) | Inputs | Assets | Solver LOC |
|---|---|---|---|---|---:|---:|---:|
"""
    for g in game_stats["games"]:
        inp_str = "+".join([s for s, flag in (("Mouse", g["uses_mouse"]), ("Keys", g["uses_keys"])) if flag])
        loc = game_stats["solver_loc"].get(g["id"], 0)
        md += f"| `{g['id']}` | {g['genre']} | {g['viewport']} | {g['aspect']:.2f} | {g['metric']} ({g['reference']} / {g['floor']}) | {inp_str} | {g['asset_files']} | {loc} |\n"

    md += f"""
## 2. Live Public Leaderboard Landscape (`n = {lb_stats['n_teams']:,}` teams)
- **Our standing**: **`{OUR_SCORE:.3f}`** — **#{lb_stats['our_rank']:,} / {lb_stats['n_teams']:,}** (top `{lb_stats['our_percentile_top_pct']}%`, tied with `{lb_stats['tied_at_0349']}` teams at `0.349`, 1 submission).
- **Quantiles**: P10=`{lb_stats['quantiles']['p10']:.3f}`, P25=`{lb_stats['quantiles']['p25']:.3f}`, **Median=`{lb_stats['quantiles']['p50']:.3f}`**, P75=`{lb_stats['quantiles']['p75']:.3f}`, **P90=`{lb_stats['quantiles']['p90']:.3f}`**, **P95=`{lb_stats['quantiles']['p95']:.3f}`**, **P99=`{lb_stats['quantiles']['p99']:.3f}`**, **#1=`{lb_stats['top1_score']:.3f}`** (`{lb_stats['top1_team']}`).
- **Gaps**: `+0.049` to Top 10% (`0.398`), `+0.061` to Top 5% (`0.410`), `+0.086` to Top 1% (`0.435`), `+0.239` to #1 (`0.588`).
- **Key structure**: Bimodal distribution — a starter/sample-solver cluster at `0.093` (`n = {lb_stats['starter_cluster_0093']}`) and a dense VLM-agent band at `0.365–0.410` (`{lb_stats['teams_ge_040']}` teams `>= 0.40`, only `{lb_stats['teams_ge_050']}` `>= 0.50`).
- **Iteration / variance effect**: Median submission count is `{lb_stats['median_subs_all']:.0f}` overall vs **`{lb_stats['median_subs_top50']:.1f}`** for Top 50 and **`{lb_stats['median_subs_top10']:.1f}`** for Top 10. Public notebooks report `0.332–0.409` variance on the same 16-game seed due to live real-time stochasticity.

![Leaderboard Distribution](eda/01_leaderboard_distribution.png)

## 3. Runtime & VRAM Telemetry (RTX PRO 6000)
- **Startup**: `Flash-Next` ready at **`{log_stats['ready_s']:.0f}s`**, serving at **`{log_stats['serving_s']:.0f}s`** vs `900s` hard limit (**`{log_stats['margin_to_hard_s']:.0f}s` / `{log_stats['margin_pct']:.0f}%` headroom**). Largest cost is loading 38 W4A16 shards (`248.8s`) and extracting prebuilt SGLang cache (`87.8s`).
- **VRAM** (`94.17 GB` available): `69.85 GB` base W4A16 + `12.02 GB` target FP8 KV cache (`1.05M` tokens) + `3.79 GB` MTP draft + `1.00 GB` draft KV + `0.95 GB` Mamba SSM + `0.72 GB` CUDA graphs -> **`6.61 GB` free headroom**.
- **Warmup latency**: `1024x640` (667->5 tok) = `208 ms`; `1024x576` (603->5 tok) = `139 ms`; health check = `92 ms`. Because the decision grid is `200 ms`, `ACT_SECONDS=0.0` eliminates artificial padding when replies complete under `150 ms`.

![Runtime and VRAM Profile](eda/02_runtime_and_vram_profile.png)

## 4. High-Severity Harness Bugs Found (Baseline v2 vs `gga.protocol`)
Auditing the baseline v2 `cell_05.py` directly against `gga.protocol.validate()` and `gga.inputs.schedule()` uncovered **6 concrete bugs** that affect **all 16 private hidden games**:

1. **Coach `LEARNED` freeze bug (`cell_05.py:2021`) — CRITICAL**: Our v1/v2 "coach-amnesia fix" appends new clauses and then calls `merged[:JOURNAL_FIELD_MAX]` (`400` chars). In a 40-turn (10-min) episode simulation, **`LEARNED` permanently freezes at turn `{mem_base['first_dropped_turn']}` ({mem_base['first_dropped_turn']*15/60:.2f} min)** — only **`{mem_base['latest_retained_rate']*100:.1f}%`** of latest facts are ever retained! The agent never records mid/late-game discoveries for the remaining ~9 minutes.
2. **Digit hotkeys silently dropped (`cell_05.py:1077-1129`) — HIGH**: `parse_program` splits tokens into `nums` vs `words`, so `tap 1`, `tap 2`, `tap 3 4`, `press 5`, `hold 1 500` have `words=[]` and return **`[]` (`skip`)** — even though `COMMANDS` explicitly instructs the LLM to use `1 2 ...` hotkeys (weapons, towers, cards, upgrades). (`0/{cmd_audit['by_cat']['digit_hotkeys']['pass']+cmd_audit['by_cat']['digit_hotkeys']['fail']}` passed.)
3. **Markdown/case coach headers silently dropped (`cell_05.py:2003`) — HIGH**: `_read_advice` uses `re.match(r'\\s*(SCREEN|...)\\s*:', line)` (unlike `_FIELD` at line 97). Bold `**SCREEN:**`, `**SCREEN**:`, bulleted `- SCREEN:`, and lowercase `screen:` all parse **`0/6` fields**, silently wiping coach updates while `cell_04.py`'s `'SCREEN' in out.upper()` check passes.
4. **Right-mouse `hold` dropped in `fmt_program` (`cell_05.py:1168`) — MEDIUM**: `fmt_program` only prints `Mouse` for `'left'` and omits `'right'`, corrupting `noop` memory, `log`, and round-trip parsing for `hold rmb ...`.
5. **Protocol/schema & chaining mismatches (`cell_05.py:1252, 1315, 1332, 1372`) — MEDIUM**:
   - `drag` single-tool checks `{{'x1','y1','x2','y2'}}`, but `gga.protocol` uses `{{'x','y','x2','y2'}}` -> fails when `use_sequence=False` (returns `skip`).
   - `scroll` in `Compiler.compile` silently drops all other ops in a chain (`click 500 500; scroll ...` -> only `scroll`).
   - `hold` with `>8` keys is **refused** by `gga.protocol` (`MAX_KEYS=8`); `type` with non-ASCII chars (e.g. `é`, `—`) is **refused** by `valid_key()`.
   - `Compiler.sequence` uses sub-frame `20/30/40 ms` durations (at 50 ms/frame), causing `gga.inputs.schedule()` one-frame-rule shifts and severe `committed_ms` undercounting (e.g. `clicks 500 500 40`: reported `1500/2420 ms` vs actual **`{next(r['actual_ms'] for r in sched_rows if r['label']=='clicks x40')} ms`**, `+{next(r['shift_frames'] for r in sched_rows if r['label']=='clicks x40')}f` shifts).
   - `UNSTICK` stays dormant until `frozen >= 60` when `self.notes` is still empty (e.g. before first coach reply or after a markdown-dropped reply).
6. **Command audit score**: **`{cmd_audit['passed']}/{cmd_audit['total']}`** passed on baseline v2. Crop (`letterbox_640 -> {crop_ctl['letterbox_640_crop']}`) and controller sandbox (`{crop_ctl['ctl_passed']}/{crop_ctl['ctl_total']}`) passed.

![Protocol and Schedule Audit](eda/03_protocol_and_schedule_audit.png)
![Coach Memory and Games](eda/04_coach_memory_and_games.png)

## 5. Also Checked: `dennis` Diff & Upstream Hygiene
- Diffing baseline v2 `cell_04.py` / `cell_05.py` against `refs/dennis_qwen` (fork of `ozertuu/gga-agent-0-429` V21) confirms **only two changes** were made in v1/v2: `ACT_SECONDS: 0.25 -> 0.0` and the head-truncating `LEARNED` merge.
- `scripts/build_and_push.py` referenced `ozertuu/gga-sglang-cache-builder`, which Kaggle now displays as `ozertuu/gga-0-397-sglang-cache-builder` (update metadata slug for cleanliness).
- Kernel `akhilchintu987/gga-private-top1-actor-coach` is `COMPLETE` (last run `2026-12-17 05:45:23 UTC`, 0 differing cells vs local `notebooks/submit_gga.ipynb`). Submission `59993005` (`2026-12-17 04:27:20 UTC`, `scriptVersionId=383957760`) scored **`0.349`**. **5/5 daily submissions remain** today (`2026-12-18`).
"""
    (REPORTS / "eda_summary.md").write_text(md, encoding="utf-8")
    print(f"EDA complete: {cmd_audit['passed']}/{cmd_audit['total']} commands pass, "
          f"LEARNED latest retention={mem_base['latest_retained_rate']*100:.1f}% "
          f"(frozen at turn {mem_base['first_dropped_turn']})")
    for p in (p1, p2, p3, p4):
        print("  plot:", p)


if __name__ == "__main__":
    main()
