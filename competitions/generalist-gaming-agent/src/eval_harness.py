"""Strict paired local validation harness: dennis_ref vs v2_baseline vs v3_improved.

Tests every variant on the exact same 6 deterministic suites using the real
competition `gga.protocol.validate()` and `gga.inputs.schedule()` from
`data/comp_meta/gga/`. No GPU or live browser required.
"""
from __future__ import annotations

import contextlib
import io
import json
import random
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "data" / "comp_meta"))

from gga import inputs as gga_inputs  # noqa: E402
from gga import lockstep as gga_ls  # noqa: E402
from gga import protocol as gga_proto  # noqa: E402
from run_eda import (  # noqa: E402
    audit_coach_memory,
    audit_commands,
    audit_crop_and_ctl,
    audit_schedule,
    load_cell_namespace,
    make_agent,
)


def make_jpeg(w: int, h: int, color=(30, 30, 40)) -> bytes:
    im = Image.new("RGB", (w, h), color)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def fuzz_protocol_compliance(ns: dict, n: int = 240, seed: int = 42) -> dict:
    rng = random.Random(seed)
    parse_program = ns["parse_program"]
    Compiler = ns["Compiler"]
    ToolTable = ns["ToolTable"]
    viewports = [(1600, 1000), (1600, 900), (640, 640)]
    tables = {vp: ToolTable(gga_proto.tools(*vp)) for vp in viewports}

    keys_pool = ["w", "a", "s", "d", "ArrowLeft", "ArrowRight", "ArrowUp", "ArrowDown",
                 "Space", "Enter", "Escape", "Shift", "0", "1", "2", "3", "9", "f1", "KeyQ", "Digit7"]
    verbs = ["click", "rclick", "clicks", "move", "drag", "scroll", "tap", "hold", "wait", "clear", "type"]

    exceptions = 0
    refusals = 0
    samples_refused = []
    for i in range(n):
        vp = viewports[i % len(viewports)]
        W, H = vp
        parts = []
        for _ in range(rng.randint(1, 3)):
            v = rng.choice(verbs)
            if v in ("click", "rclick"):
                parts.append(f"{v} {rng.randint(-50, 1050)} {rng.randint(-50, 1050)}")
            elif v == "clicks":
                parts.append(f"clicks {rng.randint(0, 999)} {rng.randint(0, 999)} {rng.randint(1, 60)}")
            elif v == "move":
                parts.append(f"move {rng.randint(0, 999)} {rng.randint(0, 999)} {rng.choice(['', '0', '200', '5000'])}")
            elif v == "drag":
                parts.append(f"drag {rng.randint(0, 999)} {rng.randint(0, 999)} {rng.randint(0, 999)} {rng.randint(0, 999)}")
            elif v == "scroll":
                parts.append(f"scroll {rng.randint(0, 999)} {rng.randint(0, 999)} {rng.choice([-3500, -300, 0, 300, 3500])}")
            elif v == "tap":
                parts.append(f"tap {rng.choice(keys_pool)} {rng.choice(['', '1', '3', '25'])}")
            elif v == "hold":
                ks = "+".join(rng.sample(keys_pool, rng.randint(1, 11)))
                if rng.random() < 0.3:
                    ks += "+" + rng.choice(["Mouse", "rmb"])
                    parts.append(f"hold {ks} {rng.randint(0, 999)} {rng.randint(0, 999)} {rng.choice(['', '400'])}")
                else:
                    parts.append(f"hold {ks} {rng.choice(['', '250', '12000'])}")
            elif v == "wait":
                parts.append(f"wait {rng.choice(['', '0', '200', '9000'])}")
            elif v == "clear":
                parts.append("clear")
            elif v == "type":
                parts.append(f"type {rng.choice(['abc', 'Player_1!', 'café', 'hero—1', 'A B C', '日本語'])}")
        cmd = "; ".join(parts)
        try:
            ops = parse_program(cmd)
            comp = Compiler(W, H, tables[vp], None)
            act = comp.compile(ops, use_sequence=(i % 7 != 0))
            if act.tool != "skip":
                gga_proto.validate(act.tool, act.params, W, H)
        except ValueError as e:
            refusals += 1
            if len(samples_refused) < 5:
                samples_refused.append((cmd, str(e)[:80]))
        except Exception as e:
            exceptions += 1
            if len(samples_refused) < 5:
                samples_refused.append((cmd, f"EXC:{type(e).__name__}:{e}"))
    return {
        "total": n,
        "exceptions": exceptions,
        "refusals": refusals,
        "pass_rate": round((n - exceptions - refusals) / n, 4),
        "samples": samples_refused,
    }


def e2e_agent_smoke(ns: dict) -> dict:
    """Synthetic end-to-end QwenAgent checks (stubbed MANAGER + BackgroundCoach)."""
    checks = {}
    tools = gga_proto.tools(1600, 1000)
    img_bytes = make_jpeg(1600, 1000, (25, 35, 50))

    # Stub MANAGER & BACKGROUND_COACH cleanly
    class FakeManager:
        timing = dict(ACT_SECONDS=0.0, PLAN_SECONDS=0.0, PLAN_EVERY_S=15.0, PLAN_MIN_GAP_S=6.0,
                      ACT_MAX_TOKENS=56, PLAN_MAX_TOKENS=1000)
        reply = "wait 100"
        def ready(self):
            return True
        def generate(self, *a, **k):
            return self.reply

    class FakeCoach:
        def available(self):
            return False

    old_mgr, old_coach = ns["MANAGER"], ns["BACKGROUND_COACH"]
    ns["MANAGER"] = FakeManager()
    ns["BACKGROUND_COACH"] = FakeCoach()
    try:
        # 1. Early-freeze UNSTICK with empty notes should fire by step 15 (vs 60 in baseline)
        ag = make_agent(ns)
        ag.plan_t = 0.0
        unstick_at = None
        for step in range(1, 20):
            obs = gga_proto.Observation(
                image=img_bytes, elapsed_s=step * 0.4,
                info={"width": 1600, "height": 1000, "description": "Test game", "controls": "Click play"},
                last_action={"ok": True},
            )
            ag.step(obs, tools)
            if ag.mode == "unstick" and unstick_at is None:
                unstick_at = step
                break
        checks["early_unstick_step"] = unstick_at
        checks["early_unstick_ok"] = unstick_at is not None and unstick_at <= 16

        # 2. Markdown coach reply parsed & ACT hotkey compiled validly
        ag2 = make_agent(ns)
        ag2._read_advice(
            "1. **SCREEN:** Playing dungeon\n- **SCORE:** 420\n**LEARNED:** Press 2 for shield\n"
            "**PLAN:** Activate shield then move\n**MODE:** live\n**ACT:** tap 2",
            15.0, allow_actions=False,
        )
        checks["md_notes_populated"] = "Playing dungeon" in ag2.notes and "Press 2 for shield" in ag2.notes
        checks["md_score_recorded"] = bool(ag2.scores) and ag2.scores[-1][1] == "420"

        # 3. Single drag sets commit > 0 so next step doesn't immediately cut it
        ag3 = make_agent(ns)
        ns["MANAGER"].reply = "drag 100 100 900 700"
        obs1 = gga_proto.Observation(
            image=img_bytes, elapsed_s=1.0,
            info={"width": 1600, "height": 1000, "description": "Card game", "controls": "Drag cards"},
            last_action={"ok": True},
        )
        act1 = ag3.step(obs1, tools)
        checks["drag_tool"] = act1.tool
        checks["drag_commit_pos"] = (ag3.next_entry is not None and ag3.next_entry["commit"] > 0.0)
        if act1.tool != "skip":
            gga_proto.validate(act1.tool, act1.params, 1600, 1000)

        # 4. LEARNED dedup + refresh moves repeated clause to tail and keeps newest
        ag4 = make_agent(ns)
        ag4._read_advice("SCREEN: Play\nLEARNED: Alpha rule stays true. " + "X" * 300, 10.0, allow_actions=False)
        ag4._read_advice("SCREEN: Play\nLEARNED: Beta new rule. Alpha rule stays true. Gamma latest", 25.0, allow_actions=False)
        learned = ag4.journal[-1][1].get("LEARNED", "")
        checks["learned_has_gamma"] = "Gamma latest" in learned
        checks["learned_len_le_400"] = len(learned) <= ns["JOURNAL_FIELD_MAX"]
    finally:
        ns["MANAGER"], ns["BACKGROUND_COACH"] = old_mgr, old_coach

    return checks


def evaluate_variant(name: str, cell05_source: str, cell04_path: Path) -> dict:
    ns = load_cell_namespace(cell05_source, cell04_path)
    cmd = audit_commands(ns)
    sched = audit_schedule(ns)
    mem = audit_coach_memory(ns)
    cc = audit_crop_and_ctl(ns)
    fuzz = fuzz_protocol_compliance(ns)
    e2e = e2e_agent_smoke(ns)

    seq_rows = [r for r in sched if r["tool"] == "sequence"]
    total_shifts = sum(r["shift_frames"] for r in sched)
    seq_shifts = sum(r["shift_frames"] for r in seq_rows)
    mean_abs_diff = float(np.mean([abs(r["diff_ms"]) for r in seq_rows])) if seq_rows else 0.0
    max_abs_diff = int(max([abs(r["diff_ms"]) for r in seq_rows], default=0))
    md_parsed = sum(mem["markdown_fields_parsed_of_6"].values())

    return {
        "variant": name,
        "cmd_pass": f"{cmd['passed']}/{cmd['total']}",
        "cmd_passed_n": cmd["passed"],
        "cmd_total_n": cmd["total"],
        "cmd_by_cat": {k: f"{v['pass']}/{v['pass']+v['fail']}" for k, v in cmd["by_cat"].items()},
        "sched_seq_shifts": seq_shifts,
        "sched_total_shifts": total_shifts,
        "sched_seq_mean_abs_diff_ms": round(mean_abs_diff, 1),
        "sched_seq_max_abs_diff_ms": max_abs_diff,
        "learned_latest_retention_pct": round(mem["latest_retained_rate"] * 100.0, 1),
        "learned_first_dropped_turn": mem["first_dropped_turn"],
        "coach_md_fields_of_30": md_parsed,
        "coach_md_detail": mem["markdown_fields_parsed_of_6"],
        "fuzz_240_pass_pct": round(fuzz["pass_rate"] * 100.0, 2),
        "fuzz_refusals": fuzz["refusals"],
        "fuzz_exceptions": fuzz["exceptions"],
        "fuzz_samples": fuzz["samples"],
        "ctl_sandbox": f"{cc['ctl_passed']}/{cc['ctl_total']}",
        "e2e": e2e,
    }


def main() -> None:
    c04 = ROOT / "src" / "kaggle_cells" / "cell_04.py"
    dennis_nb = json.loads((ROOT / "refs" / "dennis_qwen" / "gga-agent-qwen-actor-and-background-coach.ipynb").read_text(encoding="utf-8"))
    v2_nb = json.loads((ROOT / "kaggle" / "_meta_check" / "gga-private-top1-actor-coach.ipynb").read_text(encoding="utf-8"))

    variants = [
        ("dennis_ref", "".join(dennis_nb["cells"][5]["source"])),
        ("v2_baseline", "".join(v2_nb["cells"][5]["source"])),
        ("v3_improved", (ROOT / "src" / "kaggle_cells" / "cell_05.py").read_text(encoding="utf-8")),
    ]
    results = [evaluate_variant(name, src, c04) for name, src in variants]
    out_path = ROOT / "reports" / "validation_v2_vs_v3.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Print comparison table
    hdr = f"{'Metric':34s} | {'dennis_ref':>14s} | {'v2_baseline':>14s} | {'v3_improved':>14s}"
    print(hdr)
    print("-" * len(hdr))
    rows = [
        ("Command audit (pass/50)", lambda r: r["cmd_pass"]),
        ("Fuzz 240 cmds (valid %)", lambda r: f"{r['fuzz_240_pass_pct']:.2f}% ({r['fuzz_refusals']} ref)"),
        ("Seq schedule shifts (frames)", lambda r: str(r["sched_seq_shifts"])),
        ("Seq mean |commit-actual| ms", lambda r: f"{r['sched_seq_mean_abs_diff_ms']:.1f}"),
        ("Seq max |commit-actual| ms", lambda r: str(r["sched_seq_max_abs_diff_ms"])),
        ("LEARNED latest retention (%)", lambda r: f"{r['learned_latest_retention_pct']:.1f}%"),
        ("LEARNED first dropped turn", lambda r: str(r["learned_first_dropped_turn"])),
        ("Coach MD fields parsed (/30)", lambda r: f"{r['coach_md_fields_of_30']}/30"),
        ("Controller sandbox (/7)", lambda r: r["ctl_sandbox"]),
        ("E2E early unstick step", lambda r: str(r["e2e"]["early_unstick_step"])),
        ("E2E MD notes+score OK", lambda r: str(r["e2e"]["md_notes_populated"] and r["e2e"]["md_score_recorded"])),
        ("E2E drag tool / commit>0", lambda r: f"{r['e2e']['drag_tool']} / {r['e2e']['drag_commit_pos']}"),
        ("E2E LEARNED gamma+len OK", lambda r: str(r["e2e"]["learned_has_gamma"] and r["e2e"]["learned_len_le_400"])),
    ]
    for label, fn in rows:
        print(f"{label:34s} | {fn(results[0]):>14s} | {fn(results[1]):>14s} | {fn(results[2]):>14s}")

    # Assert strict improvements on v3
    v3 = results[2]
    assert v3["cmd_passed_n"] == v3["cmd_total_n"], f"v3 command failures: {v3['cmd_by_cat']}"
    assert v3["fuzz_exceptions"] == 0 and v3["fuzz_refusals"] == 0, f"v3 fuzz issues: {v3['fuzz_samples']}"
    assert v3["sched_seq_shifts"] == 0, f"v3 still has sequence shifts: {v3['sched_seq_shifts']}"
    assert v3["learned_latest_retention_pct"] == 100.0
    assert v3["coach_md_fields_of_30"] == 30
    assert all(v for k, v in v3["e2e"].items() if k.endswith("_ok") or k.endswith("_populated") or k.endswith("_recorded") or k.endswith("_pos") or k.endswith("_gamma") or k.endswith("_400"))
    print("\nALL V3 VALIDATION ASSERTIONS PASSED ->", out_path)


if __name__ == "__main__":
    main()
