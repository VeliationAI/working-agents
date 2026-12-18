# Generalist Gaming Agent (GGA) — EDA & Diagnostic Summary

*Generated: 2026-12-18 | Audited baseline: `pulled_kaggle_v2_cell05` (live submission ref `59993005`, Public LB `0.349`)*

## 1. Competition Format & Split Structure
- **Type**: Live real-time browser-game code competition (kernels-only, internet off, NVIDIA RTX PRO 6000 96 GB).
- **No tabular train/test CSV**: Competition bundle is 774.3 MB across 725 files — 751.3 MB Linux Chromium/Playwright kit, 22.4 MB assets (62 files across 4 sample games), `games.json`, and the `gga` + `kaggle_evaluation` Python harness (`API_VERSION=1.3`).
- **Evaluation**: Unweighted mean of `[0, 1]`-capped normalized best raw score (`(raw - floor) / (ref - floor)` for maximize; `ref / raw` for minimize).
  - **Public LB**: 16 games = **4 published sample games** (25% weight) + **12 hidden games** (75% weight).
  - **Private LB** (decides prizes): **16 hidden games** (sample solvers contribute **0%**).
- **Clock & universal action space** (`gga/protocol.py`, `gga/lockstep.py`):
  - **10 min/game** = `12,000` frames at `20` FPS (`50 ms/frame`), decision grid every `4` frames (`200 ms`, `3,000` grid points).
  - **`11` tools**: `click, move, drag, scroll, press_key, hold_keys, key_down, key_up, wait, sequence, skip`. Limits: `MAX_KEYS=8`, `MAX_STEPS=200`, `MAX_HOLD_MS=10000 ms`, `WATCHDOG_S=10 s`, `115` named keys.
  - Hard startup timeout: **900 s (15 min)**; decision timeout: **90 s** (timeout terminates the game in eval!).

### 4 Published Sample Games (`games.json`)
| Game | Genre | Viewport | Aspect | Metric (ref / floor) | Inputs | Assets | Solver LOC |
|---|---|---|---|---|---:|---:|---:|
| `asteroid_capitalist` | Action | 1600x1000 | 1.60 | dollars (5760 / 0) | Mouse+Keys | 28 | 397 |
| `blarglike` | Adventure | 1600x1000 | 1.60 | score (902 / 1) | Keys | 26 | 369 |
| `cavebots` | Strategy | 1600x900 | 1.78 | survival_seconds (600 / 0) | Mouse+Keys | 3 | 433 |
| `off_line` | Racing | 640x640 | 1.00 | score (781 / 0) | Keys | 5 | 361 |

## 2. Live Public Leaderboard Landscape (`n = 3,055` teams)
- **Our standing**: **`0.349`** — **#1,243 / 3,055** (top `40.69%`, tied with `16` teams at `0.349`, 1 submission).
- **Quantiles**: P10=`0.048`, P25=`0.098`, **Median=`0.326`**, P75=`0.376`, **P90=`0.398`**, **P95=`0.410`**, **P99=`0.435`**, **#1=`0.588`** (`Daniel Franzen`).
- **Gaps**: `+0.049` to Top 10% (`0.398`), `+0.061` to Top 5% (`0.410`), `+0.086` to Top 1% (`0.435`), `+0.239` to #1 (`0.588`).
- **Key structure**: Bimodal distribution — a starter/sample-solver cluster at `0.093` (`n = 131`) and a dense VLM-agent band at `0.365–0.410` (`281` teams `>= 0.40`, only `3` `>= 0.50`).
- **Iteration / variance effect**: Median submission count is `4` overall vs **`40.5`** for Top 50 and **`44.5`** for Top 10. Public notebooks report `0.332–0.409` variance on the same 16-game seed due to live real-time stochasticity.

![Leaderboard Distribution](eda/01_leaderboard_distribution.png)

## 3. Runtime & VRAM Telemetry (RTX PRO 6000)
- **Startup**: `Flash-Next` ready at **`404s`**, serving at **`406s`** vs `900s` hard limit (**`494s` / `55%` headroom**). Largest cost is loading 38 W4A16 shards (`248.8s`) and extracting prebuilt SGLang cache (`87.8s`).
- **VRAM** (`94.17 GB` available): `69.85 GB` base W4A16 + `12.02 GB` target FP8 KV cache (`1.05M` tokens) + `3.79 GB` MTP draft + `1.00 GB` draft KV + `0.95 GB` Mamba SSM + `0.72 GB` CUDA graphs -> **`6.61 GB` free headroom**.
- **Warmup latency**: `1024x640` (667->5 tok) = `208 ms`; `1024x576` (603->5 tok) = `139 ms`; health check = `92 ms`. Because the decision grid is `200 ms`, `ACT_SECONDS=0.0` eliminates artificial padding when replies complete under `150 ms`.

![Runtime and VRAM Profile](eda/02_runtime_and_vram_profile.png)

## 4. High-Severity Harness Bugs Found (Baseline v2 vs `gga.protocol`)
Auditing the baseline v2 `cell_05.py` directly against `gga.protocol.validate()` and `gga.inputs.schedule()` uncovered **6 concrete bugs** that affect **all 16 private hidden games**:

1. **Coach `LEARNED` freeze bug (`cell_05.py:2021`) — CRITICAL**: Our v1/v2 "coach-amnesia fix" appends new clauses and then calls `merged[:JOURNAL_FIELD_MAX]` (`400` chars). In a 40-turn (10-min) episode simulation, **`LEARNED` permanently freezes at turn `8` (2.00 min)** — only **`17.5%`** of latest facts are ever retained! The agent never records mid/late-game discoveries for the remaining ~9 minutes.
2. **Digit hotkeys silently dropped (`cell_05.py:1077-1129`) — HIGH**: `parse_program` splits tokens into `nums` vs `words`, so `tap 1`, `tap 2`, `tap 3 4`, `press 5`, `hold 1 500` have `words=[]` and return **`[]` (`skip`)** — even though `COMMANDS` explicitly instructs the LLM to use `1 2 ...` hotkeys (weapons, towers, cards, upgrades). (`0/8` passed.)
3. **Markdown/case coach headers silently dropped (`cell_05.py:2003`) — HIGH**: `_read_advice` uses `re.match(r'\s*(SCREEN|...)\s*:', line)` (unlike `_FIELD` at line 97). Bold `**SCREEN:**`, `**SCREEN**:`, bulleted `- SCREEN:`, and lowercase `screen:` all parse **`0/6` fields**, silently wiping coach updates while `cell_04.py`'s `'SCREEN' in out.upper()` check passes.
4. **Right-mouse `hold` dropped in `fmt_program` (`cell_05.py:1168`) — MEDIUM**: `fmt_program` only prints `Mouse` for `'left'` and omits `'right'`, corrupting `noop` memory, `log`, and round-trip parsing for `hold rmb ...`.
5. **Protocol/schema & chaining mismatches (`cell_05.py:1252, 1315, 1332, 1372`) — MEDIUM**:
   - `drag` single-tool checks `{'x1','y1','x2','y2'}`, but `gga.protocol` uses `{'x','y','x2','y2'}` -> fails when `use_sequence=False` (returns `skip`).
   - `scroll` in `Compiler.compile` silently drops all other ops in a chain (`click 500 500; scroll ...` -> only `scroll`).
   - `hold` with `>8` keys is **refused** by `gga.protocol` (`MAX_KEYS=8`); `type` with non-ASCII chars (e.g. `é`, `—`) is **refused** by `valid_key()`.
   - `Compiler.sequence` uses sub-frame `20/30/40 ms` durations (at 50 ms/frame), causing `gga.inputs.schedule()` one-frame-rule shifts and severe `committed_ms` undercounting (e.g. `clicks 500 500 40`: reported `1500/2420 ms` vs actual **`3950 ms`**, `+31f` shifts).
   - `UNSTICK` stays dormant until `frozen >= 60` when `self.notes` is still empty (e.g. before first coach reply or after a markdown-dropped reply).
6. **Command audit score**: **`32/50`** passed on baseline v2. Crop (`letterbox_640 -> [64.0, 64.0, 580.0, 580.0]`) and controller sandbox (`7/7`) passed.

![Protocol and Schedule Audit](eda/03_protocol_and_schedule_audit.png)
![Coach Memory and Games](eda/04_coach_memory_and_games.png)

## 5. Also Checked: `dennis` Diff & Upstream Hygiene
- Diffing baseline v2 `cell_04.py` / `cell_05.py` against `refs/dennis_qwen` (fork of `ozertuu/gga-agent-0-429` V21) confirms **only two changes** were made in v1/v2: `ACT_SECONDS: 0.25 -> 0.0` and the head-truncating `LEARNED` merge.
- `scripts/build_and_push.py` referenced `ozertuu/gga-sglang-cache-builder`, which Kaggle now displays as `ozertuu/gga-0-397-sglang-cache-builder` (update metadata slug for cleanliness).
- Kernel `akhilchintu987/gga-private-top1-actor-coach` is `COMPLETE` (last run `2026-12-17 05:45:23 UTC`, 0 differing cells vs local `notebooks/submit_gga.ipynb`). Submission `59993005` (`2026-12-17 04:27:20 UTC`, `scriptVersionId=383957760`) scored **`0.349`**. **5/5 daily submissions remain** today (`2026-12-18`).
