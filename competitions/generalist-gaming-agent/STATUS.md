# GGA Private Top-1 Campaign — Status

*Last updated: 2026-12-20*

## Objective
Maximize **private** leaderboard rank (16 hidden games; deadline **2027-03-01 23:59 UTC**, merger **2027-02-22**). Public score is a diagnostic only (4 sample + 12 hidden = 16 games; sample solvers add **0%** to private).

## Live Standing (2026-12-20)
- **Rank**: **#971 / 3,143**
- **Best Public LB**: **`0.369`** (v3, submitted `2026-12-18 19:29:04 UTC`)
- **#1**: `0.588` (Daniel Franzen) | **#10**: `0.468`
- **Best public notebook**: `ozertuu/gga-agent-0-429` titled `0.429+`
- **Daily submission quota**: unused on `2026-12-20` UTC as of this update (fork never reached a submittable `COMPLETE`)

## Stack
- Qwen3.8-Flash-Next W4A16 (69.85 GB) + INT4 MTP drafter (3.79 GB) on SGLang (Pennyroyal v2.5.3), FP8 KV cache (1.05M tokens, 12.02 GB target + 1.00 GB draft), 6.61 GB VRAM headroom on RTX PRO 6000 (94.17 GB avail)
- Startup telemetry (v2 commit log): ready at **404 s**, serving at **406 s** vs 900 s hard limit (**494 s / 55% headroom**). Warmup latency: `1024x640` = 208 ms, `1024x576` = 139 ms (decision grid = 200 ms).
- Fast actor (no-think) + stateful async thinking coach (`CoachConvo`) + closed-loop pixel controller (`Controller`)
- Sample solvers for 4 known games (public diagnostics; `GGA_ENABLE_SAMPLE_SOLVERS=0` for private proxy)
- Upstream baseline: `dennis6886/gga-agent-qwen-actor-and-background-coach` (Apache-2.0 lineage from `ozertuu/gga-agent-0-429` V21 / `nihilisticneuralnet`)

## Kernel
- https://www.kaggle.com/code/akhilchintu987/gga-private-top1-actor-coach
- **v2** (`2026-12-17 05:45:23 UTC`): **COMPLETE** (418 s, `model=ready`, placeholder `submission.parquet` sha256 `5f52384572ba...`). Confirmed **0 differing cells** vs the local pre-v3 `submit_gga.ipynb` (same code as submission `59993005`, `0.349`). Not re-submitted because EDA exposed the `LEARNED[:400]` freeze bug and 5 protocol/parser bugs.
- **v3** (`2026-12-18`): submitted as ref `60076293`, public **`0.369`**. Kernel `akhilchintu987/gga-private-top1-actor-coach` is `COMPLETE`.
- **0.429 fork** `akhilchintu987/gga-0429-turn-mode-fork`:
  - Live metadata still requests `enable_gpu=true` and `machine_shape=NvidiaRtxPro6000`.
  - **v1 ERROR** after queue: SGLang setup asserted `torch.cuda.is_available()` → `CUDA unavailable`. Failure message from the API was empty. No `submission.parquet` scoring run was submitted.
  - **v2 ERROR** on an identical re-push retry: same `CUDA unavailable` assert (~53 s). v1 extracted the prebuilt SGLang cache; v2 installed Pennyroyal from wheels. Both died before model serve.
  - Background poller for v1 exited 1 on a transient `SSLError` to `api.kaggle.com` while the kernel was still `QUEUED`; later status checks showed the kernel had moved to `ERROR`.

## EDA & Diagnostic Summary (2026-12-18)
Full report: `reports/eda_summary.md` | Plots: `reports/eda/01_leaderboard_distribution.png` .. `04_coach_memory_and_games.png` | Script: `src/run_eda.py`

1. **Coach `LEARNED` freeze bug (CRITICAL, v2 regression)**: `merged[:400]` truncated from the *tail* instead of the *head*, permanently freezing `LEARNED` at turn **8 (2.00 min)** in a 40-turn (10-min) simulation — only **17.5%** of latest facts retained.
2. **Digit hotkeys dropped (HIGH)**: `parse_program` split `nums` vs `words`, so `tap 1`, `tap 2`, `tap 3 4`, `press 5`, `hold 1 500` returned `[]` (`skip`) (`0/8` passed).
3. **Markdown/case coach headers dropped (HIGH)**: `_read_advice` only matched plain uppercase `SCREEN:`, parsing `0/6` fields on `**SCREEN:**`, `**SCREEN**:`, `- SCREEN:`, and lowercase `screen:` (`6/30` total).
4. **Right-mouse `hold` lost in `fmt_program` (MEDIUM)**: `hold rmb ...` omitted `rmb` on formatting, breaking `noop` memory and round-trip parsing (`0/3` passed).
5. **Protocol/schema & scheduling mismatches (MEDIUM)**: `drag` single-tool checked `x1,y1` instead of `x,y` (dropped to `skip` in fallback); `scroll` in a chain clobbered all other ops (`0/2`); `>8` keys (`MAX_KEYS=8`) and non-ASCII `type` chars were refused by `gga.protocol.validate()` (29/240 fuzzed commands refused); sub-frame `20/30/40 ms` sequence durations caused **73 one-frame-rule shift frames** and **255.0 ms mean / 1,530 ms max** `committed_ms` error at FPS=20.
6. **Early-freeze `UNSTICK` dormant**: With empty `self.notes` (before first coach reply), `UNSTICK` stayed off until `frozen >= 60`.
7. **LB variance**: Top 50 median submission count is **40.5** (vs 4.0 overall); public runs show `0.332–0.409` spread on the 16-game set.

## Paired Local Validation (`src/eval_harness.py` vs real `gga.protocol` & `gga.inputs`)
Saved artifact: `reports/validation_v2_vs_v3.json`

| Metric | `dennis_ref` | `v2_baseline` | `v3_improved` |
|---|---:|---:|---:|
| Command audit (pass/50) | 32/50 | 32/50 | **50/50** |
| Fuzz 240 cmds (valid %) | 87.92% (29 ref) | 87.92% (29 ref) | **100.00% (0 ref)** |
| Seq schedule shifts (frames) | 73 | 73 | **0** |
| Seq mean `\|commit-actual\|` (ms) | 255.0 | 255.0 | **0.0** |
| Seq max `\|commit-actual\|` (ms) | 1,530 | 1,530 | **0** |
| `LEARNED` latest retention (40 turns) | 100.0% (overwrites) | 17.5% (frozen @ t=8) | **100.0% (ring buffer)** |
| Coach markdown/case fields (/30) | 6/30 | 6/30 | **30/30** |
| Controller sandbox (/7) | 7/7 | 7/7 | **7/7** |
| E2E early unstick step (empty notes) | None (>20) | None (>20) | **13** |
| E2E markdown notes + score parsed | False | False | **True** |
| E2E `drag` tool / `commit > 0` | `sequence` / True | `sequence` / True | **`drag` / True** |

Smoke checks also passing: `scripts/latency_stability_check.py`, `scripts/private_proxy_smoke.py`, and AST validation of all 22/22 code cells in `notebooks/submit_gga.ipynb`.

## Targets
| Gate | Target | Status |
|---|---|---|
| First submit | On board, server healthy | **Done** — ref `59993005`, Public **`0.349`** (#1,243 / 3,055) |
| Week 2 public | ≥ ~0.38 | **v3 scored `0.369`**; 0.429 fork v1/v2 **ERROR** (`CUDA unavailable`), not submitted |
| Mid campaign | Public ≥ ~0.45 + rising solver-off proxy | pending |
| Finals | 2 selected; private-first | pending — deadline Mar 1 2027 |

## Submit ladder
| Ver | Date | Public | Solver-off proxy | Notes | Finalist? |
|---|---|---|---|---|---|
| v1/v2 | 2026-12-17 | `0.349` | — | ref=`59993005` (`scriptVersionId=383957760`); had `LEARNED[:400]` freeze + protocol bugs | |
| v3 | 2026-12-18 | `0.369` | 50/50 harness | Protocol/parser/memory/schedule fixes | |
| 0.429 fork | 2026-12-20 | not submitted | — | `akhilchintu987/gga-0429-turn-mode-fork` v1 and v2 both **ERROR**: `CUDA unavailable` during SGLang GPU check. Best public remains `0.369`. | |

## Ablation log
| Change | Expect | Result |
|---|---|---|
| `ACT_SECONDS` 0.25 → 0.0 | Faster cadence when reply < 150 ms | in v1/v2 (`0.349`); kept in v3 |
| Append-only `LEARNED` (`[:400]` head-cut) | Less coach amnesia | **Bug found in EDA**: froze at turn 8 (17.5% latest kept) |
| `GGA_ENABLE_SAMPLE_SOLVERS` flag | Private proxy mode | local smoke OK |
| v3 tail-clause `LEARNED` ring buffer | Keep newest + prior facts within 400 chars | **17.5% → 100.0%** latest retained |
| v3 markdown/case coach header parser | Stop dropping bold/bullet coach updates | **6/30 → 30/30** parsed |
| v3 digit hotkeys + RMB `fmt` + `drag`/`scroll` + `MAX_KEYS=8` + ASCII `type` | Eliminate silent drops & protocol refusals | **32/50 → 50/50** cmd; **87.92% → 100.00%** fuzz (29 → 0 refusals) |
| v3 50 ms frame-aligned `sequence` + `drag` commit | Eliminate one-frame-rule shifts | **73 → 0** shifts; **255 → 0 ms** mean error |
| v3 early-freeze `UNSTICK` when `notes` empty | Escape opening menus before first coach reply | Fires at step **13** (vs 60+) |

## Next Steps
1. **Blocker:** do not submit `gga-0429-turn-mode-fork` v1/v2. Both commits ended `ERROR` with `CUDA unavailable` even though metadata requests RTX Pro 6000. A code change is not clearly safe until a session actually sees the GPU.
2. After a future commit prints `GPU: NVIDIA RTX PRO 6000 ...` and reaches `COMPLETE`, submit `submission.parquet` only if no fork submission already exists.
3. Compare any new public score against `0.369` and the notebook's claimed `0.429`. Public variance is about `0.03–0.05`.
4. Keep the better of v3 and a successful 0.429 fork, then iterate turn-mode / controller changes one at a time.

## Finalist policy
Use `python scripts/finals_select.py --mark vA vB` (max 2). Prefer highest solver-off proxy among healthy runs; never public-only.

## Links
- Competition: https://www.kaggle.com/competitions/generalist-gaming-agent
- Playbook: `TOP1_PLAYBOOK.md`
- EDA report: `reports/eda_summary.md`
