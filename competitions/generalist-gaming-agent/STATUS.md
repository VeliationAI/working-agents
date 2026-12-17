# GGA Private Top-1 Campaign — Status

## Objective
Maximize **private** leaderboard rank (16 hidden games). Public score is a diagnostic only.

## Stack
- Qwen3.8-Flash-Next W4A16 + MTP drafter on SGLang (Pennyroyal)
- Fast actor (no-think) + async thinking coach
- Sample solvers for 4 known games (public diagnostics; `GGA_ENABLE_SAMPLE_SOLVERS=0` for private proxy)
- Upstream baseline: `dennis6886/gga-agent-qwen-actor-and-background-coach` (Apache-2.0 lineage from nihilisticneuralnet / ozertuu)

## Kernel
- https://www.kaggle.com/code/akhilchintu987/gga-private-top1-actor-coach
- Pushed **v1** via `scripts/build_and_push.py`
- **Action required for LB:** open kernel → Save Version / wait for COMPLETE → **Submit to Competition** (rerun ~6h)

## Targets
| Gate | Target | Status |
|---|---|---|
| First submit | On board, server healthy | kernel v1 pushed (QUEUED on RTX Pro 6000); click **Submit to Competition** after COMPLETE |
| Week 2 public | ≥ ~0.38 | pending |
| Mid campaign | Public ≥ ~0.45 + rising solver-off proxy | pending |
| Finals | 2 selected; private-first | pending — deadline Mar 1 2027 |

## Submit ladder
| Ver | Date | Public | Solver-off proxy | Notes | Finalist? |
|---|---|---|---|---|---|
| v1 | 2026-12-16 | pending | pending | Initial fork + ACT_SECONDS=0.0 + LEARNED merge | |

## Ablation log
| Change | Expect | Result |
|---|---|---|
| ACT_SECONDS 0.25 → 0.0 | Faster cadence on live genres | in v1 |
| Append-only LEARNED merge | Less coach amnesia | in v1 |
| `GGA_ENABLE_SAMPLE_SOLVERS` flag | Private proxy mode | local smoke OK |

## Finalist policy
Use `python scripts/finals_select.py --mark vA vB` (max 2). Prefer highest solver-off proxy among healthy runs; never public-only.

## Links
- Competition: https://www.kaggle.com/competitions/generalist-gaming-agent
- Playbook: `TOP1_PLAYBOOK.md`
