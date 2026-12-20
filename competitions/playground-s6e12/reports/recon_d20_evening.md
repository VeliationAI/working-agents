# S6E12 evening recon (`2026-12-20 17:53 UTC`)

Canonical CV: `StratifiedKFold(5, shuffle=True, random_state=42)`. Honest OOF anchor: `v20_pure` **`0.838120`**. Live public path: **`0.83936`**, rank **#25 / 2,347**. Public #1: **proofbytrustmebro `0.84242`**. Gap **`0.00306`**. **0 submissions** this pass.

## Leaderboard
- `#1` moved `0.84225` → **`0.84242`**
- Teams `>= 0.84000`: **7**, still with no public S6E12 kernels
- Public notebook ceiling remains **`0.83936`**
- Teams at `0.83937–0.83960` have no public kernels

## Public files vs our live `0.83936`
| File | SHA-256 prefix | vs ours |
|---|---|---|
| ours / mzishran V23 | `203ee8f7` | identical |
| dennis6886 V91 / realvishesh replay | `2c90180e` | Spearman `0.99999936`, mean `|dRank|` `73.8` |
| goodpjw title `0.83936` output | `1fc092f5` | same rank distance as dennis |
| kaliden wide V | `42430947` | Spearman `0.99998153`, mean `|dRank|` `393.4` |

These are the same public residual-fusion family. None scored above `0.83936`.

## New honest OOF vs `v20_pure`
| Member | Solo OOF | Nested vs v20 | Upper-risk gate |
|---|---:|---:|---|
| GIRAFFE v6 MoE | 0.837522 | `-0.000001` (0/5) | no lift |
| k60 manifold LGB / Cat | 0.837198 | `+0.000000` | no lift |
| k60 upper-risk MLP | 0.837172 | `+0.000000` | no lift |
| next2060 GPT-2 | 0.836297 | `+0.000002` (3/5) | `-0.000003` at 50% gate |
| Residual LGBM on v20 init | — | **`0.838093` (`-0.000028`, 1/5)** | — |

GIRAFFE v6 reports `+10e-6` on Davut V10. That gain does not survive on `v20_pure`.

## Decision
Hold `2/5` used. Do not submit. `#1` still needs a new signal that the public 0.84 teams have not published.
