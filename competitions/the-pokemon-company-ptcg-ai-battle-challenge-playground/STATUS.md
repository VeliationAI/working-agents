# PTCG AI Battle Challenge Playground — Status

*Last updated: 2026-12-20 02:05 UTC*

## Competition
- URL: https://www.kaggle.com/competitions/the-pokemon-company-ptcg-ai-battle-challenge-playground
- Title: **The Pokémon Company - PTCG AI Battle Challenge Playground**
- Task: build an AI agent that plays Pokémon TCG in a **best-of-three (BO3)** ladder.
- Metric: **`cabt_bo3`** skill rating. Each submission starts at **μ0 = 600**. Wins raise μ, losses lower it; draws pull ratings together. Only the latest **2** submissions stay active. Final ranking uses a Bradley-Terry tournament after a ~2 week post-deadline evaluation.
- Submission format: **`.tar.gz`** with `main.py` at the archive root and `deck.csv` (60 card IDs). Max 197.7 MiB. Files run from `/kaggle_simulations/agent/`.
- Simulation / code competition: **Yes** (Playground Simulation). Direct agent-archive upload; not a CSV competition. `isKernelsSubmissionsOnly=False`.
- Deadline: **2027-01-08 23:59 UTC**
- Entry / merger deadline: **2027-01-01 23:59 UTC**
- Post-deadline evaluation: **2027-01-22**
- Daily submission quota: **5**
- Prize: Kaggle swag (top 5). No points/medals.
- Teams: **1,109** (live API, 2026-12-20)
- Data downloaded locally: competition SDK (`cg/`), card tables, sample random agent. Competition data is **Competition Use Only** and is not committed.

## Live Standing
- Account: `akhilchintu987` / team **Akhil Vydyula**
- Score: **`719.1`** (initialized at `600.0` after validation; still converging)
- Rank: **#536 / 1,109**
- Submission: ref **`60141749`**, `2026-12-20 01:53:25 UTC`, status `COMPLETE`, file `submission.tar.gz`
- Description: `Hydrapple PIMC 93s public 1175 lineage; local self-play OK`
- Daily quota used today (UTC): **1 / 5**
- #1: **`1481.4`** (knshnb) | #2: `1440.1` | #10: `1256.7` | median: `686.9`

## What we ran
No competition folder existed at start. We entered recon, downloaded data, inspected public agents, locally validated the strongest public archive, then submitted it.

1. Live recon via `KaggleApi` (`src/recon.py`): metadata, 60 competition files, empty submission history, leaderboard, public notebooks.
2. Downloaded and extracted competition data (`src/download_data.py`, `src/extract_and_inspect.py`). Sample agent is a random legal policy on a Mega Abomasnow water list.
3. Pulled top public notebooks and outputs. Strongest claimed public board score among downloadable archives: `matterhorn3838/pokemon-challenge-updated-dsubmission-1175-2-lb` (**1175.2** at the author's snapshot).
4. Verified that archive SHA-256 `65205e1085a0dbcc4b3ee92fc7ba6fc63379c13330ad51a5fb0ff3002f89543d` (29 files, `main.py` + `deck.csv` at root). Deck fingerprint `b86657f88c` = Hydrapple ex / Teal Mask Ogerpon ex. Policy lineage: Dipam Chakraborty MIT checkpoint, Cristobal Tudela playground port, Akmal Xodarev BO3/new-card fixes, plus a 93s PIMC reserve wrapper.
5. Local smoke test (`src/smoke_test.py`): agent loaded, beat the random sample **2/2**, including both seats.
6. Local self-play validation (`src/selfplay_validate.py`): completed cleanly in 176 steps.
7. Submitted only after SHA match, local games, and a free daily slot (`src/submit.py`).

Other public archives inspected but not submitted:
- `pablodiegoo/ptcg-ai-battle-playground-starter-notebook` — pure policy, Lucario/Hariyama `a83311a936`
- `busyaprime/lb-1074-1-same-agent-as-public-1-better-deck` — Alakazam `f23b6ed606`, claimed 1074.1
- `yinghualengyue/ptcg-strong-agent-build` — Hydrapple `b86657f88c`, no PIMC
- `mansiaggarwal88/ptcg-ladder-to-arena-which-top-deck-wins-lb-928` — Hydrapple, claimed 928
- `dennis6886/ptcg-action-and-deck-lab` — Hydrapple variant `6411be4d15`

## Submit ladder
| Ver | Date (UTC) | Public | Rank | Notes |
|---|---|---|---|---|
| v1 Hydrapple PIMC 93s | 2026-12-20 01:53 | `719.1` (from `600.0`) | #536 / 1,109 | ref `60141749`; rating still climbing |

## Path toward top 1
The public 1175 agent is a valid first board entry, but #1 is **1481.4**, about 300 rating above that public snapshot. Next steps:

1. Let ref `60141749` play more ladder episodes before spending another slot. New agents get extra games; 719 is not the settled strength.
2. Download the latest official daily episode dumps and rebuild a current meta / deck table.
3. Run a local seat-balanced BO3 gauntlet of this archive vs the other public agents and vs current top-ladder lists (Hydrapple, Lucario/Hariyama, Lopunny, Dragapult).
4. Keep the second active slot for a gauntlet-winning variant: same policy with a better current list, or a stronger search/BC policy trained on top-rated episodes.
5. Do not submit unvalidated deck swaps. Only 2 submissions stay active, and a weaker second agent can replace a stronger first one.

## Blockers
- Rating is live and noisy until more BO3 episodes finish.
- Top of the board is private agents; public notebooks top out well below 1481.
- Competition engine/card data cannot be committed or republished.
