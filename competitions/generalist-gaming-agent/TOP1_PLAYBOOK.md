# Private-first Top-1 Playbook

## Rules that matter
1. Private LB decides prizes (16 hidden games). Sample solvers add **0** to private.
2. One change per submit. Score takes ~6 hours.
3. RTX Pro 6000 only on competition submits. Weekly free T4s: harness unit tests only.
4. Startup ≤15 min. Decision ≤90 s. Prefer `sequence` + `skip` so inputs keep running.

## Every submit checklist
- [ ] Attach: competition data, `dfranzen/pennyroyal-v253`, Flash-Next W4A16, MTP drafter, `ozertuu/gga-sglang-cache-builder`
- [ ] Internet **off**, GPU RTX Pro 6000
- [ ] Last cell starts `GGAInferenceServer` unconditionally
- [ ] Log version + hypothesis in `STATUS.md` **before** push
- [ ] After score: fill Public + notes; update finalist candidates

## Private proxy (solver-off)
```bash
# On Kaggle or local with competition dataset:
GGA_ENABLE_SAMPLE_SOLVERS=0 GGA_HEADLESS=1 python -m gga.game --game off_line --agent /kaggle/working/agent.py --minutes 2
# Repeat for asteroid_capitalist, blarglike, cavebots
```
Track mean progress qualitatively (telemetry / survival / levels). Rising solver-off proxy > rising public alone.

## Latency budget
- Actor: ≤56 tokens, thinking off, JPEG q≈90, prefer 1 frame (+diff only when stalled)
- Coach: background only; never block `step`
- Keep system prompt fixed (prefix cache)

## Coach memory
- Append verified LEARNED facts; do not overwrite the whole line each coach call
- Ignore coach ACT when looping / score-flat / refused alternating actions

## Finals (before Mar 1 2027)
Pick **two** submissions with best private-robust evidence:
1. Highest solver-off sample mean among healthy runs
2. Best public among runs that also pass solver-off smoke
Never select by public score alone.
