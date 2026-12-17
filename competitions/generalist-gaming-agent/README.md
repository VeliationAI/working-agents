# Generalist Gaming Agent — Private Top-1 Campaign

Kaggle: [generalist-gaming-agent](https://www.kaggle.com/competitions/generalist-gaming-agent)

## Layout
- `STATUS.md` — submit ladder + ablations
- `TOP1_PLAYBOOK.md` — private-first checklist
- `src/agent/` — o1 perception/actions + patches
- `src/kaggle_cells/` — extracted notebook cells (SGLang + QwenAgent)
- `sample_solvers/` — 4 sample-game solvers + dispatch
- `notebooks/submit_gga.ipynb` — competition submit notebook
- `scripts/` — patch, push, private-proxy helpers

## Credits
Forked and adapted from public Apache-2.0 notebooks:
- `dennis6886/gga-agent-qwen-actor-and-background-coach`
- upstream `nihilisticneuralnet/gga-qwenfn-agent`, `ozertuu/gga-agent-0-429`

## Push
```powershell
python competitions/generalist-gaming-agent/scripts/build_and_push.py
```
