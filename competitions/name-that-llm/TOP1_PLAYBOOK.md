# Name That LLM — Private Top-1 Playbook

## Reality
- Public top ~0.84 uses multi-LoRA readers, n-gram/SVC views, ATLAS likelihood, Sinkhorn balancing, typography hard rules.
- TF-IDF alone ~0.30 CV — board entry only.
- Test prompts are **unseen**; groups are sparse (1–3 passages/prompt), not full 18-way panels.

## Validation that tracks LB
- Prefer GroupKFold by `prompt_id`, or sample k=1–2 passages per prompt.
- Best: fresh generations across all 18 models on held-out prompts (host-style).
- Treat public moves <0.015 as noise until a private judge agrees.

## Iteration order
1. Board: TF-IDF/SVC or official starter
2. Public stack parity: fork ~0.72–0.74 notebook with all datasets/models attached
3. Sibling confusion: ATLAS / likelihood on contested GLM–Kimi–GPT triplets
4. Calibration: damped Sinkhorn (avoid aggressive prior force)
5. Hard typography guards last (deterministic)

## Submit hygiene
- Internet **off**
- `submission.parquet` with columns `id`, `model`
- Labels exactly one of the 18 valid model names
- Log every submit in `STATUS.md`
