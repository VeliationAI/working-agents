# `playground-series-s6e12` — `0.850` Signal Hunt Report (`H1–H7`)

**Run date:** `2026-12-19` (`03:50 UTC`) | **Script:** `src/hunt_085_signals.py` (`439.1s`, RTX 4050 Laptop GPU)  
**Submissions made:** **0** (strictly read-only Kaggle recon)  
**Baseline SOTA:** `Part4_v35` (`data/nb_out_d19/attrition-can-catboost-confirm-a-glm-shift/oof.parquet`) on canonical `StratifiedKFold(5, shuffle=True, random_state=42)` (`699,689 × 29`, `17.792%` Yes):
- Exact ID match: **100%** | Exact fold match: **`1.000000`**
- Raw `Part4_v35` OOF AUC: **`0.837823`** (same on continuous `norm.ppf(p4)` tie-free transform)
- Strictly OOF 5-fold `IsotonicRegression` (`p_iso`): LogLoss = **`0.349162`**, AUC = **`0.837653`** (`-0.000170` purely from cross-fold step-function jitter; global monotone isotonic = `0.837964`). `p_iso` mean = `0.177917`, std = `0.192776`, `logit(p_iso)` std = **`1.7118`**.

---

## 1. Executive Verdict: `0.850` vs `0.84164` (#1)

- **Zero untapped leak or classical EDA signal survives against `Part4_v35`.** Across all **five** empirical hypotheses (`H1–H5` — raw CSV text, `id` micro-structure, GPU exact-Hamming `orig_2026` prototype NN + within-train cross-fold near-dups, anomalies/unseen tokens/digits/surprise, and 22 higher-order 3-way & 4-way residual TEs), **not a single test** passes Bonferroni significance for *positive* residual signal, and **every single feature** yields **`Δ OOF AUC ≤ +0.000004`** when verified against continuous `Part4_v35` (`0.837823`).
- **`0.850` ROC AUC is mathematically unrealistic on these 27 features without an external leak or true generative-model inversion.** The exact Bayes-optimal ceiling of `Bernoulli(p_iso)` is **`0.838014`** (only `+0.000191` above `0.837823`). Reaching **`0.85000` OOF** (`+0.01218`) requires uncovering an **independent** latent logit signal of **`σ = 0.6059`** (additive) / **`0.4535`** (variance-preserving) — equivalent to adding a **brand-new feature as strong as `salary_hike_pct` (`0.624` AUC) or `years_since_promotion` (`0.593` AUC)** completely orthogonal to the 265+ model stack, cutting LogLoss by **`-0.01069`** (`0.3492 → 0.3385`). Even **`0.8500` on public LB** (`≈ 0.8489` OOF) requires **`σ = 0.5749`** (`0.4303` VP, solo AUC **`0.618 / 0.588`**).
- **`0.84164` (#1 LB, `≈ 0.8405` OOF) IS a realistic—though hard—modeling gap, not an obvious leak.** Reaching `0.84050` OOF (`+0.00268` vs `Part4_v35`) requires only **`σ = 0.2633`** additive / **`0.1978`** VP — standalone feature AUC **`0.5554 / 0.5417`** (weaker than `commute_minutes` `0.573` or `work_mode` `0.578`, roughly comparable to `years_at_company` `0.535`), cutting LogLoss by **`-0.00209`**.
- **Important diagnostic artifact discovered in `H4`/`H5`:** `Part4_v35` residuals are *significantly under-dispersed* on `monthly_income` modulo bins (`mod1000` `chi2/dof = 0.796`, `z_chi2 = -4.49`) and show *negative* cross-fold residual TE correlation on `mi_lead3 × role × job_level` (`z_r = -5.96`, `z_chi2 = -2.70`) and `dept × job_role × job_level` (`z_r = -3.23`, `z_chi2 = -2.65`). This is the textbook signature of **slight OOF leave-one-fold-out overfitting / double-counting** of high-cardinality target encodings inside `Part4_v35` (overlapping 4-fold training sets create negative covariance `Cov(r_k, r_j) < 0` across folds). Do **not** subtract `te_oof` to exploit this — it would leak on CV without helping test.

---

## 2. Summary Table (`H1–H7`)

*Note: `H1–H5` residuals `r = y - p_iso` use strictly OOF 5-fold isotonic calibration. Where `z_iso_tie` (`0.837662`) showed a tiny positive jitter Δ, exact verification against continuous `Part4_v35` (`0.837823`, `norm.ppf(p4)`) is also reported.*

| ID | Hypothesis | Key Statistic | p-value / Threshold | Δ OOF AUC vs `Part4_v35` | Verdict |
|---|---|---|---|---:|---|
| **H1** | Raw CSV text / float precision / whitespace | `LF` only, `0` quotes, `0` edge WS, `0` sci-notation; only **2/699,689** train & **3/299,867** test rows have 2 decimals (`salary_hike_pct`, `overtime_hours_per_week`); `.0` flags max `\|z\| = 1.25` | min `p = 0.210` (Bonf `0.0038`) | **`-0.000000`** (`≤ +0.000006` iso-tie noise) | **NOISE** |
| **H2** | `id` order, lags `1..32`, adj match, chunks, `id % k` | Strictly contiguous `0..699688` / `699689..999555` (not interleaved). Max lag `\|z\| = 3.53` (`manager_support_score@8`, `y@8=-0.00075`, `r@8=-0.00051`). Adj exact match `lag1 = 4.2821` vs rand `4.2801` (`z=+0.95`). Chunk ANOVA `B=100..50k` min `p(r)=0.331`. `id % k` min `p(r)=0.307` (`k=1000`). | lag `p=4.2e-4` (Bonf `1.4e-4`, `\|z\|>3.80`); mod `p=0.307` (Bonf `0.0042`) | **`0.000000`** (no usable residual trend) | **NOISE** |
| **H3** | `orig_2026` GPU exact-Hamming NN + within-train cross-fold near-dups | Max exact match `= 17/27` (`mean=10.884`, **`0` rows `≥ 18/27`**, `10` rows `= 17`). Best residual `z`: `y_nn_max` `z_sc = -1.93` (wrong sign!). IDF-weighted soft NN (`raw AUC=0.7349`) `z_sc=+0.26`. Within-train cross-fold max `= 18/27` (`0` rows `≥ 20`), all 4 blocks `corr(nn_y, r) < 0` (`min z=-2.39`). | `p = 0.054` (wrong sign; Bonf `0.0045`) | **`+0.000000`** (`+0.000016` on iso-tie was `β<0` jitter; on `0.837823`: `+0.0000035` at `α=-0.02`, **`-0.0000067`** at `α=+0.01`) | **NOISE** |
| **H4** | Anomalies, unseen tokens, `monthly_income` digits/freq, surprise `S(x)` | Strongest flag: `Remote & commute > 12` (`n=43`, `y=0.2326` vs `p_iso=0.1221`, `z=+2.46`). `any_unseen_orig` (`n=14,574`, `z=+0.92`). `any_tenure_anomaly` (`n=2,962`, `z=+0.19`). `S(x)` `z=+0.73`, `S(x)*logit` `z=-0.82`, `log(P_syn/P_orig)` `z=-0.71`. `mi_mod1000` under-dispersed (`z_chi2=-4.49`). | `p = 0.0137` (Bonf `0.00125`) | **`+0.000004`** max in-sample `α` on `0.837823` (only 43 rows = 0.006% of data) | **NOISE** |
| **H5** | 22 higher-order (3-way & 4-way) discrete residual TEs (`m ∈ {5,20,100}`) | Strongest *positive* TE: `burn × eng × perf (m=5)` `z_r = +2.29`, `z_chi2 = +0.87`. All 22 tuples have `z_chi2 ∈ [-2.70, +1.67]`. Strongest *negative*: `mi_lead3 × role × job_level (m=20)` `z_r = -5.96` (OOF double-counting artifact, see §1). | pos `p = 0.022` (Bonf `7.58e-4`, `\|z\|>3.37`, 66 tests) | **`+0.000001`** (`burn × eng × perf` at `α=0.05` on `0.837823`; drops to `-0.000211` at `α=1.0`) | **NOISE** *(+ diagnostic)* |
| **H6** | Bayes ceiling & latent `σ` math | Exact self-Bayes `E[AUC(Y, p_iso)] = 0.838014` (`MC = 0.838106 ± 0.000477`). | — | `0.8405` needs `σ=0.263/0.198`; `0.8500` needs `σ=0.606/0.454` | **MATH BOUND** |
| **H7** | Fresh Kaggle read-only recon (`03:50 UTC`) | `2,186` teams; `#1 = 0.84164` (`URAD`, 10 subs); **5** teams `≥ 0.84007`; **16** teams `> 0.83918`; us **`#136 / 2,186`** (`0.83907`, top `6.22%`, 15 subs). Thread `769820` still **0 replies**. No `orig_2026` v2 dataset. | — | New `noir1112` OOF bank (`111.6 MB`, `03:12 UTC`) | **RECON** |

---

## 3. Detailed Highlights (`H1–H5`)

- **H1 (Raw CSV):** All 5 two-decimal anomalies across 999,556 rows are rare LLM/synthetic sub-decimal artifacts (~3 ppm):
  - Train: `id=73807` `salary_hike_pct=10.96` (`No`), `id=191038` `overtime_hours_per_week=2.11` (`Yes`).
  - Test: `id=819540` `overtime_hours_per_week=21.19`, `id=862878` `overtime_hours_per_week=4.79`, `id=906513` `salary_hike_pct=10.16`.
  - Every other float column is strictly 1 decimal; `orig_2026` is 100% 1 decimal.
- **H2 (`id` Micro-Structure):** Adjacent exact-match counts across all 27 columns match the random-permutation baseline (`4.2801 ± 1.7219`) within noise for `lag 1..5` (`4.2821, 4.2829, 4.2837, 4.2843, 4.2807`; max `z = +2.01` at lag 4). Adjacent `P(y_i == y_{i+k})` is `0.7072–0.7079` vs expected `0.7075`. No chunk ANOVA (`B = 100..50,000`) or modulus ANOVA (`k = 2..5000`) is significant on `r`.
- **H3 (Prototype Copying):** Full `max_m` distribution (`train` vs `5,000 orig_2026` across 27 cols): `{8: 168, 9: 19672, 10: 229737, 11: 306846, 12: 107425, 13: 27825, 14: 6794, 15: 1074, 16: 138, 17: 10}`. Even in the `max_m == 17` tail (`n = 10`), `corr(y_nn, r) = +0.32` is only `z = +0.91` (`n = 10` is pure small-sample noise), and `>= 16` (`n = 148`) gives `z = +0.52`. Within-train cross-fold search across 4 tight blocks (`burn_eng_mgr_role`, `burn_eng_mgr_wlb_mode_perf`, `mi_age_role`, `mi_burn_eng`) found **0** pairs sharing `≥ 20/27` exact columns (only `2` and `10` rows at `18/27`). **The synthetic generator did NOT copy individual `orig_2026` rows.**
- **H4 (Anomalies & Surprise):** After isotonic calibration, the `log(P_syn / P_orig)` correlation that looked like `z = +6.65` under Platt scaling in `forensic_0841.md` **completely vanishes to `z = -0.71` (`p = 0.478`)**. `S(x)` unigram NLL deciles span `y = 0.1146` (d0) to `0.3264` (d9), yet `Part4_v35` tracks all 10 deciles cleanly (residuals all within `|z| ≤ 2.28`, `d9` `z = +0.06`). Note `wm_Remote_comm_gt12` (`n = 43`, `y = 0.2326` vs `p_iso = 0.1221`, `z = +2.46`) matches the intuition that `commute > 12` marks an `Onsite`-like regime despite `Remote` label, but `43` rows is worth at most `+0.000004` AUC.
- **H5 (3-Way & 4-Way Residual TEs):** Top positive `z_r` tuples (none passing Bonferroni `p < 7.58e-4`): `burn × eng × perf (m=5, z=+2.29)`, `burn × eng × ysp (m=5, z=+1.52)`, `burn × eng × hike (m=5, z=+1.48)`, `burn × eng × ai_risk (m=5, z=+1.26)`. None of the four 4-way integer-binned survey/role tuples showed positive residual signal (`z_r ∈ [-2.62, -0.09]`).

---

## 4. Exact Math Table (`H6`): `0.8378 → 0.84164 → 0.8500`

Given `z_iso = logit(p_iso)` (`std = 1.7118`, irreducible logistic noise `π/√3 = 1.8138`, variance `π²/3 = 3.2899`), exact self-Bayes AUC of `Y ~ Bernoulli(p_iso)` is **`0.838014`** (`Part4_v35` rank against `p_iso` weights = **`0.837984`**).

We solve for the required **independent** hidden logit `eps ~ N(0, σ²)` (with intercept shift `c(σ)` preserving the exact `17.792%` base rate, on 300k paired draws shifted to align `σ=0` with full `0.838014`) under two parameterizations:
1. **Additive (prompt spec):** `logit(p_true) = z_iso + eps - c(σ)` *(note: adding independent `eps` slightly attenuates the marginal `AUC(p_iso)` from `0.8380` down to `0.8279` at `0.8500`)*.
2. **Variance-preserving (exact marginalization):** `logit(p_true) = a(σ)·z_iso + eps - c(σ)` with `a(σ) = √(1 + 3σ²/π²)`, keeping marginal `E[AUC(Y, p_iso)]` pinned at **`0.8376`**.

| Target Bayes AUC | Meaning | `σ` (Add) | Solo AUC of `eps` (Add) | `σ` (VP) | Solo AUC of `eps` (VP) | `σ² / (π²/3)` (Add / VP) | `Δ LogLoss` vs `0.34916` | Closest Known EDA Feature Equivalent |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| `0.83850` | Just above self-Bayes | `0.1115` | `0.5237` | `0.0845` | `0.5181` | `0.38% / 0.22%` | `-0.00034` | `age` (`0.525`) |
| **`0.84000`** | Clean `0.840` OOF (`~0.8411` LB) | **`0.2341`** | **`0.5494`** | **`0.1761`** | **`0.5372`** | `1.67% / 0.94%` | `-0.00165` | `years_at_company` (`0.535`) |
| **`0.84050`** | **`#1` LB `0.84164` (`-0.0011` offset)** | **`0.2633`** | **`0.5554`** | **`0.1978`** | **`0.5417`** | `2.11% / 1.19%` | `-0.00209` | Between `years_at_co` & `commute` |
| **`0.84164`** | `#1` score directly on OOF scale | **`0.3207`** | **`0.5672`** | **`0.2406`** | **`0.5505`** | `3.13% / 1.76%` | `-0.00310` | `commute_minutes` (`0.573`) |
| `0.84500` | Midpoint | `0.4530` | `0.5939` | `0.3394` | `0.5705` | `6.24% / 3.50%` | `-0.00611` | `work_mode` (`0.578`) / `ysp` (`0.589`) |
| **`0.84890`** | **`0.8500` LB (`-0.0011` offset)** | **`0.5749`** | **`0.6178`** | **`0.4303`** | **`0.5884`** | `10.05% / 5.63%` | `-0.00967` | `years_since_promo` → `hike` |
| **`0.85000`** | **`0.8500` directly on OOF scale** | **`0.6059`** | **`0.6238`** | **`0.4535`** | **`0.5928`** | `11.16% / 6.25%` | `-0.01069` | **`salary_hike_pct` (`0.623`) / `perf` (`0.624`)** |

---

## 5. Fresh Kaggle Read-Only Recon (`H7`, `2026-12-19 03:50 UTC`)

- **Total teams:** `2,186` (+8 since `23:58 UTC`) | **Teams `≥ 0.84000`:** `5` | **Teams `> 0.83918`:** `16` (+1) | **Teams `> 0.83907`:** `130` (+3).
- **Our live rank:** **`#136 / 2,186`** (top `6.22%`), **`0.83907`** (`15` submissions).
- **Discussion `769820` ("How did everyone suddenly get 0.84+ scores"):** Still **0 replies**.

### Top 15 Leaderboard
| Rank | Team | Public LB | Subs |
|---:|---|---:|---:|
| 1 | URAD | **0.84164** | 10 |
| 2 | proofbytrustmebro | **0.84085** | 57 |
| 3 | Anes Meftah | **0.84066** | 24 |
| 4 | Alexander Erlykov | **0.84036** | 10 |
| 5 | Forever21 | **0.84007** | 5 |
| 6 | NUDTDMNYN | 0.83958 | 38 |
| 7 | Kirill Belitskiy | 0.83942 | 35 |
| 8 | yihao zhu | 0.83937 | 5 |
| 9 | Tidii | 0.83931 | 44 |
| 10 | Altan Sener | **0.83928** | 63 |
| 11 | Alexander Biller | 0.83925 | 53 |
| 12 | Mitul | 0.83925 | 14 |
| 13 | Dmitry Larko | 0.83924 | 33 |
| 14 | VELVRIN | 0.83923 | 50 |
| 15 | Tuan Anh | 0.83919 | 27 |

### Notable Kernels & Datasets
- **Top public kernels (`scoreDescending`):** Public ceiling remains **`0.83918`** (`goodpjw2008` Part 4, `mikeyu2026` quadratic affine blend, `mzishran` rounding-robust blend), followed by `denpugovkin`'s two `0.83915` OOF-backed notebooks (`one-gentf-update`, `catboost-confirm-glm`). No `0.840+` public kernel exists.
- **Newest public kernels (`dateRun`):** `jakiduy/s6e12-36-5-quit-on-overtime-5-model-stack` (`12-19 00:05`), `jinusun/s6e12-generative-tf-oof-stack-lb-0-83876` (`12-18 19:40`, 33 votes), `asteriospanoras/s6e12-why-is-everyone-stuck-at-0-838` (`12-18 18:30`, 12 votes).
- **Newest datasets:**
  - **`noir1112/s6e12-attrition-oof-and-test-prediction-bank`** (`111.6 MB`, updated `2026-12-19 03:12 UTC`, **brand new** — worth auditing for canonical seed-42 OOFs).
  - `dariushafshar/s6e12-oof-super-bank` (`1,694.5 MB`, `12-17 16:36 UTC`, 393 models, one split).
  - `devoprsrdp/beamora-and-multiverse-attrition-2026` (`0.5 MB`, `12-16 16:12 UTC`).
  - **No `orig_2026` v2 dataset** exists (`uditjain13/employee-attrition-and-hr-analytics-2026` remains unchanged).

---

## 6. Ranked Next Action Plan

Because `H1–H5` yielded **no** exploitable leak/tabular-TE signal (`Δ AUC ≤ +0.000004`), and `asteriospanoras_stuck` (§7–8) confirmed that **generative transformers (`GenTF`)** are the single model family adding the cleanest orthogonal signal on top of GBDTs/linear/standard NNs (while residual-boosting and 2-way/3-way TE are exhausted), the only principled path toward `0.8395–0.841+` LB is **inverting the synthetic deep-learning generator's joint distribution**:

1. **Audit & test `noir1112` + updated `Super-Bank` (393 models) strictly on canonical 5-fold seed-42** *(~15 min CPU, 0 subs)*:
   - Filter out any 10-fold / alternate-split columns (per discussion `767798` / `769787`). Verify whether any new `GenTF` or non-tree member pushes `Part4_v35` (`0.837823`) past `0.83790+` OOF.
   - *(Skip adding `H1–H5` features to `Part4_v35` — none passes Bonferroni, and subtracting negative `mi_lead3` residual TE would overfit OOF.)*

2. **Train a Transductive Multi-Order Causal/Masked Generative Transformer (`GenTF`)** *(highest-ROI original model — RTX 4050 6 GB VRAM)*:
   - **Why it beats GBDTs on S6E12:** Playground synthetic datasets are sampled from a deep generative model (often a fine-tuned LLM / tabular autoregressive network). `orig_2026` has a **different column order** from `train.csv` (`age, gender, marital_status, ...` vs `age, job_level, monthly_income, ...`), and H1/H4 show `Part4_v35` already over-fits `mi_lead3` while missing smooth token-level joint log-likelihood ratios across all 27 fields.
   - **Digit-level / factorized tokenization (`~40–44` tokens/row, `vocab ≈ 600–800` instead of `6,000+`):**
     - Split all 11 one-decimal floats into `(int_part, dec_part)` tokens (22 tokens).
     - Split `monthly_income` into 5 positional decimal digits `(d10k, d1k, d100, d10, d1)` — directly mirrors LLM subword/digit tokenization and removes sparse-vocab overfitting seen in H4/H5!
     - Keep remaining 15 discrete/categorical columns as exact column-scoped tokens.
   - **Two-stage transductive objective:**
     - *Stage A (unsupervised pretraining, `999,556` `train+test` rows + `5,000` `orig_2026` without `attrition`):* Masked Language Modeling (BERT/RoBERTa-style, 20–30% dynamic span/field masking) or **Any-Order Autoregressive (XLNet/GPT with random column permutations)** — learns `P(x)` over all 1M rows with zero label leakage.
     - *Stage B (5-fold class-conditional fine-tuning):* Append `<CLS_YES>` / `<CLS_NO>` prefix token (and also test `orig_2026` as auxiliary labeled weight `w=1..5` inside each fold). Score via exact Bayes log-likelihood ratio averaged across `K = 4–8` fixed permutations (`orig_2026` order, `train.csv` order, high-MI-first, high-MI-last, + 4 random):
       \[
       s(x) = \frac{1}{K} \sum_{k=1}^{K} \Big[\log P_{\pi_k}(x \mid y=1) - \log P_{\pi_k}(x \mid y=0)\Big]
       \]
     - *Bonus probe:* Compare `orig_2026` column order vs `train.csv` column order validation NLL on `P(x)` — whichever order has **sharply lower perplexity** directly reveals the synthetic generator's true autoregressive order!
   - **Exact RTX 4050 (6 GB VRAM, `bf16` autocast, PyTorch 2.6 `SDPA`) budget:**
     - `GenTF-Small` (`d=192, L=4, H=6`, `~1.8M` params, `seq_len=44`, `bs=2048`): `~45s/epoch` (`~4.4e14` FLOPs/epoch at ~25% MFU).
       - Stage A (15 epochs × 1M rows): **~11 min**
       - Stage B (5 folds × 8 epochs × 560k rows): **~18 min**
       - Multi-order LLR inference (`K=4`): **~3 min** → **~32 min total per full 5-fold OOF!**
     - `GenTF-Base` (`d=256, L=6, H=8`, `~4.8M` params, `seq_len=44`, `bs=1024`): `~2.2 min/epoch`.
       - Stage A (20 epochs): **~44 min** | Stage B (5 folds × 10 epochs): **~65 min** → **~1.9 hours per full 5-fold OOF** (matches `asteriospanoras_stuck`'s `2.4h GPU` benchmark!).

3. **Investigate the exact `#1` (`0.84164`) hypothesis — fine-tuned pretrained LLM / generator inversion:**
   - Remember `masayakawamata`'s `120h GPU` GPT-2 member from S6E11 and `URAD` (`0.84164` in just **10 subs**), `Forever21` (`0.84007` in **5 subs**), `Alexander Erlykov` (`0.84036` in **10 subs**). Very low submission counts (`5–10`) confirm this is **not** LB probing — it is a genuine OOF breakthrough (`+0.002–0.003` OOF).
   - Once `GenTF-Small/Base` verifies whether **generator column-order perplexity** differs sharply (or if a masked/causal tabular transformer improves over `0.837823`), scaling up a **pretrained small causal LM** (`Qwen2.5-0.5B` / `Llama-3.2-1B` / `GPT-2` LoRA on serialized CSV rows, scoring `log P(row | Yes) - log P(row | No)`) or running **10-order `GenTF` bagging** on Kaggle T4/P100/H100 (or RTX 4050 with 4-bit QLoRA) is the exact candidate for the remaining `+0.002–0.003` gap.

4. **Revise the submission gate from `0.850` to a realistic CV-driven threshold:**
   - Hold the **0-submission freeze** until we either beat `Part4_v35` (`0.837823` OOF) by a verified **`≥ +0.00020`** (`0.83802+` OOF, positive on all 5 folds) or confirm an external/LLM breakthrough. Keep `0.850` flagged as mathematically infeasible under current data (`+0.0122` OOF = a missing `salary_hike_pct`-strength orthogonal feature).
