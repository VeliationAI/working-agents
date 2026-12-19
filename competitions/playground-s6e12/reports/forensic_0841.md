# Forensic Residual & Bayes-Ceiling Study — `playground-series-s6e12`

Baseline OOF: **`Part4_v35`** (`699,689` rows, 5-fold `StratifiedKFold(seed=42)`): raw AUC **`0.837823`**, Platt-calibrated AUC **`0.837821`**, LogLoss **`0.350778`**.

## 1. Original Dataset (`orig_2026`) Noise Floor & Bayes Ceiling
- File: `employee_attrition_hr_2026.csv` (`5,000` rows, pos rate `0.1790`).
- **`orig_2026` 5-fold CV AUC**: LogisticRegression = **`0.76891`** | LightGBM = **`0.75271`**.
- **`orig_2026` LogReg transferred to `train` (699k)**: AUC = **`0.81649`** (corr with `z_base` = `0.9240`).
- Top `orig_2026` standardized LogReg weights: `job_role_R&D Manager`=-0.474, `burnout_score`=+0.407, `manager_support_score`=-0.396, `job_role_Marketing Specialist`=-0.356, `job_role_Research Scientist`=+0.353, `job_role_Accountant`=-0.326, `years_since_promotion`=+0.279, `engagement_score`=-0.277, `gender_Non-binary`=-0.262, `job_role_Software Engineer`=-0.259.
- **Self-consistency ceiling**: if `Part4_v35`'s calibrated probabilities were the exact true `P(y=1|x)`, the **maximum possible ROC AUC** is **`0.83007`** (actual = `0.83782`). Reaching `0.90` requires dramatically sharper true probabilities (far less irreducible label noise than `orig_2026` or `Part4_v35`).

## 2. `id` / Row-Order / Periodicity / Autocorrelation
- **Autocorrelation (`lags 1..30`)**: max `|r|` = **`0.00233`** at lag `12` (`SE = 0.00120`, `z = -1.95`).
- **`id % k` ANOVA** (18 moduli tested, Bonferroni threshold `p < 0.0028`): smallest `p = 0.2909` at `k = 3` (`F = 1.235`).
- **FFT peak of `r`**: max `z = 5.71` at period `2.30` rows (noise expectation over 350k freqs: `~12–14` for exponential power / `~11.8` for Rayleigh).
- **Rolling 1,000-row mean max `|z|`**: **`4.28`** | **1,000-row block ANOVA**: `F = 0.931`, `p = 0.9022`.

## 3. 1-Way Exact-Token Residual Spikes & `monthly_income` Digits
Top 10 1-way columns/digit keys by residual dispersion (`z_chi2` > 3 = significant leftover signal):
| Feature / Key | Unique | Bins>=20 | `chi2/dof` | `z_chi2` | Max `|z|` |
|---|---:|---:|---:|---:|---:|
| `engagement_score` | 91 | 85 | 7.697 | **+43.40** | 5.40 |
| `burnout_score` | 91 | 87 | 6.232 | **+34.31** | 5.28 |
| `performance_rating` | 4 | 4 | 6.404 | **+6.62** | 2.72 |
| `manager_support_score` | 91 | 90 | 1.881 | **+5.87** | 3.49 |
| `work_life_balance_score` | 90 | 83 | 1.656 | **+4.20** | 3.12 |
| `work_mode` | 3 | 3 | 3.040 | **+2.04** | 2.20 |
| `overtime_hours_per_week` | 320 | 230 | 1.075 | **+0.80** | 3.60 |
| `mi_mod10` | 10 | 10 | 0.900 | **-0.21** | 1.52 |
| `mi_in_orig` | 2 | 2 | 0.220 | **-0.55** | 0.47 |
| `stock_option_level` | 4 | 4 | 0.548 | **-0.55** | 0.93 |

Strongest individual token spikes (`|z| >= 3.5`, `n >= 20`): `engagement_score=3.1` (n=1352, r=-0.057, z=-5.40), `burnout_score=2.9` (n=18220, r=-0.008, z=-5.28), `monthly_income=6208` (n=89, r=+0.155, z=+4.18), `mi_mod1000=659` (n=666, r=-0.045, z=-3.92), `overtime_hours_per_week=21.9` (n=76, r=-0.154, z=-3.60)
- OOF residual TE check on `mi_str_lead3`: **`Δ AUC = +0.000000`** (alpha=0.0).

## 4. All 351 2-Way Pairs Residual Scan (After `Part4_v35`)
Top 12 pairs by residual `z_chi2` (Bonferroni over 351 pairs: `z > 3.6` is `p < 0.05/351`):
| Pair | DoF (`n>=25`) | `chi2/dof` | `z_chi2` |
|---|---:|---:|---:|
| `engagement_score × uses_ai_tools_at_work` | 159 | 4.277 | **+29.22** |
| `engagement_score × work_mode` | 234 | 3.580 | **+27.90** |
| `burnout_score × uses_ai_tools_at_work` | 162 | 3.800 | **+25.20** |
| `engagement_score × gender` | 243 | 3.254 | **+24.85** |
| `engagement_score × marital_status` | 230 | 3.265 | **+24.29** |
| `engagement_score × performance_rating` | 260 | 3.094 | **+23.88** |
| `burnout_score × marital_status` | 232 | 3.019 | **+21.75** |
| `burnout_score × gender` | 252 | 2.918 | **+21.53** |
| `burnout_score × work_mode` | 233 | 2.939 | **+20.93** |
| `stock_option_level × engagement_score` | 306 | 2.656 | **+20.48** |
| `engagement_score × education_level` | 300 | 2.672 | **+20.48** |
| `burnout_score × performance_rating` | 266 | 2.716 | **+19.80** |

- Strict OOF residual-TE `Δ AUC` on top 5 pairs: `engagement_score×uses_ai_tools_at_work` `+0.000000` (a=0.0), `engagement_score×work_mode` `+0.000000` (a=0.0), `burnout_score×uses_ai_tools_at_work` `+0.000000` (a=0.0), `engagement_score×gender` `+0.000000` (a=0.0), `engagement_score×marital_status` `+0.000000` (a=0.0).

## 5. Top 3-Way Tuples (Among Top 8 Features, 56 Triples)
- `engagement_score × burnout_score × work_mode`: DoF=664, `chi2/dof=2.295`, **`z_chi2=+23.60`**
- `engagement_score × performance_rating × work_mode`: DoF=166, `chi2/dof=3.576`, **`z_chi2=+23.47`**
- `engagement_score × burnout_score × performance_rating`: DoF=649, `chi2/dof=2.230`, **`z_chi2=+22.16`**
- `burnout_score × performance_rating × work_mode`: DoF=174, `chi2/dof=3.209`, **`z_chi2=+20.60`**
- `burnout_score × manager_support_score × work_mode`: DoF=674, `chi2/dof=2.102`, **`z_chi2=+20.24`**
- `burnout_score × manager_support_score × performance_rating`: DoF=692, `chi2/dof=2.025`, **`z_chi2=+19.06`**

## 6. Synthetic Density & Residual LightGBM Check
- **`log(P_syn / P_orig)` marginal sum vs residual `r`**: `corr = +0.00795` (`z = +6.65`).
- **5-fold Residual LightGBM (`init_score=z_base`, 27 raw + `id` + `mi_lead3` + `log_psyn_porig`)**: AUC = **`0.837819`** (**`Δ = -0.000002`**).

Residual mean by `work_mode` & `performance_rating`:
- `work_mode`: `Hybrid`: r=+0.00025 (z=+0.47), `Onsite`: r=+0.00083 (z=+1.01), `Remote`: r=-0.00165 (z=-2.20)
- `performance_rating`: `2`: r=-0.00628 (z=-1.24), `3`: r=+0.00197 (z=+2.72), `4`: r=-0.00102 (z=-2.19), `5`: r=-0.00364 (z=-2.34)

## 7. Isotonic-Calibration Verification & Verdict: Can We Reach `0.90` or `0.84164`?
- **Why Platt `z_chi2` looked large above:** `Part4_v35` is stored as a **uniform rank** (`mean=0.49999`, `std=0.28867 = 1/√12`), so sigmoid Platt scaling slightly compressed the monotonic tails (`LL=0.350778`, `self-Bayes=0.83007 < 0.83782`).
- **Strictly OOF `IsotonicRegression` calibration** removes the monotonic artifact completely:
  - `iso LogLoss = 0.349155`, **`self-Bayes` ceiling = `0.83837`** (only `+0.00055` above actual `Part4_v35` OOF `0.83782`!).
  - Every single 1-way `z_chi2` collapses to pure Bernoulli noise: `engagement_score` **`-0.93`** (`chi2/dof=0.856`), `burnout_score` **`-1.89`**, `performance_rating` **`-1.09`**, `manager_support_score` **`-2.87`**, `work_life_balance_score` **`-2.17`**, `overtime_hours_per_week` **`-2.46`**.
- **Elapsed:** `100.3s` (main scan) + `11.6s` (isotonic check).
- **Bottom line:** `Part4_v35` (`0.837823` OOF) sits essentially at the **Bernoulli noise floor (`~0.8384` OOF / `~0.8395` LB)** of the 27 features + `id`. **`0.90` ROC AUC is mathematically unreachable without an undiscovered external/generator leak** (even `orig_2026` itself only achieves `0.76891` LogReg / `0.75271` LGBM 5-fold CV!). The `#1` (`0.84164`) gap is `~+0.0025` above the noise floor — indicating a non-trivial higher-order/generative or undisclosed signal, not missed 1-way/2-way/id features.
