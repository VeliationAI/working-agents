# S6E12 FE, augmentation, and residual EDA (`2026-12-20`)

Live public score: **`0.83925`**. Honest OOF anchor: `v20_pure` **`0.838120`**.
#1 remains **`0.84203`**. This run does not close that gap by itself.

## Residual EDA on `v20_pure`
`v20_pure` OOF is on the logit scale (`min -9.94`, `max 5.48`). Residuals use fold-wise isotonic calibration. Top leftover signals:

| Feature | Residual signal |
|---|---:|
| `engagement_score` | `+0.28686` |
| `burnout_score` | `-0.27636` |
| `manager_support_score` | `+0.20467` |
| `work_life_balance_score` | `+0.17018` |
| `performance_rating` | `+0.14470` |
| `overtime_hours_per_week` | `-0.13478` |
| `salary_hike_pct` | `+0.10900` |
| `commute_minutes` | `-0.08171` |
| `perceived_ai_job_risk` | `-0.07210` |
| `last_review_score` | `+0.06008` |

Plot: `reports/fe_aug_eda/01_v20_residual_burnout.png`.

## Feature engineering and orig_2026 augmentation
| Experiment | OOF AUC | Nested vs v20 | Delta | Weight | Folds won |
|---|---:|---:|---:|---:|---:|
| `raw_no_aug` | `0.836007` | `0.837897` | `-0.000224` | `0.044` | `1/5` |
| `raw_orig_w1` | `0.835999` | `0.837862` | `-0.000259` | `0.052` | `0/5` |
| `raw_orig_w3` | `0.835922` | `0.837897` | `-0.000223` | `0.044` | `0/5` |
| `fe_orig_w1` | `0.835902` | `0.837758` | `-0.000363` | `0.064` | `3/5` |
| `fe_orig_w3` | `0.835855` | `0.837920` | `-0.000200` | `0.084` | `3/5` |

Best nested candidate: `fe_orig_w3` at `0.837920`.
Mapped public estimate: `0.83902`.
Submit gate passed: **`False`**.

Plot: `reports/fe_aug_eda/02_fe_aug_oof.png`.
