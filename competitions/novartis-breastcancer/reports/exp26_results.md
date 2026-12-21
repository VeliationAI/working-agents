# Exp 26: Leak-free checks of the Sub 7 trajectory features

Date: 2026-12-20

The five Exp 22 trajectory features were selected on the full training set. This experiment re-tests them on seeds that were not used for that selection, and with nested feature retention that never sees the outer validation labels.

Model: V5 trial-safe AFT-Logistic (`a=0.6`, 143 columns). Preprocessing is fit on the training portion of each fold.

## Multi-seed 5-fold AFT

| Seed | Baseline bag | +5 trajectory bag | Change | +2 high-coverage bag | Change |
|---:|---:|---:|---:|---:|---:|
| 7 | 0.6579 | 0.6612 | +0.0033 | 0.6582 | +0.0003 |
| 99 | 0.6582 | 0.6612 | +0.0030 | 0.6586 | +0.0004 |
| 2026 | 0.6588 | 0.6627 | +0.0038 | 0.6595 | +0.0007 |

The five-feature gain holds on every unused seed. The two high-coverage features alone (pulse pressure mean, late QS1 score 1) give a much smaller lift.

## Nested 5-fold, seed 2026

Each outer training fold kept a trajectory feature only when it improved inner 3-fold concordance on that training fold.

| Variant | Outer C-index |
|---|---:|
| Baseline | 0.6588 |
| Nested retention | 0.6605 |
| Fixed five features | 0.6627 |

Nested retention still beat the baseline. The fixed five-feature set remained stronger on this outer split. Inner 3-fold estimates were noisy: fold 5 kept only late QS1 score 1.

Features kept by fold:

1. RR delta, pulse pressure, late QS1, HR delta
2. RR delta, pulse pressure, HR delta
3. all five
4. RR delta, pulse pressure
5. late QS1

## Unused V4 columns

Adding pre-specified unused V4 columns on top of the five trajectory features did not help on seed 2026:

- `v4_liver_x_young`: -0.0002
- `v4_log_dfi`: +0.0000
- `v4_pm_nclass`: -0.0001
- `v4_ecg_qtcf_mean_dd`: -0.0001
- all four: -0.0006

## Verdict

Keep Sub 7 as the strongest local candidate. The trajectory gain is not an artifact of the original selection seed. Nested selection is more conservative and still positive, but it does not beat using the five features together.
