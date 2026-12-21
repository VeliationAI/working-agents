# Exp 23–25: Trajectory Features in the Full Sub 5 Ensemble

Date: 2026-12-20

## Question

Exp 22 found five features that improved a single AFT model on 10×5-fold CV. This experiment checks whether those features still help inside the full Sub 5 two-head ensemble, which is the strongest local ensemble from the previous round. It also checks leave-one-subgroup-out transfer and a TabICL blend.

The five features are:

- `e22_ecg_rr_delta_late_bsl`
- `e22_vs_pp_mean`
- `e22_qs_score1_late`
- `e22_ecg_hr_delta_late_bsl`
- `e22_ecg_qtcf_delta_late_bsl`

They were added to the trial-safe, registry, tree, and compact feature views. The ensemble weights, models, and blend stayed the same as Sub 5.

## Repeated CV, 4×5 folds

| Variant | Added features | Registry head (S2) | Trial head (S1) |
|---|---|---:|---:|
| `base` | none, Sub 5 | 0.6651 | 0.6584 |
| **`greedy`** | **all 5, standard V5 scaling** | **0.6677** | **0.6606** |
| `greedy_obs` | all 5, low-coverage ECG deltas scaled by observed-only std | 0.6670 | 0.6601 |
| `hc` | pulse pressure mean + late QS1 score 1 | 0.6665 | 0.6596 |
| `ecg2_obs` | ECG RR + HR deltas, observed-only std | 0.6659 | 0.6597 |

Subgroup results for the selected `greedy` variant, registry head: `rct` 0.6643 → 0.6679, `complete` 0.6745 → 0.6785, `nsai` 0.6472 → 0.6522, `young_premeno` 0.6210 → 0.6250. Fulvestrant was 0.6578 → 0.6575 on the registry head and 0.6570 → 0.6591 on the trial head.

Nearly every ensemble component improved. The only component that declined was `dthaz_cb_t`, from 0.6473 to 0.6467.

## Sub 5 notebook fold scheme, 5×6 folds

| Head | Sub 5 baseline | Sub 5 + 5 trajectory features | Change |
|---|---:|---:|---:|
| Registry head (S2) | 0.6641 | 0.6664 | +0.0023 |
| Trial head (S1) | 0.6574 | 0.6600 | +0.0025 |

## Leave-one-subgroup-out

| Head | Variant | NSAI→Fulv | Post→PreMeno | Old→Young | Incomp→Complete | Mean |
|---|---|---:|---:|---:|---:|---:|
| Registry | base | 0.6699 | 0.5585 | 0.6154 | 0.6684 | 0.6280 |
| Registry | greedy | 0.6675 | 0.5662 | 0.6208 | 0.6703 | **0.6312** |
| Registry | greedy_obs | 0.6669 | 0.5635 | 0.6188 | 0.6703 | 0.6299 |
| Trial | base | 0.6606 | 0.5729 | 0.6164 | 0.6564 | 0.6266 |
| Trial | greedy | 0.6630 | 0.5767 | 0.6194 | 0.6601 | **0.6298** |
| Trial | greedy_obs | 0.6631 | 0.5750 | 0.6180 | 0.6596 | 0.6289 |

The registry-head `NSAI→Fulv` split declined by 0.0024. The other three registry splits and all four trial splits improved.

## Scaling of low-coverage ECG deltas

The three ECG deltas are observed for only 14–19% of training patients. Scaling them by the standard deviation of observed values, as suggested in Exp 22, reduced the gain on both repeated CV and leave-one-subgroup-out validation. Standard V5 scaling was therefore kept. Hidden trial coverage of these ECG deltas is unknown, so this remains a transfer risk.

## TabICL

A TabICL classifier on four censoring-aware progression horizons scored 0.6326 on one 5-fold pass. Its Spearman correlation with the Sub 5 registry head was 0.871. Adding it at weights from 3% to 20% lowered both heads, for example the registry head fell from 0.6651 to 0.6648 at 3% and to 0.6637 at 10%. It was not included.

## Candidate

`notebooks/sub7_nb/novartis_sub7.ipynb` is a standalone offline copy of the Sub 5 ensemble with the five features. On the 920-row synthetic stress test and the 6-row placeholder test, its predictions matched the experiment code exactly. It has not been submitted to the competition.

## Caveat

The five features were selected on the same training patients in Exp 22, so the local gain can be optimistic. Public notebooks also report cases where a local registry CV gain did not carry over to the public leaderboard. The trial cohort has no local labels.
