# EDA Summary — `nlp-getting-started` (Disaster Tweets)

## Dataset & Target
- **Shapes:** train `7,613 × 5`, test `3,263 × 4`.
- **Target balance:** `3,271` disaster (`42.97%`) vs `4,342` non-disaster (`57.03%`). Moderate imbalance (F1 metric favors slight threshold tuning below/near 0.5).
- **Missingness (train vs test):** `keyword` `0.80%` vs `0.80%`; `location` `33.27%` vs `33.86%`; `text` `0.00%` vs `0.00%`. Very little train/test shift.

## Duplicates, Conflicting Labels & Train∩Test Overlap
- **Exact raw text duplicates (train):** `179` rows across `69` unique texts.
  - **Conflicting labels (exact):** `18` unique texts (`55` rows) have *both* `0` and `1` labels in `train.csv`!
- **Normalized text duplicates (URL-stripped, lowercased, HTML-unescaped):** `964` rows across `300` unique texts.
  - **Conflicting labels (normalized):** `66` unique texts (`237` rows).
- **Train ∩ Test overlap (honest check — no test-label leak):**
  - Exact raw text overlap: `68` unique texts covering `78` test rows (`2.39%`).
  - Normalized text overlap: `267` unique texts covering `400` test rows (`12.26%`).
- **Implication for CV:** Standard `StratifiedKFold` splits duplicate tweets across train/val folds, slightly inflating CV vs unseen tweets. We report *both* `StratifiedKFold(5, seed=42)` (aligned with saved DistilBERT OOF for direct comparison/blending) and `StratifiedGroupKFold(5)` grouped by `text_norm`. Inside training folds, conflicting-label duplicates should be cleaned via majority vote / soft down-weighting (strictly inside `tr`, never touching `va`).

## Top Conflicting Exact Tweets (train)
| n | pos | text (truncated) |
|---:|---:|---|
| 6 | 2 | `The Prophet (peace be upon him) said 'Save yourself from Hellfire even if it is by gi` |
| 6 | 2 | `He came to a land which was engulfed in tribal war and turned it into a land of peace` |
| 4 | 2 | `that horrible sinking feeling when youÛªve been at home on your phone for a while an` |
| 4 | 3 | `.POTUS #StrategicPatience is a strategy for #Genocide; refugees; IDP Internally displ` |
| 4 | 2 | `To fight bioterrorism sir.` |
| 3 | 1 | `#Allah describes piling up #wealth thinking it would last #forever as the description` |
| 3 | 2 | `#foodscare #offers2go #NestleIndia slips into loss after #Magginoodle #ban unsafe and` |
| 3 | 1 | `Who is bringing the tornadoes and floods. Who is bringing the climate change. God is ` |

## Keyword & Location
- **Keywords:** `221` unique in train, `221` in test (`221` shared — 100% overlap!). Extremely strong signal: target rate spans `0.00` to `1.00` (std `0.271`).
  - Highest: `debris` (1.00), `derailment` (1.00), `wreckage` (1.00), `outbreak` (0.97)
  - Lowest: `blazing` (0.03), `ruin` (0.03), `body bags` (0.02), `aftershock` (0.00)
- **Locations:** very noisy/high-cardinality (`3,341` unique in train, `1,602` in test). Better used as normalized country/city tokens or `has_location` flag + smoothed OOF target encoding rather than raw one-hot.

## Text & Structural Signals
- **URL presence:** `0.547` disaster rate when URL present vs `0.302` absent (**`+0.245`** — news links strongly indicate real disasters!).
- **Digits presence:** `0.524` vs `0.292` (`+0.232` — casualty counts, magnitudes, times).
- **Mention (`@user`) presence:** `0.332` vs `0.465` (`-0.133` — conversational replies skew non-disaster).
- **Hashtag (`#tag`) presence:** `0.492` vs `0.411` (`+0.081`).
- **Length:** mean char len disaster `108.1` vs non-disaster `95.7` (test mean `102.1`).
- **Modeling takeaway:** The prior `clean.py` stripped URLs, mentions, digits, caps, and punctuation without retaining structural metadata features, and used `class_weight="balanced"` (distorting calibration). Adding URL/mention/hashtag/digit/punct/length/caps features, OOF-regularized `keyword` target encoding, HTML-unescaping + keeping dual text views (cleaned + token-preserving with `URLTOK`/`USERTOK`), fitting TF-IDF strictly inside CV folds, adding calibrated linear models (LogReg, Calibrated LinearSVC, Ridge, ComplementNB) + LightGBM on dense+SVD+TE features, cleaning conflicting-label duplicates inside train folds, and blending cleanly with the saved DistilBERT OOF + OOF-tuned F1 threshold is directly motivated by these findings.

## Generated Plots
- `C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\nlp-getting-started\reports\eda\01_overview_missing_duplicates.png`
- `C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\nlp-getting-started\reports\eda\02_keyword_target_rates.png`
- `C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\nlp-getting-started\reports\eda\03_text_structure_signals.png`
