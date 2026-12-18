# EDA Summary — `titanic` (Honest, Competition Data Only)

## Dataset & Target
- **Shapes:** train `891 × 12`, test `418 × 11`. Very small dataset — high risk of overfitting to CV/threshold/blend weights!
- **Target balance:** `342` survived (`38.38%`) vs `549` died (`61.62%`). Gender baseline accuracy = `0.78676`.
- **Train vs test shift:** minor — female share `0.352` vs `0.364`, Pclass 3 share `0.551` vs `0.522`, mean Age `29.70` vs `30.27`, mean Fare `32.20` vs `35.63`.
- **Missingness (train vs test):** `Cabin` `77.1%` vs `78.2%`, `Age` `19.9%` vs `20.6%`, `Embarked` `0.22%` vs `0.0%`, `Fare` `0.0%` vs `0.24%` (1 test row).

## Key Survival Signals
- **Role × Pclass (dominant hierarchy):**
  - `Female`: Pclass 1 = `0.968`, Pclass 2 = `0.921`, Pclass 3 = `0.500` (the uncertain core!).
  - `Boy (Master)`: Pclass 1 = `1.000`, Pclass 2 = `1.000`, Pclass 3 = `0.393` (100% survival in Pclass 1–2!).
  - `Adult Male`: Pclass 1 = `0.353`, Pclass 2 = `0.081`, Pclass 3 = `0.113`.
- **Title:** separates `Master` (boys) and `Mr` (adult men) cleanly even when `Age` is missing (`~20%` of rows).
- **Cabin missingness & Deck:** `HasCabin == 1` survival = `0.667` vs `HasCabin == 0` = `0.300` (`+0.367`). Decks `B, D, E` exceed `0.73`.
- **Ticket group vs FamilySize:** `TicketGroupSize != FamilySize` for **`284`** passengers out of `1309` (`21.7%`) because shared tickets include friends/servants/nannies, and some families split tickets.
  - Therefore `FarePerPerson = Fare / TicketGroupSize` is far more accurate than `Fare / FamilySize` (which was used in prior `train_v3.py`!).
- **Group size non-linearity:** solo (`1`) and large groups (`5+`) suffer sharp survival drops; small groups (`2–4`) peak near `0.58–0.72`.

## Woman-Child-Group (WCG) Structure (Honest Train-Only)
- **Train ∩ Test overlap:** `115` shared `Ticket`s covering `152` test rows (`36.4%`); `144` shared `Surname`s covering `188` test rows (`45.0%`).
- **Within-ticket homogeneity (women & boys, `n >= 2` in train):** **`96.88%`** of multi-WC-member tickets (`64` tickets) either *all survived* or *all died*! This explains why Deotte-style WCG dominates pure tabular ML on Titanic.
- **CV caveat:** Because `36.4%` of test passengers share a ticket with train passengers, `StratifiedGroupKFold` (grouped by ticket) slightly *underestimates* WCG performance on the actual test set, while standard `StratifiedKFold` can slightly *overestimate* ML models that overfit ticket/fare. We report **both** repeated `10×5-fold StratifiedKFold` and `StratifiedGroupKFold(5)`!

## Modeling Plan (`src/train_eda_v2.py`)
1. Fix `FarePerPerson = Fare / TicketGroupSize` (plus keep `Fare / FamilySize` and `LogFarePerPerson`).
2. Group-based `Age` imputation (`Title × Pclass` median fitted strictly inside train fold).
3. Clean WCG (Woman-Child-Group) group ID (`Surname` + `Pclass` + `Ticket[:-1]` + `Fare` + `Embarked` + exact shared `Ticket` for non-family companions) — compute WCG group survival rates **strictly from training folds only** (with LOO inside train).
4. Heavily regularized ensemble (`LogReg`, `SVC(RBF)`, `CatBoost(CPU)`, `LightGBM`, `RandomForest`, `ExtraTrees`) evaluated with **repeated 10×5-fold StratifiedKFold** AND `StratifiedGroupKFold(5)`.
5. Compare pure ML ensemble vs pure WCG vs honest Deotte-style WCG+ML hybrid (using ML only for uncertain Pclass 3 women/boys without homogeneous WCG evidence, with fixed conservative threshold — no greedy simplex search on 891 rows!).
6. Compare directly to prior best local CV (`0.84736` WCG LOO / `0.84848` p23+boyfam / `0.85297` ensemble OOF) and prior best public LB (`0.81339`).

## Generated Plots
- `C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\titanic\reports\eda\01_target_missing_title.png`
- `C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\titanic\reports\eda\02_role_pclass_groups_age.png`
- `C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\titanic\reports\eda\03_cabin_deck_fare_per_person.png`
