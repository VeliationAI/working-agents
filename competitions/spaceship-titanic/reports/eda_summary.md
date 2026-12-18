# EDA Summary — `spaceship-titanic`

## Dataset & Target
- **Shapes:** train `8,693 × 14`, test `4,277 × 13`.
- **Target balance:** `4,378` Transported (`50.36%`) vs `4,315` Not Transported (`49.64%`) — virtually 50/50.
- **Missingness:** uniform ~`1.9%–2.5%` across all 12 feature columns in both train and test (MCAR-like). No severe train/test shift: Age mean `28.83` vs `28.66`, TotalSpend mean `1440.9` vs `1417.7`, CryoSleep rate `0.349` vs `0.361`.
- **Group overlap (train ∩ test):** `0` shared `GGGG` groups (train & test were split by `PassengerId` group!).

## Exact Deterministic Domain Rules (Verified on Combined Non-Null Rows, n=12,970)
1. **`CryoSleep == True` → all 5 spends = 0:** `0` violations out of `4,581` rows (**100.00% exact**).
2. **`TotalSpend > 0` → `CryoSleep == False`:** **100.00%** exact (`7,339` rows).
3. **`Age <= 12` → all 5 spends = 0:** `0` violations out of `1,157` children (**100.00% exact**).
4. **`Age <= 12` → `VIP == False`:** `0` violations out of `1,157` (**100.00% exact**).
5. **`HomePlanet == Earth` → `VIP == False`:** `0` violations (**100.00% exact**).
6. **`Deck ∈ {A, B, C, T}` → `HomePlanet == Europa`:** `A/B/C` = `{'Europa': 2551}`, `T` = `{'Europa': 10}` (**100.00% exact**).
7. **`Deck == G` → `HomePlanet == Earth`:** `{'Earth': 3700}` (**100.00% exact**).
8. **`Deck == D` → never `Earth`** (only Mars/Europa).

## Within-Group & Surname Deterministic Consistency (Multi-Member Non-Null)
| Key → Target | Consistency | Multi-member count |
|---|---:|---:|
| `Group` → `HomePlanet` | **100.00%** | 2,076 |
| `Group` → `Surname` | **82.33%** | 2,071 |
| `Group` → `Destination` | **48.46%** | 2,076 |
| `Group` → `Deck` | **67.46%** | 2,068 |
| `Group` → `Side` | **100.00%** | 2,068 |
| `Group` → `Cabin` | **67.46%** | 2,068 |
| `Group` → `CryoSleep` | **40.67%** | 2,073 |
| `Surname` → `HomePlanet` | **100.00%** | 2,185 |

## Critical Bugs Found in Prior `src/features.py`
1. **`Cabin` filled with `"Unknown/-1/Unknown"` *before* `_impute`:** because `"Unknown"` and `-1` are non-null, `dropna(subset=[col])` skipped every missing `Deck`, `Side`, and `CabinNum` — so **zero** cabins were ever imputed from `Group` despite `Group → Side` being **100.00%** exact and `Group → Deck` being **67.46%** exact!
2. **`CryoSleep` imputed from `Group` *before* enforcing `TotalSpend > 0 → False`:** positive spenders with missing `CryoSleep` in a CryoSleep group were wrongly imputed as `CryoSleep=True`!
3. **Missing `Age <= 12 → spend=0` and `VIP=False` rules**, plus `Deck → HomePlanet` (`A/B/C/T→Europa`, `G→Earth`) and `Surname → HomePlanet` (`100.00%` exact) were not used.
4. **Awake adults with `TotalSpend == 0` vs `CryoSleep == True`:** CryoSleep has `0.818` transport rate vs awake adult zero-spend `0.529` vs awake adult spender `0.299` — so hard-forcing every zero-spend `NaN` to `CryoSleep=True` (without checking `Age<=12`) is risky; for `Age<=12` and `TotalSpend==0`, leave `CryoSleep` as `Unknown`/NaN or model-imputed rather than blindly `True`!

## Amenity Polarity & Spatial Signal
- **Opposite-sign amenities (huge nonlinear signal):** `FoodCourt` & `ShoppingMall` spend *increase* survival/transport probability, while `RoomService`, `Spa`, & `VRDeck` spend strongly *decrease* it.
  - `LuxurySpend = RoomService + Spa + VRDeck` vs `BasicSpend = FoodCourt + ShoppingMall`, `log1p` diffs, and `LuxuryRatio` capture this cleanly.
- **`CabinNum` exhibits strong periodic/regional waves** (0–300, 300–600, 600–1200, 1200–1500, 1500+); linear/polynomial & local `CabinNum` features (and `Group`/`Surname` relative `CabinNum`) are valuable.
- **`Side` (`S` vs `P`):** Starboard (`S`) has consistently higher transported rate (~`+10pp`) across nearly every deck.

## Modeling Plan (`src/train_eda_v2.py`)
- Apply the **exact iterative deterministic imputation** pipeline first (fixing all 4 bugs above), keeping `NaN`s (or `Unknown`) where no deterministic rule applies (e.g., `CryoSleep` for `Age<=12` zero-spenders, or unresolved `Age`/`CabinNum`).
- Engineer clean `Deck/Num/Side`, `CabinNum` region & `Deck`-normalized position, `CabinNum` nearest-neighbor / interpolation within `Group`, `LuxurySpend` vs `BasicSpend` log-ratios, `ZeroSpendCount`, `NonZeroSpendCount`, `SpendEntropy`, `GroupSize`, `FamilySize`, `Solo`, `Group` & `Family` spend/age/cryo aggregations, and `PassengerId` `Group` numeric index (note: `GGGG` is strongly correlated with `CabinNum` — check `GroupInt` correlation and use `GroupInt` / `CabinNum - expected`!).
- Evaluate with **both** `StratifiedKFold` (direct comparison to prior `0.81617` msblend 3-seed / `0.81916` fast CatBoost) and `StratifiedGroupKFold` (grouped by `Group` — matches the actual train/test split since train∩test share `0` groups!).
- Note: Use **CatBoost `task_type=CPU`** + LightGBM + XGBoost + regularized LogisticRegression (on one-hot + scaled splines/interactions), repeated 3–5 seeds × 5 folds, thread-capped to 4.

## Generated Plots
- `C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\spaceship-titanic\reports\eda\01_target_missing_group_rules.png`
- `C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\spaceship-titanic\reports\eda\02_cabin_cryo_regimes.png`
- `C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\spaceship-titanic\reports\eda\03_spending_distributions.png`
