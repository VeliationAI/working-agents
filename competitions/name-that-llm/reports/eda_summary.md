# EDA Summary — Name That LLM

## 1. Dataset Shape, Integrity & Competition Format
- **Train (`data/train.csv`)**: **2,699 rows × 4 columns** (`id`, `prompt_id`, `text`, `model`).
- **Visible Test (`data/test.csv`)**: **3 rows × 2 columns** (`id`, `text` — **no `prompt_id`**). Code competition; hidden rerun test has ~4,000 passages.
- **Submission format**: `submission.parquet` with columns `id`, `model` (exact 18 valid model strings).
- **Missing / empty / duplicate checks**: 0 nulls, 0 empty/whitespace-only texts, 0 duplicate IDs, **0** duplicate exact texts, **0** duplicate normalized texts, **0** duplicate `(prompt_id, model)` pairs, **0** exact overlap between train and visible test.
- **Formatting cleanliness**: Passages are single-paragraph prose (not chat markdown). Non-zero rows out of 2,699:
  - Newlines `\n`: **0**, double spaces: **0**, tabs: **0**, leading/trailing whitespace: **0/0**.
  - Bold `**`: **0**, any `*`: **15**, backticks: **0**, code fences: **0**, LaTeX `$`: **1**, headers `#`: **0**, bullets: **0**, emojis: **1**, true refusal phrases: **0** (10 regex hits for `"I cannot"` are all literary/mathematical prose, e.g., Gödel's theorem `"I cannot be proved here."`).

## 2. Class Balance & Prompt Grouping (Crucial for CV & Balanced Accuracy)
- **Nearly exact uniform panel**: 150 unique `prompt_id` values × 18 models = 2,700 cells, minus **1 missing cell**: `p002` / `claude-fable-5` (so 17 models have **150** rows and 1 model has **149** rows).
- **Family counts**: GPT = 750 (5 models), Claude = 749 (5 models; `claude-fable-5` has 149), Gemini = 600 (4), GLM = 300 (2), Qwen = 150 (1), Kimi = 150 (1).
- **CV implication**: Because every prompt appears 17–18 times and test prompts are **unseen**, random StratifiedKFold leaks topic/prompt! We MUST use **`GroupKFold` / `StratifiedGroupKFold` grouped by `prompt_id`**.
- **Prompt recoverability**: Within-prompt TF-IDF cosine similarity median = **0.209** (p10 = 0.104) vs cross-prompt median = **0.007** (p99 = 0.062); separation **AUC = 0.9971**.
- **Length variance**: Passages are length-matched to ~40–250 words independently across prompts and models (`R² = 0.050` by `prompt_id`, `R² = 0.010` by `model`), so raw passage length is a mild cue (e.g. `gemini-3.8-flash` median 84 words vs `claude-opus-5` 118 words), whereas **average word length** (`gemini-3.7-flash` 5.92 vs `claude-opus-5` 5.01) and **sentence rhythm** (`gemini-3.1-pro` 20.3 vs `claude-opus-4-6` 27.5 words/sentence) are much stronger signals.

## 3. Length, Sentence Rhythm & Typography by Model
| Model | Family | Words (med) | IQR | Curly ’% | Straight '% | Em —% | Spaced —% | En –% | Semi ;% | Colon :% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `gpt-5.5` | GPT | 104 | 62–160 | 42.0 | 11.3 | 13.3 | 0.0 | 0.0 | 60.7 | 65.3 |
| `gpt-5.6-luna` | GPT | 104 | 62–158 | 51.3 | 0.7 | 36.7 | 0.0 | 1.3 | 42.7 | 70.7 |
| `gpt-5.6-sol` | GPT | 113 | 64–162 | 52.7 | 0.0 | 27.3 | 0.0 | 1.3 | 62.0 | 64.0 |
| `gpt-5.6-terra` | GPT | 100 | 68–146 | 46.7 | 5.3 | 22.7 | 0.0 | 1.3 | 52.0 | 73.3 |
| `gpt-6-astra` | GPT | 106 | 67–156 | 44.0 | 8.7 | 8.7 | 0.0 | 0.0 | 52.7 | 65.3 |
| `claude-fable-5` | Claude | 102 | 64–148 | 0.0 | 59.7 | 83.2 | 0.0 | 0.0 | 33.6 | 59.1 |
| `claude-opus-4-6` | Claude | 98 | 62–154 | 0.0 | 57.3 | 75.3 | 26.7 | 0.0 | 15.3 | 42.0 |
| `claude-opus-4-8` | Claude | 110 | 75–181 | 0.0 | 60.0 | 62.7 | 0.0 | 0.0 | 24.0 | 49.3 |
| `claude-opus-5` | Claude | 118 | 70–172 | 0.0 | 63.3 | 81.3 | 25.3 | 1.3 | 54.0 | 69.3 |
| `claude-sonnet-5` | Claude | 102 | 64–172 | 0.0 | 72.7 | 73.3 | 0.0 | 0.0 | 23.3 | 50.7 |
| `gemini-3.1-pro-preview` | Gemini | 104 | 70–163 | 6.0 | 10.7 | 0.0 | 0.0 | 0.0 | 19.3 | 16.7 |
| `gemini-3.6-flash` | Gemini | 96 | 70–144 | 19.3 | 21.3 | 0.0 | 0.0 | 0.0 | 22.7 | 20.0 |
| `gemini-3.7-flash` | Gemini | 102 | 66–166 | 30.7 | 14.0 | 0.7 | 0.0 | 0.0 | 23.3 | 22.7 |
| `gemini-3.8-flash` | Gemini | 84 | 55–132 | 24.7 | 11.3 | 0.0 | 0.0 | 0.0 | 28.0 | 18.0 |
| `glm-5.3` | GLM | 97 | 65–148 | 0.0 | 58.0 | 82.0 | 3.3 | 0.0 | 34.0 | 62.0 |
| `glm-5.3-flash` | GLM | 114 | 72–172 | 0.0 | 67.3 | 79.3 | 2.0 | 0.7 | 48.0 | 65.3 |
| `kimi-k3` | Kimi | 90 | 65–148 | 32.0 | 23.3 | 52.0 | 0.0 | 1.3 | 61.3 | 77.3 |
| `qwen3.8-max` | Qwen | 98 | 59–147 | 28.7 | 12.0 | 3.3 | 0.0 | 0.0 | 39.3 | 47.3 |

## 4. Typography & Unicode Invariants (Hard Signal Audit)
The single strongest classical signal is **punctuation/Unicode normalization** — note that default `TfidfVectorizer` (`lowercase=True`, `token_pattern=r"(?u)\b\w\w+\b"`) **strips all punctuation and single characters**, completely discarding it!

### Top Non-ASCII Characters in Train
- `U+2014` EM DASH: **1,835**
- `U+2019` RIGHT SINGLE QUOTATION MARK: **840**
- `U+201C` LEFT DOUBLE QUOTATION MARK: **125**
- `U+201D` RIGHT DOUBLE QUOTATION MARK: **125**
- `U+00F6` LATIN SMALL LETTER O WITH DIAERESIS: **67**
- `U+00E9` LATIN SMALL LETTER E WITH ACUTE: **30**
- `U+00E0` LATIN SMALL LETTER A WITH GRAVE: **28**
- `U+00E7` LATIN SMALL LETTER C WITH CEDILLA: **21**
- `U+2013` EN DASH: **18**
- `U+2212` MINUS SIGN: **12**
- `U+0151` LATIN SMALL LETTER O WITH DOUBLE ACUTE: **10**
- `U+00B2` SUPERSCRIPT TWO: **7**

### Zero-Count Models on Train (features with ≥15 positive rows)
- **Curly ’** (`567` / 2,699 rows): 0 occurrences in **7** model(s): `claude-fable-5`, `claude-opus-4-6`, `claude-opus-4-8`, `claude-opus-5`, `claude-sonnet-5`, `glm-5.3`, `glm-5.3-flash`
- **Curly “/”** (`93` / 2,699 rows): 0 occurrences in **10** model(s): `claude-fable-5`, `claude-opus-4-6`, `claude-opus-4-8`, `claude-opus-5`, `claude-sonnet-5`, `gemini-3.1-pro-preview`, `gemini-3.6-flash`, `gemini-3.7-flash`, `glm-5.3`, `glm-5.3-flash`
- **Any curly** (`607` / 2,699 rows): 0 occurrences in **7** model(s): `claude-fable-5`, `claude-opus-4-6`, `claude-opus-4-8`, `claude-opus-5`, `claude-sonnet-5`, `glm-5.3`, `glm-5.3-flash`
- **Straight '** (`835` / 2,699 rows): 0 occurrences in **1** model(s): `gpt-5.6-sol`
- **Straight "** (`109` / 2,699 rows): 0 occurrences in **6** model(s): `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-6-astra`, `gemini-3.7-flash`, `qwen3.8-max`
- **Em-dash —** (`1052` / 2,699 rows): 0 occurrences in **3** model(s): `gemini-3.1-pro-preview`, `gemini-3.6-flash`, `gemini-3.8-flash`
- **Unsp. —** (`966` / 2,699 rows): 0 occurrences in **3** model(s): `gemini-3.1-pro-preview`, `gemini-3.6-flash`, `gemini-3.8-flash`
- **Spaced —** (`86` / 2,699 rows): 0 occurrences in **14** model(s): `gpt-5.5`, `gpt-5.6-luna`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-6-astra`, `claude-fable-5`, `claude-opus-4-8`, `claude-sonnet-5`, `gemini-3.1-pro-preview`, `gemini-3.6-flash`, `gemini-3.7-flash`, `gemini-3.8-flash`, `kimi-k3`, `qwen3.8-max`
- **Parens ()** (`29` / 2,699 rows): 0 occurrences in **6** model(s): `gpt-5.5`, `claude-opus-4-6`, `gemini-3.1-pro-preview`, `gemini-3.8-flash`, `glm-5.3-flash`, `qwen3.8-max`
- **Italic *** (`15` / 2,699 rows): 0 occurrences in **12** model(s): `gpt-5.5`, `gpt-5.6-sol`, `gpt-5.6-terra`, `gpt-6-astra`, `claude-fable-5`, `gemini-3.1-pro-preview`, `gemini-3.6-flash`, `gemini-3.8-flash`, `glm-5.3`, `glm-5.3-flash`, `kimi-k3`, `qwen3.8-max`

### Audit of 0.744 Stack (`cell 56`) Hard Typography Rules on Train
- Spaced em-dash (`" — "`): **86** rows; violations outside `_SPACED_ALLOWED` (`claude-opus-4-6`, `claude-opus-5`, `glm-5.3`, `glm-5.3-flash`): **{}**.
- Any curly quote (`’`, `‘`, `“`, `”`): **607** rows; violations in `claude-*` or `glm-*`: **{}**.
- Any em-dash (`—`): **1052** rows; violations in `gemini-*`: `{'gemini-3.7-flash': 1}` (`id=93be3dffdfa5`, `p149`: `"...seamless latex visage—pliant, warm..."` — a **599/600 = 99.83%** soft invariant, NOT 100% hard; the other 3 Gemini models have 0/150 each).

## 5. Train-vs-Test Shift & Internal Stability
- Visible `test.csv` has only **3** rows (word counts: [48, 111, 149]), so direct train-vs-test adversarial AUC is not meaningful locally.
- Max TF-IDF cosine similarity of the 3 visible test rows to train: [('00353fb1c541', 0.112, 'p003'), ('005f5a9a6139', 0.114, 'p137'), ('0062a53d5487', 0.133, 'p044')] (confirming unseen prompts, all well below same-prompt median 0.209).
- Visible test rows contain curly apostrophes (`’`) in `1/3` rows, confirming Unicode typography is preserved in test.
- **Internal stability** (early vs late `prompt_id` using 17 style/typography features, 5-fold GroupKFold): **AUC = 0.4747** (near 0.50 = consistent generation distribution across prompts).

## 6. Generated Plots
- `reports/eda/01_class_balance_and_prompt_structure.png`
- `reports/eda/02_length_and_sentence_by_model.png`
- `reports/eda/03_typography_and_unicode_heatmap.png`
- `reports/eda/04_signature_style_and_aiisms.png`
- `reports/eda/05_cv_and_confusion.png` (generated by `src/train_eda_v2.py`)

## 7. Actionable Upgrade Findings for the `0.744` Kaggle GPU Stack
1. **Bug & feature gap in `pngy_residual.py` (cell 15)**:
   - Upstream `MARKERS` contains the empty string `""` (which returns `len(text) + 1` on every passage) plus 5 all-zero markdown markers (`**`, ` - `, `  `, `[`, `]`).
   - It lacks spaced vs unspaced em-dash indicators/ratios (which cleanly split `claude-opus-4-6`/`claude-opus-5` at ~26% from `fable-5`/`opus-4-8`/`sonnet-5` at 0%), curly-vs-straight quote ratios, sentence-length/readability stats, and morphological/discourse rates.
   - Our verified drop-in replacement (`kaggle/ntl_top_stack/pngy_residual_eda_v2.py`, 90 features, `C=0.010`) improves **within-family Log-Loss on all 4 families** (5-fold `GroupKFold`):
     - **Claude (5-way)**: BA `0.4016` → **`0.4378`** (+0.0362), LogLoss `1.3910` → **`1.3040`** (-0.0870)
     - **GPT (5-way)**: BA `0.3867` → **`0.4040`** (+0.0173), LogLoss `1.4371` → **`1.4288`** (-0.0083)
     - **GLM (2-way)**: BA `0.5100` → **`0.5567`** (+0.0467), LogLoss `0.7220` → **`0.6895`** (-0.0325)
     - **Gemini (4-way)**: BA `0.4350` → `0.4300` (-0.0050), LogLoss `1.2734` → **`1.2614`** (-0.0120)
2. **Typography guard refinement (cell 56)**:
   - `_SPACED_ALLOWED` (86/86) and `_NO_CURLY` (607/607) have **0 violations** on train and remain safe as hard rules.
   - `_NO_GEMINI` has **1** violation on train (`gemini-3.7-flash`, `id=93be3dffdfa5`), so replacing the hard 0 on `gemini-3.7-flash` with a strong soft penalty (while keeping hard 0 on `3.1-pro`, `3.6-flash`, `3.8-flash`) avoids guaranteed false masks.

