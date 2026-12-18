# EDA Summary — ROGII Wellbore Curve Tracing (`rogii-2-wellbore-curve-tracing`)

## 1. Competition & Dataset Overview
- **Type**: CSV upload (`.csv` or `.zip` containing one `submission.csv`), max 5 submissions/day, deadline `2026-12-20 23:00 UTC`.
- **Metric**: **Curve-PQ** (`metric.py`), evaluated in aligned **1,600-row windows**, `TAU = 4.0 px` tolerance, `MIN_LEN = 50 px`, `PAIR_F_MIN = 0.5`, Hungarian 1-to-1 matching, **scored strictly inside `zone` rectangles**.
- **Manifest**: **5,913** train wells across 12 hex-sorted batches (`b01`–`b11`: 499–500 each, `b12`: 415); **1,000** test wells (30% public / 70% private).
- **Integrity**: 0 duplicate train IDs, 0 duplicate test IDs, 0 train/test ID overlap. IDs are 8-char hex hashes sorted into batches (`b01` = `00..`, `b12` = `f0..`), so batch splits are random hash buckets.
- **Raw Dataset Size**: Test = `12.30 GB` (`asimandia/rogii-wellbore-test`), Train = `91.38 GB` (`asimandia/rogii-wellbore-train`).
- **Analyzed Locally**: Full curve/zone CSVs for `b01` (500 wells) + `b12` (415 wells) = **915 wells**; TIFF headers for **230** train wells (sampled across 5 batches) and **1000** test wells.

## 2. Target & Curve Annotation Statistics (`b01` vs `b12`)
| Metric | `b01` (n=500) | `b12` (n=415) |
|---|---|---|
| Curves / well (median / mean / p95 / max) | 4 / 7.5 / 22 / 44 | 4 / 7.5 / 22 / 43 |
| Points / well (median / p95) | 34,098 / 173,908 | 29,866 / 191,598 |
| Null gaps / well (median / mean / max) | 7 / 87.2 / 1609 | 5 / 84.1 / 1504 |
| Zone rects / well (median / mean / max) | 3 / 3.4 / 15 | 3 / 3.4 / 39 |
| 1,600-row windows / well (median / p95 / max) | 29 / 93 / 125 | 26 / 85 / 141 |
| Overlapping curve pairs / well (median / mean) | 2 / 12.8 | 2 / 12.2 |
| Wells with 0 curves | 0 | 0 |

- **Stationarity**: `b01` and `b12` match closely across all metrics — confirming `b12` is an unbiased GroupKFold-style holdout.
- **Curve cap (`300`)**: Max annotated curves in `b01+b12` is `44` (well below 300). Hitting 300 in a submission only happens when curves are fragmented across tiles.
- **Curve extent & length**: Median vertical span = `18,729 px` (p90 `98,277 px`), median path length = `36,635 px`.
- **Gaps (`null`)**: `43.7%` of curves contain at least one `null` gap. Total gaps = `78,499`; median `|dy|` = `55 px`, median `|dx|` = `1 px`, median Euclidean jump = `56 px`.
- **Y-monotonicity**: `100.0%` of curves have `<1%` y-reversals and `100.0%` have `<5%` y-reversals — well-log curves are **almost strictly monotonic functions `x(y)`**! (Small reversals come from horizontal swings/digitization jitter or wrap-around ticks.)
- **Multi-track curves**: `27.3%` of curves cross/touch ≥2 distinct horizontal tracks (e.g. wrap-around or wide tracks).

## 3. Image Geometry — Train vs Test
| Metric | Train Sample | Test Set |
|---|---|---|
| Count | 230 | 1000 |
| Width px (min / med / p95 / max) | 287 / 1700 / 2064 / 2772 | 385 / 1700 / 2064 / 5100 |
| Height px (min / med / p95 / max) | 1,105 / 43,550 / 159,300 / 211,118 | 641 / 47,854 / 160,452 / 207,957 |
| File size MB (med / p95 / max) | 8.0 / 37.6 / 78.7 | 5.5 / 38.2 / 495.2 |
| Megapixels (med / sum) | 62.0 MP / 22.81 GP | 61.5 MP / 98.12 GP |
| Channels | `{3: 180, 1: 28, 4: 22}` | `{3: 569, 1: 380, 4: 51}` |
| Test compressions | — | `{'5': 808, '4': 192}` |

- **Total test pixels**: `98.12 billion pixels` across 1000 wells (~`98.1 MP/well`). At `0.5x` scale (4x fewer pixels), that's `24.53 GP` (~`24.5 MP/well`).

## 4. Zone Coverage & Pixel/Color Signal
- **Zone area fraction** (train): median `0.62` (mean `0.61`, p10 `0.30`, p90 `0.95`). **~39% of image area is outside `zone` and completely unannotated!**
- **Zone horizontal width fraction**: median `0.63`.
- **Grayscale luminance**: Curve pixels median `76` vs background-in-zone median `255` (curves are dark ink on light paper; **min-pooling / dark-preserving downsampling** retains thin curves far better than bilinear/area averaging!).
- **HSV saturation**: Curve pixels median `129` (`60.7%` with sat>40) vs background `0` (`1.9%` with sat>40). Many curves are colored (red/blue/green/black), so **RGB color consistency** is a strong cue for splitting crossings and linking broken segments!
- **Within-curve RGB std**: median `62.3` (mean `59.7`).

## 5. Key Domain Insights & Modeling Decisions (Fixing Starter Bugs)
0. **CRITICAL TIFF Encoding Bug in Starter Code (37.6% of Test Set!)**: Inspection of TIFF page metadata + pixel plots revealed 5 distinct formats across the 1,000 test wells: `569` RGB uint8 (56.9%), **`192` 1-bit CCITT Group 4 `bool` (19.2%)**, **`184` 8-bit PALETTE indexed-color (18.4%)**, `51` RGBA uint8 (5.1%), and `4` grayscale uint8 (0.4%). Naive `tifffile.imread` (used in starter `src/dataset.py`) turns `bool` into `0/1` and leaves `PALETTE` as raw indices `0..23` — rendering **37.6% of the test set pitch black** (and dropping all RGB color on palette scans)! Our fixed `load_rgb` decodes `PALETTE` via `page.colormap` LUT, scales `bool` to `0/255`, handles `MINISWHITE`, and alpha-composites RGBA over white (verified `max_diff = 0` vs `PIL.Image.open(...).convert('RGB')`). Note also the **channel-mode shift** between train sample (12% 1-ch) and test (38% 1-ch: 19.2% B&W + 18.4% palette + 0.4% gray), so we add 28% grayscale + 1-bit binarization augmentation during training.
1. **Zone-masked training loss (Critical!)**: Roughly half the image lies outside `zone` where real curves exist but are NOT labeled. The starter `src/dataset.py` trained on the full crop, penalizing the model for detecting real curves outside `zone`. We **strictly mask BCE/Dice/embedding loss to `zone` pixels** (and sample crops heavily inside `zone`).
2. **True instance IDs from JSON (not PNG connected components)**: The starter code collapsed crossing curves into a single instance ID via `cv2.connectedComponents` on flat masks. We rasterize each curve directly from `curves` JSON with a distinct ID (`1..K`), respecting `null` gaps (never bridging across `null`).
3. **Multi-resolution & dark-preserving input**: Full test set is ~tens of gigapixels. Because curves are dark thin ink (`TAU = 4 px`), we can run at `0.5x` (or `1.0x`) using **dark-channel min-pooling** alongside mean RGB (or `0.5x` 6-channel `[RGB_area, RGB_min]` / `1.0x` ResNet18/MobileNetV2) to preserve 1-px strokes without losing speed.
4. **Window-aligned inference & fast `x(y)` tracker + cross-window linking**: Since `metric.py` scores in **aligned 1,600-row windows** and curves are `>95%` y-monotonic, we tile inference aligned to `1600`-row multiples (with overlap padding, and width padded to multiple of 32 — fixing a crash bug in starter `infer.py`!), extract curves using a fast **row-by-row connected-run / Hungarian peak tracker** (100x faster than `skimage.morphology.skeletonize` and naturally avoids merging parallel curves!), link across small gaps using `(x, dx/dy, RGB, embedding)` affinity, and **never truncate** at 300 curves (pack curves across strictly disjoint 1,600-row windows with `null` separators if a well ever exceeds 300).
5. **Leak-free CV**: Well-level **GroupKFold** / official **`b12` holdout** (50 randomly sampled `b12` wells, never seen during training or threshold tuning; scored with the exact competition `metric.score_per_well` at `chunk=1600`).

## 6. Generated Plots
- `C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\rogii-wellbore\reports\eda\01_manifest_and_curve_stats.png`
- `C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\rogii-wellbore\reports\eda\02_image_geometry_train_vs_test.png`
- `C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\rogii-wellbore\reports\eda\03_color_and_zone_domain.png`
- `C:\Users\akhil\OneDrive\Documents\AI_Agent_book_series\competitions\rogii-wellbore\reports\eda\04_sample_well_overlays.png`
