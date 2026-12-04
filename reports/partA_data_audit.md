# Part A: Data Cleaning & Statistical Audit Report

## Cleaning, Outlier, and Imputation Log

| Stage / Step | Row Count | Missing Cells (distance_km, prep_time_min, rider_load, weather) | Details |
| --- | ---: | ---: | --- |
| Raw input | 12,400 | 1,245 | Loaded with keep_default_na=False, na_values=[''] |
| Cleaning step 1: Deduplicate | 12,000 | 1,200 | Removed exact duplicate rows keeping first |
| Cleaning step 2: Standardise strings | 12,000 | 1,440 | Trimmed strings, normalised city names, converted weather 'NA' to NaN |
| Cleaning step 3: Correct types | 12,000 | 1,440 | Converted order_value_inr to float and parsed both timestamp formats explicitly |
| Cleaning step 4: Remove impossible values | 11,960 | 1,437 | Dropped rows with items == 0 or distance_km < 0 |
| Task 4a: Flag order_value_inr outliers | 11,960 | 1,437 | IQR fences [-589.00, 2059.00] from train; flagged train=124, test=30 (rows retained) |
| Task 4b: Train-only imputation | 11,960 | 0 | Train-only medians (distance_km=3.56, prep_time_min=18.20, rider_load=2.00) and mode (weather='clear'); train=0 missing, test=0 missing |

## Task 5 & 6: Training Merge, Aggregations, and NumPy Verification

All merges were performed on `data/train_imputed.csv` (training rows only: 9,568 rows) with `indicator='_merge_restaurant'` and `indicator='_merge_customer'`, yielding zero `left_only` rows in both indicators.

### Mean Delivery Time, Order Count, and Cancellation Rate by City and Weather

| City | Weather | Mean Delivery Time (min) | Order Count | Cancellation Rate |
| --- | --- | ---: | ---: | ---: |
| Bengaluru | clear | 51.6830 | 1,332 | 5.93% |
| Bengaluru | heavy_rain | 65.6164 | 140 | 16.43% |
| Bengaluru | rain | 57.9879 | 420 | 5.24% |
| Delhi | clear | 51.3877 | 1,304 | 5.21% |
| Delhi | heavy_rain | 64.7141 | 149 | 13.42% |
| Delhi | rain | 57.2132 | 409 | 4.65% |
| Hyderabad | clear | 51.4180 | 1,249 | 5.68% |
| Hyderabad | heavy_rain | 65.8387 | 119 | 11.76% |
| Hyderabad | rain | 56.6504 | 365 | 6.30% |
| Mumbai | clear | 51.4955 | 1,502 | 7.32% |
| Mumbai | heavy_rain | 64.6113 | 186 | 13.44% |
| Mumbai | rain | 58.1499 | 431 | 7.42% |
| Pune | clear | 51.6214 | 1,372 | 5.10% |
| Pune | heavy_rain | 67.6938 | 162 | 16.05% |
| Pune | rain | 57.2152 | 428 | 5.61% |

### Percentage of Orders with `delivery_time_min > 60` by City

| City | Orders > 60 min (%) |
| --- | ---: |
| Bengaluru | 30.2854% |
| Delhi | 30.7197% |
| Hyderabad | 29.1979% |
| Mumbai | 30.1085% |
| Pune | 30.0204% |

**NumPy vs Pandas Max Absolute Difference:** per-city >60 min percentage = `3.55e-15`, 5x3 city-by-weather mean delivery matrix = `1.07e-13` (both strictly below `1e-6`).

## Task 7: Exploratory Analysis (Training Set Only)

### Skewness Before and After `log1p` Transform

| Feature | Skewness (Raw) | Skewness (`log1p`) |
| --- | ---: | ---: |
| `delivery_time_min` | 0.7173 | -0.0730 |
| `order_value_inr` | 10.5778 | 0.6741 |

### Top 3 Numeric Features Most Correlated with `delivery_time_min`

| Feature | Pearson Correlation (`r`) |
| --- | ---: |
| `distance_km` | 0.7820 |
| `prep_time_min` | 0.3703 |
| `rider_load` | 0.1915 |

### Data-Quality Dimensions Summary

| Dimension | Concrete Defect Found | Affected Rows | Cleaning Step That Fixed It |
| --- | --- | --- | --- |
| Accuracy | Impossible `items == 0` (25 rows) and negative `distance_km < 0` (15 rows) in deduplicated data | 40 rows (deduplicated) | Cleaning step 4 (remove impossible values) |
| Completeness | Missing numeric/weather cells (1,165 rows) plus string `'NA'` in `weather` (240 rows) | 1,382 rows (deduplicated) | Cleaning step 2 (`'NA'` -> `NaN`) & Task 4b (train-only imputation) |
| Consistency | Mixed date formats (`%d/%m/%Y %H:%M`: 2,400 rows), city casing/spaces/`Bangalore` (1,438 rows), `'INR ...'` text (1,200 rows) | 4,408 unique rows (deduplicated) | Cleaning step 2 (standardise strings) & Cleaning step 3 (correct types) |
| Timeliness | Timestamps outside `[2026-01-01 00:00, 2026-04-30 23:59]` or in the future | None found (0 rows) | Verified in Task 3 assertions (no rows removed) |

## Task 8: Statistical Hypothesis Tests (Imputed Training Set)

### Test 1: Delivery Time in `clear` vs `rain` Weather

- **Shapiro-Wilk (n=500, seed=42):** `clear` W = 0.9658 (p = 2.1747e-09); `rain` W = 0.9823 (p = 9.2317e-06).
- **Test Chosen:** Mann-Whitney U test. Shapiro-Wilk rejected normality for at least one sample (clear p=2.1747e-09, rain p=9.2317e-06 < 0.05), so the non-parametric Mann-Whitney U test is used.
- **H0:** Delivery time distributions in `clear` and `rain` weather are equal.
- **H1:** Delivery time distributions in `clear` and `rain` weather differ.
- **Test Statistic:** 5,216,525.00
- **p-value:** 3.2699e-65
- **Significance Level:** 0.05
- **Decision:** Reject H0 (p = 3.2699e-65 < 0.05): rain weather is associated with significantly longer delivery times (rain mean 57.47 min vs clear mean 51.52 min), so ETAs and rider dispatch buffers should expand during rain.

### Test 2: Delivery Time Across the Five Cities

- **Test Chosen:** Kruskal-Wallis H test (selected based on the Step 1 Shapiro-Wilk normality check).
- **H0:** All five cities have identical delivery time distributions (or means).
- **H1:** At least one city differs in delivery time distribution (or mean).
- **Test Statistic:** 2.9936
- **p-value:** 0.5589
- **Significance Level:** 0.05
- **Decision:** Fail to reject H0 (p = 0.5589 >= 0.05): delivery times do not differ significantly across the five cities, indicating that a unified national ETA baseline is consistent across markets and city-level SLA adjustments are unnecessary.

### Test 3: Independence of `payment_mode` and `cancelled`

- **H0:** `payment_mode` and `cancelled` are statistically independent.
- **H1:** `payment_mode` and `cancelled` are not independent.
- **Test Statistic (Chi-square, dof=3):** 182.2249
- **p-value:** 2.9172e-39
- **Significance Level:** 0.05
- **Decision:** Reject H0 (p = 2.9172e-39 < 0.05): payment mode and cancellation rate are statistically associated, highlighting higher-risk payment cohorts (such as COD) that merit targeted pre-confirmation or deposit nudges.
- **Causality Note:** A significant association does not prove that payment mode causes cancellation because unadjusted observational data can reflect confounding factors—such as order value, delivery distance, weather, or customer segment—that influence both payment choice and cancellation risk.

**Observed Frequency Table (`payment_mode` x `cancelled`):**

| Payment Mode | Not Cancelled (0) | Cancelled (1) |
| --- | ---: | ---: |
| card | 1,841 | 96 |
| cod | 1,574 | 247 |
| upi | 4,653 | 245 |
| wallet | 874 | 38 |

**Expected Frequency Table (`payment_mode` x `cancelled`):**

| Payment Mode | Not Cancelled (0) | Cancelled (1) |
| --- | ---: | ---: |
| card | 1810.27 | 126.73 |
| cod | 1701.86 | 119.14 |
| upi | 4577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

### Test 4: 95% Confidence Interval of Mean `delivery_time_min` & Error Definitions

- **Sample Mean (`x-bar`):** 53.9166 min (`n = 9,568`, `s = 14.5575` min)
- **95% Confidence Interval (`x-bar +/- 1.96 * s / sqrt(n)`):** `[53.6249, 54.2083]` minutes
- **CI Interpretation:** If we repeatedly drew independent training samples of this size and computed this interval each time, 95% of those constructed intervals would capture the true population mean delivery time.
- **Type I vs Type II Error (Test 1):** A Type I error would mean concluding that `clear` and `rain` delivery times differ when they are actually equal in the population (causing unnecessary rain surge buffers), whereas a Type II error would mean failing to detect a true rain delay difference when one exists (leaving customers with inaccurate ETAs during rain).
