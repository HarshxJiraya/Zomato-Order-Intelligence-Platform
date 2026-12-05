# Part B — Stage 1: Delivery-Time (ETA) Regression Model

## 1. Problem Framing & Success Criterion

- **Business Brief:** *"Show customers a delivery time they can trust."* An accurate, calibrated pre-order ETA sets honest customer expectations and reduces order anxiety and delay-driven cancellations.
- **ML Formulation:** Supervised tabular regression predicting continuous `delivery_time_min` (in minutes) at the moment the ETA is displayed to the customer.
- **Primary Success Metric:** Root Mean Squared Error (**RMSE**, in minutes), which penalises large misses more heavily than MAE and shares the target's unit.
- **Baseline Model:** Dummy regressor predicting the Part A training-set mean (`53.9166 min`) for every order.
- **Baseline Test RMSE (reporting figure only, not used for selection):** `14.7496` minutes.
- **Success Criterion (>= 30% reduction vs baseline):** Final model test RMSE must be `<= 10.3247` minutes (`0.70 * 14.7496`).
- **Final Outcome (from `FINAL` row of `experiments/experiment_log.csv`):** `Lasso` achieved test RMSE = **`5.5831` minutes** (MAE = `4.1535` min, $R^2$ = `0.8567`), a **`62.15%` reduction** relative to the baseline — **criterion met**.

## 2. Feature Engineering, Pipeline Design & Leakage Register

All feature transformations live in `src/features.py` inside `build_features(df, freq_counts)` wrapped as the first step of every scikit-learn `Pipeline` via `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})`:

1. **Restaurant Join:** Left-joins `restaurants.csv` on `restaurant_id` (`cuisine`, `rating`, `avg_prep_min`, `price_tier`).
2. **Temporal & Peak-Hour Features:** Parses `order_ts`, extracts `hour`, and flags `is_peak_hour` (`19 <= hour <= 21` inclusive).
3. **Cyclical Hour Encoding:** Encodes `hour_sin = sin(2 * pi * hour / 24)` and `hour_cos = cos(2 * pi * hour / 24)`.
4. **Restaurant Frequency Encoding:** Looks up `restaurant_id` in `freq_counts = train['restaurant_id'].value_counts().to_dict()` (unseen IDs map to `0`). Because `freq_counts` uses **no target information**, computing it once from the whole training set and freezing it inside `FunctionTransformer(..., kw_args={'freq_counts': freq_counts})` prevents leakage and ensures inference never recomputes counts from new data.
5. **Interaction & Binned Features:** Creates `dist_x_rain` (`distance_km * rain_indicator` where `rain_indicator = 1` for `rain`/`heavy_rain`, preserving `NaN` when either input is missing) and `distance_band` (`pd.cut` on `distance_km` with cuts `<= 2.5`=`short`, `(2.5, 5.0]`=`medium`, `> 5.0`=`long`).
6. **ColumnTransformer Preprocessing (fitted on training data only):** Numeric features use `SimpleImputer(strategy='median')` + `StandardScaler()`; categorical features use `SimpleImputer(strategy='most_frequent')` + `OneHotEncoder(handle_unknown='ignore')` (with `drop='first'` for linear-family models and full encoding for KNN/trees).

### Full-Column-Rank Verification (Linear-Family Design Matrix)

- Using `OneHotEncoder(drop='first', handle_unknown='ignore')` avoids the dummy-variable trap where category indicators sum to 1 and create exact collinearity with the intercept.
- **Matrix rank check on `data/train.csv`:** `np.linalg.matrix_rank(np.column_stack([np.ones(len(X)), X]))` = **`31`**, matching `X.shape[1] + 1` = **`31`** (full column rank confirmed).

### Leakage & Feature Availability Register (`orders.csv` Columns)

| Column | Decision | Reason |
| --- | --- | --- |
| `order_id` | Excluded | Unique surrogate key; carries no predictive signal and risks row memorisation. |
| `customer_id` | Excluded | High-cardinality identifier without training-safe customer target encoding in Stage 1. |
| `restaurant_id` | Excluded (raw ID) -> Encoded | Arbitrary ID replaced by training-only `restaurant_order_freq` and joined `restaurants.csv` attributes. |
| `order_ts` | Excluded (raw string) -> Engineered | Raw timestamp replaced by cyclical `hour_sin`/`hour_cos`, `hour`, and `is_peak_hour` (19–21). |
| `prep_time_min` | Excluded | Actual kitchen prep duration is a post-order outcome unknown when showing the ETA; replaced by restaurant `avg_prep_min`. |
| `rider_load` | Kept | Live zone courier load is observable from real-time fleet telemetry when the ETA is computed; missing values (~3%) imputed with train median. |
| `delivery_time_min` | Excluded | Regression target variable (`y`). |
| `cancelled` | Excluded | Post-order outcome (Stage 2 classification target); unknown at ETA display time. |
| `refund_issued` | Excluded | Post-delivery/post-cancellation outcome; severe target leakage. |
| `is_value_outlier` | Excluded | Part A audit flag already captured via `order_value_inr` and absent from raw `orders.csv` inference payloads. |

## 3. Linear Regression & k-Nearest Neighbours

- **5-Fold Cross-Validation Protocol:** `KFold(n_splits=5, shuffle=True, random_state=42)` on `data/train.csv` (`data_version` SHA-256: `6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`).
- **Linear Regression:** 5-fold CV RMSE = `5.4176 +/- 0.1678` min; 80/20 ETA validation RMSE = `5.4158` min.

### Top 3 Largest Linear Regression Coefficients (by `|coef|`)

*(Dropped OHE baseline categories: `city=Bengaluru`, `weather=clear`, `payment_mode=card`, `cuisine=Biryani`, `distance_band=long`.)*

| Feature | Coefficient | Interpretation in Minutes |
| --- | ---: | --- |
| `weather_heavy_rain` | +14.0356 | +14.0356 min difference relative to baseline category `weather=clear` |
| `distance_km` | +11.2251 | +11.2251 min per +1 SD (`2.71` units), or +4.1399 min per +1 raw unit |
| `weather_rain` | +5.9659 | +5.9659 min difference relative to baseline category `weather=clear` |

### k-NN Regressor 5-Fold CV RMSE Across Odd `k` (3 to 31)

Best `k` = **`15`** (CV RMSE = `7.2796 +/- 0.2152` min; validation RMSE = `7.1855` min).

| k | Mean CV RMSE (min) | Std CV RMSE (min) |
| ---: | ---: | ---: |
| 3 | 7.9821 | 0.1930 |
| 5 | 7.5726 | 0.1906 |
| 7 | 7.3940 | 0.1821 |
| 9 | 7.3335 | 0.2072 |
| 11 | 7.3116 | 0.2023 |
| 13 | 7.2850 | 0.2068 |
| 15 | 7.2796 | 0.2152 |
| 17 | 7.2813 | 0.2177 |
| 19 | 7.2969 | 0.2201 |
| 21 | 7.3189 | 0.2244 |
| 23 | 7.3331 | 0.2283 |
| 25 | 7.3413 | 0.2348 |
| 27 | 7.3570 | 0.2434 |
| 29 | 7.3723 | 0.2359 |
| 31 | 7.3928 | 0.2354 |

## 4. Regularisation (Ridge, Lasso, ElasticNet)

All three regularised linear models used `OneHotEncoder(drop='first', handle_unknown='ignore')` and exhaustive `GridSearchCV` over a 13-point logarithmic `alpha` grid (`10^-3` to `10^3` for Ridge/Lasso; 11 `alpha` values × 5 `l1_ratio` values for ElasticNet):

| Model | Best Hyperparameters | CV RMSE Mean | CV RMSE Std | ETA Val RMSE |
| --- | --- | ---: | ---: | ---: |
| Ridge | alpha=1 | 5.4176 | 0.1678 | 5.4151 |
| Lasso | alpha=0.01 | 5.4139 | 0.1676 | 5.4087 |
| ElasticNet | alpha=0.01, l1_ratio=0.9 | 5.4155 | 0.1677 | 5.4066 |

- **Lasso Sparsity (`alpha = 0.01`):** Lasso set **`11`** coefficient(s) to exactly zero: `items`, `rating`, `hour`, `hour_sin`, `restaurant_order_freq`, `city_Delhi`, `city_Mumbai`, `city_Pune`, `payment_mode_cod`, `payment_mode_wallet`, `cuisine_Pizza`. Each zeroed one-hot dummy indicates no statistically useful difference from its dropped baseline category.
- **Why Lasso zeros coefficients while Ridge does not:** The L1 penalty ($\lambda \sum |\beta_j|$) forms a diamond-shaped constraint region with sharp corners on the coordinate axes, so the convex loss contours frequently hit a corner where one or more $\beta_j = 0$ (and its subgradient soft-thresholding operator snaps small coefficients to exact zero). Ridge's L2 penalty ($\lambda \sum \beta_j^2$) forms a smooth hypersphere without corners, shrinking correlated or weak coefficients asymptotically toward zero without setting them exactly to zero.

## 5. Tree Ensembles: Out-of-Bag vs Validation & Feature Importances

All validation comparisons use one canonical 80/20 split of `data/train.csv` (`train_test_split(..., test_size=0.2, random_state=42)`).

- **Random Forest (`n_estimators=200, min_samples_leaf=10, oob_score=True`) on 80% split:**
  - Out-of-Bag $R^2$: **`0.8361`**
  - ETA Validation Split (20%) $R^2$: **`0.8341`** (Val RMSE = `5.8285` min)
  - Held-Out Test Set $R^2$ (reporting figure only, excluded from `experiment_log.csv`): **`0.8299`**
- **XGBoost Early Stopping on the same 80/20 ETA validation split:** `early_stopping_rounds=50` (`eval_metric='rmse'`) stopped at **`best_iteration = 159`** (`160` trees), achieving ETA validation RMSE = **`5.5082` min** ($R^2$ = `0.8518`). `early_stopping_rounds` was **not** passed into any `cross_validate`, `GridSearchCV`, or `RandomizedSearchCV` estimator.

### Top 5 Random Forest Features: Impurity-Based vs Permutation Importance

**Impurity-Based Importance (MDI on 80% training fit):**

| Rank | Feature | Importance |
| ---: | --- | ---: |
| 1 | `distance_km` | 0.6967 |
| 2 | `avg_prep_min` | 0.1294 |
| 3 | `dist_x_rain` | 0.0578 |
| 4 | `rider_load` | 0.0276 |
| 5 | `is_peak_hour` | 0.0245 |

**Permutation Importance (RMSE increase on 20% ETA validation split, 10 repeats):**

| Rank | Feature | Mean Importance | Std |
| ---: | --- | ---: | ---: |
| 1 | `distance_km` | 9.8833 | 0.1396 |
| 2 | `avg_prep_min` | 2.7844 | 0.0949 |
| 3 | `dist_x_rain` | 1.4201 | 0.0633 |
| 4 | `is_peak_hour` | 0.6974 | 0.0480 |
| 5 | `rider_load` | 0.6743 | 0.0359 |

Impurity-based and permutation importances can disagree because impurity importance is computed on in-sample training splits and systematically inflates high-cardinality or continuous features (many split points), whereas permutation importance measures true out-of-sample error degradation on validation data and distributes credit across correlated features such as `distance_km`, `dist_x_rain`, and `distance_band`.

## 6. Tuning Protocol & Experiment Tracking

- **Protocol:** Model selection and hyperparameter tuning used strictly 5-fold CV (`KFold(n_splits=5, shuffle=True, random_state=42)`) and the canonical 80/20 ETA validation split. Exhaustive `GridSearchCV` tuned Ridge, Lasso, ElasticNet (55 configs), and Random Forest (18 configs); `RandomizedSearchCV` (`n_iter=20`, `random_state=42`) tuned `XGBRegressor` without `early_stopping_rounds`.
- **Tracking File:** [`experiments/experiment_log.csv`](../experiments/experiment_log.csv) records `15` rows (14 tuning/baseline runs + 1 `FINAL` row) tagged with `data_version = 6562cc15e32b27fb224cf0a0f5969257d14c6c5bbd044721afbdfeaa6167a411`. All `test_*` columns remain empty in every row except `FINAL`.

## 7. Test-Set Residual & Segment Analysis (`FINAL` Model)

- **Overall Test Metrics:** RMSE = **`5.5831` min**, MAE = **`4.1535` min**, $R^2$ = **`0.8567`**.
- **Residual Distribution (`actual - predicted`):** Mean = **`+0.0067` min**, Standard Deviation = **`5.5843` min** (essentially zero systematic bias).

### Test RMSE by City

| City | Test Orders | RMSE (min) | Residual Std (min) |
| --- | ---: | ---: | ---: |
| Bengaluru | 518 | 5.2833 | 5.2884 |
| Delhi | 450 | 5.4812 | 5.4848 |
| Hyderabad | 426 | 5.4370 | 5.4431 |
| Mumbai | 525 | 5.4196 | 5.4212 |
| Pune | 473 | 6.2655 | 6.2650 |

### Test RMSE by Distance Band & Missing Distance

Cut points: `short` (`<= 2.5 km`), `medium` (`2.5 < km <= 5.0`), `long` (`> 5.0 km`). The 91 test orders with missing `distance_km` are excluded from the three bands and reported separately:

| Distance Segment | Test Orders | RMSE (min) | Residual Std (min) |
| --- | ---: | ---: | ---: |
| short (0 < km <= 2.5) | 738 | 4.2992 | 4.2961 |
| medium (2.5 < km <= 5.0) | 877 | 4.8337 | 4.8319 |
| long (km > 5.0) | 686 | 5.6864 | 5.6885 |
| distance missing | 91 | 14.1606 | 14.1624 |

- **Error Spread vs Distance:** Yes — the residual standard deviation widens monotonically with distance (`short`: 4.2961 min -> `medium`: 4.8319 min -> `long`: 5.6885 min). Because uncertainty scales with trip length, the product UI should display a **widening ETA range** (for example, ±4 min on short trips and ±7–8 min on long trips) rather than a single overconfident minute.
- **Business Translation:** A typical ETA estimate is off by roughly **`4.2` minutes** (MAE) with an RMSE of **`5.6` minutes**, cutting baseline error by **`62.1%`** across all five cities.
- **Model Limitations:** First, orders missing `distance_km` at quote time (`distance missing`, RMSE = `14.16` min, residual std = `14.16` min) are the least reliable segment because median distance imputation cannot recover actual route length. Second, the model relies on restaurant historical `avg_prep_min` rather than live kitchen backlog and treats `rider_load` as available at quote time, so sudden kitchen bottlenecks or unobserved traffic disruptions still create tail misses.

## 8. Saved Artefact & Security Note

- **Saved Pipeline:** `models/eta_pipeline.joblib` (serialized with `joblib.dump(..., compress=3)`).
- **File Size:** **`0.003` MB** (`3,387` bytes — strictly under the 25 MB limit).
- **SHA-256 Checksum:** `215efb22db47642812e1b31132fd6eabdec152f20d645d817f5891e4076b9499`
- **Security Warning:** `.joblib` / `pickle` files execute arbitrary Python code during deserialization (`joblib.load`); **a model file must never be loaded from an untrusted source**, and its SHA-256 digest should be verified before loading in production.

### Verification: Reloaded Pipeline Predictions on 5 Rows of `data/test.csv`

| order_id | city | distance_km | Actual ETA (min) | Predicted ETA (min) |
| ---: | --- | ---: | ---: | ---: |
| 100376 | Hyderabad | 3.63 | 44.0 | 50.14 |
| 105045 | Bengaluru | 0.85 | 60.5 | 59.01 |
| 105272 | Pune | 4.46 | 57.0 | 57.55 |
| 104708 | Pune | 1.20 | 38.6 | 37.35 |
| 101619 | Delhi | 1.74 | 58.0 | 58.09 |
