# Model Card: Delivery-Time (ETA) Regression Model

## Model Details

- **Model Name:** ETA Lasso Regressor (`models/eta_pipeline.joblib`)
- **Model Type:** Scikit-learn `Pipeline` with `FunctionTransformer(build_features, kw_args={"freq_counts": ...})`, `ColumnTransformer` (`SimpleImputer` + `StandardScaler` for numeric features; `SimpleImputer` + `OneHotEncoder(drop="first", handle_unknown="ignore")` for categorical features), and `Lasso(alpha=0.01, max_iter=10000, random_state=42)`.
- **Version / Digest:** `eta-lasso-215efb22db47` (SHA-256: `215efb22db47642812e1b31132fd6eabdec152f20d645d817f5891e4076b9499`, size `3,387` bytes).
- **Owner:** Zomato Order Intelligence Platform Team.

## Intended Use & Scope

- **Primary Intended Use:** Pre-order delivery time prediction (`delivery_time_min`, in minutes) displayed to customers at checkout and dispatch time via `POST /predict/eta`.
- **Target Users:** Checkout ETA display service, operations dispatch planning, and customer expectation management.
- **Out-of-Scope Uses:** Real-time post-dispatch GPS rerouting, rider performance punishment or pay deductions, or predicting ETAs outside the five supported Indian cities (`Bengaluru`, `Delhi`, `Hyderabad`, `Mumbai`, `Pune`).

## Training Data & Feature Engineering

- **Training Split:** `data/train.csv` (`9,568` cleaned orders from Jan–Apr 2026, stratified 80% split of `11,960` cleaned rows) joined with `data/raw/restaurants.csv` (`240` restaurants).
- **Evaluation Split:** `data/test.csv` (`2,392` held-out orders).
- **Features Used (19 engineered -> 30 preprocessed):**
  - Order & dispatch telemetry: `items`, `order_value_inr`, `distance_km`, `rider_load`, `promo_used`, `city`, `weather`, `payment_mode`.
  - Joined restaurant profile: `cuisine`, `rating`, `avg_prep_min`, `price_tier`.
  - Engineered features (`src/features.py`): `hour`, `is_peak_hour` (19–21), `hour_sin`, `hour_cos`, frozen training-only `restaurant_order_freq`, `dist_x_rain`, `distance_band`.
- **Excluded Leaky / Unavailable Features:** `prep_time_min` (actual post-order prep time), `delivery_time_min` (target), `cancelled`, `refund_issued`, `order_id`, `customer_id`, `is_value_outlier`.

## Quantitative Evaluation

### Overall Held-Out Test Performance (`n = 2,392`)

| Metric | Dummy Mean Baseline | Final `Lasso(alpha=0.01)` | Improvement |
| --- | ---: | ---: | ---: |
| RMSE (min) | 14.7496 | 5.5831 | -62.15% |
| MAE (min) | — | 4.1535 | — |
| $R^2$ | — | 0.8567 | — |
| Residual Mean (min) | — | +0.0067 | Near-zero bias |

### Segment Performance by City (`data/test.csv`)

| City | Test Orders | RMSE (min) | Residual Std (min) |
| --- | ---: | ---: | ---: |
| Bengaluru | 518 | 5.2833 | 5.2884 |
| Delhi | 450 | 5.4812 | 5.4848 |
| Hyderabad | 426 | 5.4370 | 5.4431 |
| Mumbai | 525 | 5.4196 | 5.4212 |
| Pune | 473 | 6.2655 | 6.2650 |

### Segment Performance by Distance Band (`data/test.csv`)

| Distance Segment | Test Orders | RMSE (min) | Residual Std (min) |
| --- | ---: | ---: | ---: |
| short (`0 < km <= 2.5`) | 738 | 4.2992 | 4.2961 |
| medium (`2.5 < km <= 5.0`) | 877 | 4.8337 | 4.8319 |
| long (`km > 5.0`) | 686 | 5.6864 | 5.6885 |
| distance missing | 91 | 14.1606 | 14.1624 |

## Limitations & Ethical Considerations

- **Missing Distance Degradation:** When `distance_km` is missing at quote time (`91` test orders), median imputation yields RMSE `14.1606` min (`~2.5x` overall RMSE). Production API validation rejects missing `distance_km` (`422`) and requires upstream geolocation before calling `/predict/eta`.
- **Heteroscedastic Uncertainty:** Residual spread widens monotonically with distance (`4.30` -> `4.83` -> `5.69` min). Product UI should display a distance-scaled ETA window rather than an overconfident point estimate.
- **Rider Safety & Labour:** ETA predictions must never be used to penalise riders or pressure unsafe road speeds during `rain` or `heavy_rain` conditions; instead, weather surcharges and realistic dispatch buffers should absorb delay variance.
- **Data Provenance:** Trained on synthetic data (`seed=2026`) spanning Jan–Apr 2026; real-world deployment requires recalibration on live city traffic and kitchen queue telemetry.
