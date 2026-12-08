# Part B — Stage 2: Cancellation-Risk Classifier (Rare Event)

## 1. Framing & Imbalance Diagnostics

- **Positive Class:** `cancelled = 1` (cancelled order); **Negative Class:** `cancelled = 0` (completed order).
- **Class Distribution (`data/train.csv`):** `8,942` negative (`0`), `626` positive (`1`) — positive rate = **`6.5426%`**.
- **Class Distribution (`data/test.csv`):** `2,235` negative (`0`), `157` positive (`1`) — positive rate = **`6.5635%`**.
- **"Never Cancelled" Dummy Accuracy:** Train = **`0.9346`**, Test = **`0.9344`**.
- **No-Skill Precision-Recall AUC (equals positive rate):** Train = **`0.0654`**, Test = **`0.0656`**.
- **Why PR-AUC is preferred over Accuracy and ROC-AUC:** Because ~93.5% of orders are not cancelled, a useless "never cancel" classifier scores ~93.5% accuracy while missing every single INR 120 cancellation loss, and ROC-AUC can appear overly optimistic because its false-positive rate denominator (`TN + FP`) is dominated by the huge negative class so thousands of false alarms barely budge FPR. Precision-Recall AUC directly evaluates the trade-off between catching true cancellations (recall) and avoiding wasted confirmation calls (precision) on the rare positive class.

## 2. Leakage Audit with Evidence

- **Leakage Demonstration:** Fitting a plain `LogisticRegression` on `data/train.csv` with post-order columns `refund_issued` and `delivery_time_min` included yielded a test **ROC-AUC = `0.9978`** (reporting figure only).
- **Why Excluded at Order Time:** `refund_issued` is recorded only *after* an order is cancelled or delivered with an issue, and `delivery_time_min` is realized only *after* fulfillment completes — neither exists when the customer places the order. Both columns are removed from all downstream modeling.

### Order-Time Leakage & Availability Register (`orders.csv`)

| Column | Decision | Reason |
| --- | --- | --- |
| `order_id` | Excluded | Unique order key; carries no predictive signal. |
| `customer_id` | Excluded | High-cardinality identifier without training-safe customer aggregation in Stage 2. |
| `restaurant_id` | Excluded (raw ID) -> Encoded | Replaced by training-only `restaurant_order_freq` and `restaurants.csv` attributes. |
| `order_ts` | Excluded (raw string) -> Engineered | Replaced by `hour`, `is_peak_hour` (19–21), `hour_sin`, and `hour_cos`. |
| `prep_time_min` | Excluded | Actual kitchen prep duration is realized after order acceptance; replaced by restaurant `avg_prep_min` (consistent with Stage 1 Task 2). |
| `rider_load` | Kept | Live zone courier load from dispatch telemetry at order placement time (consistent with Stage 1 Task 2). |
| `delivery_time_min` | Excluded | Actual delivery duration is unknown at order time and reflects post-placement outcomes. |
| `cancelled` | Excluded | Stage 2 binary target variable (`y`). |
| `refund_issued` | Excluded | Triggered after cancellation or post-delivery dispute; direct target leakage (`ROC-AUC = 0.9978` when included). |
| `is_value_outlier` | Excluded | Part A audit flag already captured via `order_value_inr` and absent from raw order-time payloads. |

## 3. Logistic Regression: Default vs Balanced Class Weights (Test Set @ 0.50)

Both models use the leak-free Stage 1 feature set with `OneHotEncoder(drop='first', handle_unknown='ignore')`.

| Model | Confusion Matrix (`[[TN, FP], [FN, TP]]`) | Precision | Recall | F1 |
| --- | --- | ---: | ---: | ---: |
| LogisticRegression (default) | `[[2228, 7], [144, 13]]` | 0.6500 | 0.0828 | 0.1469 |
| LogisticRegression (`class_weight='balanced'`) | `[[1650, 585], [43, 114]]` | 0.1631 | 0.7261 | 0.2664 |

- **Hand-Computed Metric Verification:** Precision, recall, and F1 computed directly from `TN/FP/FN/TP` matched `sklearn.metrics` to within `< 1e-12` for both models (`default`: P=`0.6500`, R=`0.0828`, F1=`0.1469`; `balanced`: P=`0.1631`, R=`0.7261`, F1=`0.2664`).

### Predicted Class vs Predicted Probability (5 Test Orders)

Under the default model at threshold `0.50`, predicted probabilities span low to moderate cancellation risk while class labels mostly collapse to `0` until `P(cancel) >= 0.50`; `class_weight='balanced'` shifts predicted probabilities upward so higher-risk orders cross `0.50`:

| order_id | Actual | Default P(1) | Default Pred | Balanced P(1) | Balanced Pred |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 108498 | 1 | 0.8409 | 1 | 0.9888 | 1 |
| 101676 | 0 | 0.6978 | 1 | 0.9768 | 1 |
| 111339 | 0 | 0.0362 | 0 | 0.3785 | 0 |
| 100376 | 0 | 0.0192 | 0 | 0.1907 | 0 |
| 107441 | 0 | 0.0000 | 0 | 0.0035 | 0 |

## 4. Resampling & Imbalance Handling Inside Stratified 5-Fold CV

Evaluated on identical `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` folds of `data/train.csv` (`scale_pos_weight = 14.2843`). For approach (c), `SMOTE(random_state=42)` is placed inside `imblearn.pipeline.Pipeline` after preprocessing so oversampling runs **strictly on each training fold** and never touches validation folds or the test set.

| Approach | Precision | Recall | F1 | PR-AUC Mean | PR-AUC Fold Std | ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| (a) LogisticRegression (default) | 0.5086 | 0.0511 | 0.0924 | 0.2630 | 0.0335 | 0.7791 |
| (b) LogisticRegression (class_weight='balanced') | 0.1531 | 0.6870 | 0.2503 | 0.2517 | 0.0312 | 0.7768 |
| (c) LogisticRegression + SMOTE (in-fold ImbPipeline) | 0.1543 | 0.6854 | 0.2519 | 0.2521 | 0.0312 | 0.7749 |
| (d) RandomForestClassifier (class_weight='balanced') | 0.2006 | 0.5176 | 0.2889 | 0.2554 | 0.0400 | 0.7715 |
| (e) XGBClassifier (scale_pos_weight) | 0.1794 | 0.5607 | 0.2716 | 0.2528 | 0.0273 | 0.7657 |

- **Selection & Near-Tie Assessment:** The top two approaches — **(a) LogisticRegression (default)** (`PR-AUC = 0.2630`, fold std = `0.0335`) and **(d) RandomForestClassifier (class_weight='balanced')** (`PR-AUC = 0.2554`) — differ by `0.0076`, which is **less than one fold standard deviation** (`0.0335`), so their CV performance is a near-tie; we still select **(a) LogisticRegression (default)** strictly by the stated highest mean CV PR-AUC criterion.

## 5. Interpretable Decision Tree, Pruning & Root Gini Verification

| Decision Tree Variant | Train PR-AUC | Test PR-AUC | Train-Test Gap |
| --- | ---: | ---: | ---: |
| Unpruned (`max_depth=None`) | 1.0000 | 0.0817 | +0.9183 |
| Pruned (`max_depth=4, min_samples_leaf=30`) | 0.2136 | 0.2102 | +0.0034 |

- **Gap Change:** Pruning (`max_depth=4, min_samples_leaf=30`) reduced the train–test PR-AUC overfitting gap from **`+0.9183`** down to **`+0.0034`** while improving test PR-AUC from `0.0817` to **`0.2102`**.
- **Root Gini Impurity Verification:** Hand calculation $1 - (p_0^2 + p_1^2) = 1 - (0.934574^2 + 0.065426^2) =$ **`0.1222916096`**, matching scikit-learn `tree_.impurity[0]` = **`0.1222916096`** (`|diff| < 1e-9` passed).

### Pruned Tree Rules (`max_depth <= 4`)

```text
|--- distance_km <= 1.52
|   |--- payment_mode_cod <= 0.50
|   |   |--- order_value_inr <= 0.02
|   |   |   |--- rider_load <= 0.36
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  0.36
|   |   |   |   |--- class: 0
|   |   |--- order_value_inr >  0.02
|   |   |   |--- rider_load <= 1.07
|   |   |   |   |--- class: 0
|   |   |   |--- rider_load >  1.07
|   |   |   |   |--- class: 0
|   |--- payment_mode_cod >  0.50
|   |   |--- rider_load <= 1.78
|   |   |   |--- order_value_inr <= 0.05
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  0.05
|   |   |   |   |--- class: 0
|   |   |--- rider_load >  1.78
|   |   |   |--- order_value_inr <= -0.07
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.07
|   |   |   |   |--- class: 1
|--- distance_km >  1.52
|   |--- rider_load <= 0.36
|   |   |--- payment_mode_cod <= 0.50
|   |   |   |--- order_value_inr <= -0.00
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.00
|   |   |   |   |--- class: 0
|   |   |--- payment_mode_cod >  0.50
|   |   |   |--- order_value_inr <= -0.16
|   |   |   |   |--- class: 0
|   |   |   |--- order_value_inr >  -0.16
|   |   |   |   |--- class: 0
|   |--- rider_load >  0.36
|   |   |--- order_value_inr <= -0.27
|   |   |   |--- class: 0
|   |   |--- order_value_inr >  -0.27
|   |   |   |--- cuisine_Pizza <= 0.50
|   |   |   |   |--- class: 0
|   |   |   |--- cuisine_Pizza >  0.50
|   |   |   |   |--- class: 0
```

## 6. Business-Cost Threshold Tuning (INR 120 FN / INR 15 FP)

- **Cost Formula:** `((120 * FN + 15 * FP) / N) * 1000` (INR per 1,000 orders).
- **Training OOF Sweep (`0.05` to `0.95`, step `0.01`):** Using out-of-fold probabilities from **(a) LogisticRegression (default)** on `data/train.csv`, the lowest expected cost occurs at threshold **`0.10`** (`5,689.28` INR per 1,000 orders, vs `7,504.70` INR per 1,000 orders at `0.50`).
- **Saved Threshold File:** `models/cancel_threshold.json` (`threshold = 0.10`).

### Test-Set Performance of `(a) LogisticRegression (default)` (Refitted on 100% `data/train.csv`: PR-AUC = `0.3308`, ROC-AUC = `0.8042`)

| Threshold | Cost (INR / 1,000 orders) | Precision | Recall | F1 | Confusion Matrix |
| --- | ---: | ---: | ---: | ---: | --- |
| Tuned (`0.10`) | 5,392.98 | 0.2130 | 0.5860 | 0.3124 | TN=1895, FP=340, FN=65, TP=92 |
| Default (`0.50`) | 7,267.98 | 0.6500 | 0.0828 | 0.1469 | TN=2228, FP=7, FN=144, TP=13 |

## 7. Model Explanation with SHAP (`TreeExplainer` on `XGBClassifier`)

### Global Top 5 Features by Mean Absolute SHAP Value (Test Set)

| Rank | Feature | Mean |SHAP| (log-odds) |
| ---: | --- | ---: |
| 1 | `rider_load` | 0.5020 |
| 2 | `order_value_inr` | 0.4382 |
| 3 | `distance_km` | 0.4224 |
| 4 | `payment_mode_cod` | 0.4122 |
| 5 | `promo_used` | 0.2508 |

### Local Explanations & Additivity Verification (3 Test Orders)

#### Highest Predicted Risk (`order_id=106784`, actual `cancelled=1`, predicted risk `0.9573`)

- **Base value (expected log-odds margin):** `0.124833`
- **Sum of SHAP values:** `+2.985161`
- **Additivity check (`base + sum(SHAP)` vs `predict(output_margin=True)`):** `3.109993` vs `3.109992` (abs diff = `1.58e-06 < 1e-4`)

| Feature | Transformed Value | SHAP Contribution (log-odds) |
| --- | ---: | ---: |
| `distance_km` | 2.4410 | +0.8752 |
| `payment_mode_cod` | 1.0000 | +0.6556 |
| `rider_load` | 1.4282 | +0.5040 |

- **Operations Interpretation:** Order `106784` (Mumbai, `payment_mode=cod`, `weather=nan`, `distance_km=10.77`) has weighted XGBoost risk `95.7%` mainly because `distance_km` (increases log-odds by `+0.875`), `payment_mode_cod` (increases log-odds by `+0.656`), `rider_load` (increases log-odds by `+0.504`), so operations should prioritise this order for a proactive INR 15 confirmation call before rider dispatch.

#### Median Predicted Risk (`order_id=110620`, actual `cancelled=0`, predicted risk `0.2483`)

- **Base value (expected log-odds margin):** `0.124833`
- **Sum of SHAP values:** `-1.232489`
- **Additivity check (`base + sum(SHAP)` vs `predict(output_margin=True)`):** `-1.107656` vs `-1.107656` (abs diff = `2.29e-07 < 1e-4`)

| Feature | Transformed Value | SHAP Contribution (log-odds) |
| --- | ---: | ---: |
| `promo_used` | 1.5380 | -0.7081 |
| `order_value_inr` | 0.1321 | +0.4596 |
| `payment_mode_cod` | 0.0000 | -0.3756 |

- **Operations Interpretation:** Order `110620` (Delhi, `payment_mode=card`, `weather=clear`, `distance_km=4.64`) has weighted XGBoost risk `24.8%` mainly because `promo_used` (reduces log-odds by `-0.708`), `order_value_inr` (increases log-odds by `+0.460`), `payment_mode_cod` (reduces log-odds by `-0.376`), so operations should monitor it as a borderline/typical-risk order (note XGBoost probabilities reflect `scale_pos_weight=14.28`).

#### Lowest Predicted Risk (`order_id=104266`, actual `cancelled=0`, predicted risk `0.0062`)

- **Base value (expected log-odds margin):** `0.124833`
- **Sum of SHAP values:** `-5.209749`
- **Additivity check (`base + sum(SHAP)` vs `predict(output_margin=True)`):** `-5.084916` vs `-5.084915` (abs diff = `1.45e-06 < 1e-4`)

| Feature | Transformed Value | SHAP Contribution (log-odds) |
| --- | ---: | ---: |
| `rider_load` | -1.4172 | -1.2059 |
| `avg_prep_min` | 2.4363 | -1.1155 |
| `promo_used` | 1.5380 | -0.7750 |

- **Operations Interpretation:** Order `104266` (Delhi, `payment_mode=wallet`, `weather=clear`, `distance_km=nan`) has weighted XGBoost risk `0.6%` mainly because `rider_load` (reduces log-odds by `-1.206`), `avg_prep_min` (reduces log-odds by `-1.115`), `promo_used` (reduces log-odds by `-0.775`), so operations should process normally without spending on a confirmation call.

## 8. Saved Artefacts

- **Saved Pipeline:** `models/cancel_pipeline.joblib` (first step: `FunctionTransformer(build_features, kw_args={'freq_counts': freq_counts})`, serialized with `joblib.dump(..., compress=3)`).
- **File Size:** **`0.003` MB** (`3,523` bytes — under 25 MB).
- **SHA-256 Checksum:** `51bded02cf4975ecaf727bfa1fa3821be8a9d71af86d0370f5683c22ecfb168b`
- **Reload Verification (5 rows of `data/test.csv`):** Predicted `P(cancelled=1)` = `[0.0192, 0.198, 0.0117, 0.0073, 0.5329]`.
- **Saved Threshold Config:** `models/cancel_threshold.json`.
- **Security Note:** Never load `.joblib` / `pickle` files from an untrusted source.
