# Model Card: Cancellation-Risk Classifier

## Model Details

- **Model Name:** Cancellation-Risk Logistic Regression (`models/cancel_pipeline.joblib`)
- **Model Type:** Scikit-learn `Pipeline` with `FunctionTransformer(build_features, kw_args={"freq_counts": ...})`, `ColumnTransformer` (`SimpleImputer` + `StandardScaler` / `OneHotEncoder(drop="first", handle_unknown="ignore")`), and `LogisticRegression(max_iter=1000, random_state=42)`.
- **Decision Threshold:** `0.10` (saved in `models/cancel_threshold.json`, derived by minimizing out-of-fold expected cost with `FN = 120 INR` and `FP = 15 INR`).
- **Version / Digest:** `cancel-logisticregression-51bded02cf49` (SHA-256: `51bded02cf4975ecaf727bfa1fa3821be8a9d71af86d0370f5683c22ecfb168b`, size `3,523` bytes).
- **Challenger Rejected:** PyTorch `CancelMLP` (`models/cancel_mlp.pt`, test PR-AUC `0.2925`, cost `5,882.11` INR/1k) was rejected in favour of Logistic Regression (`0.3308` PR-AUC, `5,392.98` INR/1k).

## Intended Use & Scope

- **Primary Intended Use:** Pre-dispatch risk scoring (`POST /predict/cancel-risk`) to route orders across three supportive intervention tiers: automated processing (`p < 0.10`), proactive confirmation message (`0.10 <= p < 0.40`), and human support call (`p >= 0.40`).
- **Out-of-Scope Uses:** Automated order rejection, blocking Cash-on-Delivery (COD) access without human review, or punitive customer account actions.

## Training Data & Leakage Controls

- **Training Split:** `data/train.csv` (`9,568` orders: `8,942` negative, `626` positive = `6.5426%` positive rate).
- **Evaluation Split:** `data/test.csv` (`2,392` orders: `2,235` negative, `157` positive = `6.5635%` positive rate).
- **Leakage Controls:** Excluded post-order outcomes `refund_issued` (which inflated ROC-AUC to `0.9978` in the Part B leakage audit), `delivery_time_min`, and `prep_time_min`.

## Quantitative Evaluation

### Overall Held-Out Test Performance (`n = 2,392`)

| Metric / Operating Point | Value | Notes |
| --- | ---: | --- |
| PR-AUC (Average Precision) | 0.3308 | `5.04x` no-skill positive rate (`0.0656`) |
| ROC-AUC | 0.8042 | — |
| At Cost-Tuned Threshold (`0.10`) | Prec `0.2130`, Rec `0.5860`, F1 `0.3124` | Cost: `5,392.98` INR / 1,000 orders (`TN=1895, FP=340, FN=65, TP=92`) |
| At Default Threshold (`0.50`) | Prec `0.6500`, Rec `0.0828`, F1 `0.1469` | Cost: `7,267.98` INR / 1,000 orders (`TN=2228, FP=7, FN=144, TP=13`) |

### Fairness Breakdown by City (`data/test.csv`, Threshold `0.10`)

| City | Orders (`N`) | Actual Positives | Selection Rate | TPR (Recall) | FPR | Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bengaluru | 518 | 33 | 0.1815 | 0.5152 | 0.1588 | 0.1809 |
| Delhi | 450 | 25 | 0.1467 | 0.5200 | 0.1247 | 0.1970 |
| Hyderabad | 426 | 29 | 0.1761 | 0.6897 | 0.1385 | 0.2667 |
| Mumbai | 525 | 29 | 0.2248 | 0.6552 | 0.1996 | 0.1610 |
| Pune | 473 | 41 | 0.1670 | 0.5610 | 0.1296 | 0.2911 |

- **Aggregate Disparity Measures:** Demographic Parity Difference = `0.0781`; Equal Opportunity Difference = `0.1745`; Selection Ratio (`min / max`) = `0.6525` (**flagged `< 0.80`**).

## Limitations & Ethical Considerations

- **Low Positive Sample Variance:** Each city has only `25–41` cancelled orders in the test set, making per-city TPR (`±12–17%` for 4–5 orders) and selection ratios sensitive to small-sample noise.
- **Disparate Selection Ratio (`0.6525`):** Mumbai's selection rate (`22.48%`) exceeds Delhi's (`14.67%`), failing the 4/5ths (`0.80`) heuristic. Because flagging triggers supportive confirmation rather than denial of service, the harm of false positives is low (extra confirmation UX), whereas withholding flags in higher-risk slices risks missed cancellations.
- **Low Precision at `0.10` (`21.3%`):** Roughly 4 in 5 flagged orders will not cancel; therefore, live human calls must be restricted to the high-confidence tier (`p >= 0.40`, precision `~47–60%`), while medium-risk orders (`0.10 <= p < 0.40`) receive low-friction automated confirmations.
- **Drift Sensitivity:** A surge in `heavy_rain` or `distance_km` shifts predicted probabilities upward, inflating the `cancel_flag_gauge` and requiring periodic threshold and recalibration review.
