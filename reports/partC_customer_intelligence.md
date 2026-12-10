# Part C — Customer Segmentation, Anomaly Detection & Restaurant Recommendation

## 1. Customer Segmentation (K-Means, K = 2 to 7)

The four behavioural columns of `data/raw/customers.csv` (`monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`; `n = 1,800` customers) were standardised with `StandardScaler` and clustered with `KMeans(n_init=10, random_state=42)` for `K = 2..7`. The Dunn index was computed from its exact definition as the minimum Euclidean distance between any two points in different clusters divided by the maximum Euclidean distance between any two points in the same cluster (in the standardised space).

| K | WCSS (Inertia) | Min Inter-Cluster Dist | Max Intra-Cluster Dist | Dunn Index |
| ---: | ---: | ---: | ---: | ---: |
| 2 | 3587.0425 | 1.027620 | 5.904245 | 0.174048 |
| 3 | 900.6426 | 1.027620 | 3.075028 | 0.334182 |
| 4 | 811.7905 | 0.033340 | 3.075028 | 0.010842 |
| 5 | 741.7513 | 0.033340 | 2.421254 | 0.013770 |
| 6 | 702.1487 | 0.068196 | 2.421254 | 0.028165 |
| 7 | 667.2131 | 0.068196 | 2.421254 | 0.028165 |

**Elbow Reading & Chosen K (`K = 3`):** WCSS drops precipitously by **74.9%** from `K = 2` (`3,587.0425`) to `K = 3` (`900.6426`), after which marginal reductions flatten to small steps (`88.85` to `K = 4`, then `35–70` per step through `K = 7`), forming a sharp elbow at **`K = 3`**. Simultaneously, the Dunn index peaks at **`K = 3`** (`0.334182` — nearly double `K = 2`'s `0.174048`) before collapsing more than tenfold to `0.010842–0.028165` for `K = 4..7` as cohesive clusters are artificially split. Both WCSS and Dunn index unambiguously select **`K = 3`**.

## 2. Segment Profiles & PCA Dimensionality Reduction

### Segment Profiles (Unscaled Means, K = 3)

| Cluster | Business Name | Size | Monthly Orders | Avg Order Value (INR) | Promo Share | Late-Night Share | Recommended Action |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | --- |
| 0 | High-Value Night Owls | 338 | 5.08 | 647.27 | 0.1501 | 0.4016 | Guarantee late-night courier availability (11 pm-2 am) and offer priority kitchen dispatch or curated combo bundles for high-ticket dinners. |
| 1 | Occasional Budget Diners | 842 | 3.06 | 280.62 | 0.1008 | 0.0545 | Run reactivation nudges (2-week inactivity triggers and first-order-back micro-vouchers) to increase monthly order frequency. |
| 2 | Frequent Deal Hunters | 620 | 9.01 | 421.31 | 0.4508 | 0.0974 | Target with loyalty tier retention and minimum-order promo thresholds (e.g., free delivery above INR 450) to lift basket value while protecting margin. |

### PCA on the Four Standardised Features

| Component | Explained Variance Ratio | Variance (%) | Cumulative Variance (%) |
| --- | ---: | ---: | ---: |
| PC1 | 0.534105 | 53.41% | 53.41% |
| PC2 | 0.404573 | 40.46% | 93.87% |
| PC3 | 0.033699 | 3.37% | 97.24% |
| PC4 | 0.027622 | 2.76% | 100.00% |

- **Sum of Explained-Variance Ratios:** `1.000000000000` (equals `1.0` within `< 1e-6`).
- **Components Needed for >= 95% Variance:** **`3` components** (2 components capture `93.87%`, just below `95%`; adding PC3 reaches `97.24%`).

### 2D PCA Coordinates of Cluster Centroids

| Cluster | Business Name | PC1 | PC2 |
| ---: | --- | ---: | ---: |
| 0 | High-Value Night Owls | 1.433960 | 2.230463 |
| 1 | Occasional Budget Diners | -1.510578 | 0.039807 |
| 2 | Frequent Deal Hunters | 1.269723 | -1.270023 |

**PCA Limitation:** PCA constructs purely linear combinations of the standardised features oriented along directions of maximum global variance, so it discards the remaining `6.13%` of variance in PC3–PC4 and cannot capture non-linear relationships or guarantee that cluster-separating structure is preserved in 2D. Additionally, each principal component blends all four behavioural variables with mixed signs, making the projected axes less directly actionable for business stakeholders than the original unscaled segment means.

## 3. Anomaly Detection on Cleaned Orders

Combined `data/train.csv` and `data/test.csv` (`11,960` cleaned orders; missing numeric values imputed with the combined column median) and scored against `data/raw/anomaly_truth.csv` (`120` ground-truth anomalous orders). On combined `order_value_inr`, mean = `1019.23` INR, std = `2721.37` INR (`|z| > 3` upper cutoff = `9183.34` INR), and IQR fences = `[-583.50, 2052.50]` INR.

| Method | Flagged Count | True Positives | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Z-score (`|z| > 3` on `order_value_inr`) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| IQR rule (`1.5 * IQR` on `order_value_inr`) | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| Isolation Forest (`contamination=0.01`, 5 features) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

## 4. Isolation Forest Contamination Sensitivity & Deployment Decision

| Contamination | Flagged Count | True Positives | Precision | Recall | F1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.010 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| 0.020 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

Judging from the table, I would deploy the **z-score rule (`|z| > 3`)**, which achieves the highest F1 (`1.0000`, `120/120` true positives, `0` false positives) ahead of Isolation Forest at `0.01` (`F1 = 0.9750`) and IQR (`F1 = 0.8696`). A z-score rule fails under strong skew and masking, where extreme outliers inflate the mean and standard deviation so far that anomalies fall below `|z| = 3`. Strong right skew is present here (Part A `order_value_inr` skewness = `10.5778`), inflating the `|z| > 3` cutoff to `9,183.34` INR; however, full masking does not occur because only 1% of orders are anomalous and all start at `14,264` INR versus `2,738` INR max normal, yielding perfect recall in our table.

## 5. Item-Based Collaborative Filtering (`interactions.csv`)

- **Dataset & Sparsity:** `19,694` ratings across `2,996` active users and `80` restaurants (`239,680` cells), giving matrix sparsity = **`0.917832` (`91.78%`)** (or `0.917942` / `91.79%` across the full `3,000 x 80` rating panel).
- **Train/Test Split (80/20, `random_state=42`):** `15,755` training ratings, `3,939` held-out test ratings; global training mean = `2.938432`.
- **Neighbour & Prediction Rule:** User ratings are mean-centred using each user's training mean; item-item cosine similarity is computed over the mean-centred restaurant columns (unrated = `0`). For user `u` and restaurant `i`, keep up to **10** restaurants rated by `u` with positive similarity to `i` (ties broken by smaller `restaurant_id`), and predict `mean(u) + sum(sim * centred_rating) / sum(|sim|)` (falling back to `mean(u)` if no positive-similarity neighbour exists, or global training mean if `u` has no training ratings).

| Predictor | Test RMSE |
| --- | ---: |
| (i) Global-mean predictor | 1.175105 |
| (ii) Item-based collaborative filter (top-10 positive cosine) | 1.005450 |

**RMSE Comparison & Sparsity Effect:** The **item-based collaborative filter** achieves lower test RMSE (`1.005450` vs `1.175105`, a `14.44%` reduction). Even at `91.78%` sparsity (~`6.6` ratings per user on average across `80` restaurants), item-item overlap across `2,996` users is dense enough to learn stable cuisine/taste similarities between restaurants and combine each user's baseline rating offset with neighbour preferences, beating a single global constant.

### Top 5 Recommended Restaurants After Full Refit on `interactions.csv`

Refitted user means and item-item similarities on 100% of `interactions.csv`, excluding restaurants already rated by each user, and ranking by predicted rating rounded to 6 decimals descending (ties broken by smaller `restaurant_id`):

| User ID | Rated Count | User Mean | Rank | Restaurant ID | Predicted Rating |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 7 | 2.1429 | 1 | 71 | 2.469076 |
| 1 | 7 | 2.1429 | 2 | 58 | 2.343936 |
| 1 | 7 | 2.1429 | 3 | 56 | 2.288605 |
| 1 | 7 | 2.1429 | 4 | 46 | 2.282392 |
| 1 | 7 | 2.1429 | 5 | 6 | 2.278685 |
| 2 | 6 | 3.0000 | 1 | 42 | 4.781524 |
| 2 | 6 | 3.0000 | 2 | 68 | 4.723649 |
| 2 | 6 | 3.0000 | 3 | 10 | 4.698831 |
| 2 | 6 | 3.0000 | 4 | 8 | 4.680101 |
| 2 | 6 | 3.0000 | 5 | 59 | 4.644614 |
| 3 | 3 | 2.6667 | 1 | 1 | 4.000000 |
| 3 | 3 | 2.6667 | 2 | 11 | 4.000000 |
| 3 | 3 | 2.6667 | 3 | 12 | 4.000000 |
| 3 | 3 | 2.6667 | 4 | 13 | 4.000000 |
| 3 | 3 | 2.6667 | 5 | 14 | 4.000000 |
