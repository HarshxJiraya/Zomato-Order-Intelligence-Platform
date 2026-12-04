# Zomato Order Intelligence Platform

End-to-end order intelligence platform built on synthetic Zomato-style delivery, restaurant, customer, support ticket, and help-center datasets.

## Repository Layout

- `data/raw/` — Immutable raw synthetic datasets and the data generation script (`dataCreation.py`).
- `data/` — Part A train/test splits (`train.csv`, `test.csv`) and training-imputed splits (`train_imputed.csv`, `test_imputed.csv`).
- `src/` — Reusable data cleaning and feature modules (`src/cleaning.py`).
- `scripts/` — Executable pipeline scripts (`scripts/partA_clean_and_audit.py`).
- `reports/` — Generated audit and statistical reports (`reports/partA_data_audit.md`).

## Data Dictionary

### `data/raw/orders.csv` (raw) / `data/train.csv`, `data/test.csv` (cleaned & split)

| Column | Type | Description | Notes / Constraints |
| --- | --- | --- | --- |
| `order_id` | int | Unique identifier for each order | Range `100001`–`112000`; 400 exact duplicate rows exist in raw file |
| `customer_id` | int | Foreign key referencing `customers.csv` | Range `1`–`1800` |
| `restaurant_id` | int | Foreign key referencing `restaurants.csv` | Range `1`–`240` |
| `order_ts` | datetime | Timestamp when the order was placed | Window `2026-01-01 00:00` to `2026-04-30 23:59`; raw has mixed `%Y-%m-%d %H:%M` and `%d/%m/%Y %H:%M` |
| `city` | string | Delivery city name | Standardised to `Bengaluru`, `Mumbai`, `Delhi`, `Hyderabad`, `Pune` |
| `items` | int | Number of items in the order | At least `1` after cleaning (`0` removed); anomalous baskets have `25`–`39` |
| `order_value_inr` | float | Total order value in Indian Rupees (INR) | Raw contains `"INR 1,240"` formatted strings; anomalous baskets up to `40000` |
| `distance_km` | float | Delivery distance in kilometres | Positive where present; ~4% missing in raw, `-1.0` removed during cleaning |
| `prep_time_min` | float | Kitchen preparation time in minutes | ~3% missing in raw |
| `rider_load` | float | Concurrent orders assigned to rider | ~3% missing in raw |
| `weather` | string | Weather condition at order time | `clear`, `rain`, or `heavy_rain`; `"NA"` strings converted to missing during cleaning |
| `payment_mode` | string | Payment method used | `upi`, `card`, `cod`, or `wallet` |
| `promo_used` | int | Whether a promotional code was applied | Binary (`0` or `1`) |
| `delivery_time_min` | float | Actual delivery time in minutes | Minimum `8.0` minutes |
| `cancelled` | int | Target indicator for order cancellation | Binary (`0` or `1`); used for stratified train/test splitting |
| `refund_issued` | int | Whether a refund was issued | Binary (`0` or `1`); intentionally leaky with respect to `cancelled` |
| `is_value_outlier` | int | Training-IQR outlier flag on `order_value_inr` | Added in `train.csv` / `test.csv` (`0` or `1`); rows are flagged, not removed |

### Other Dataset Files

- `data/raw/dataCreation.py` — Deterministic (`seed=2026`) Python generator script that created all raw synthetic datasets.
- `data/raw/restaurants.csv` — 240 restaurant profiles (`restaurant_id`, `cuisine`, `rating`, `avg_prep_min`, `price_tier`).
- `data/raw/customers.csv` — 1,800 customer profiles across 3 latent ordering segments (`customer_id`, `city`, `monthly_orders`, `avg_order_value_inr`, `promo_share`, `late_night_share`).
- `data/raw/interactions.csv` — 19,694 sparse user–restaurant ratings (`user_id`, `restaurant_id`, `rating`) across 3,000 users and 80 restaurants (`user_id` is independent of `customers.csv`).
- `data/raw/tickets.csv` — 600 customer support tickets (`ticket_id`, `text`, `category`) spanning 6 support categories.
- `data/raw/anomaly_truth.csv` — Ground-truth `order_id` list of the 120 injected high-value/high-item anomalous orders.
- `data/raw/help_center.json` — 18 Zomato-style policy documents (`doc_id`, `text`) for retrieval-augmented QA.
- `data/raw/golden_set.json` — 16 evaluation question-to-document pairs (`question`, `expected_doc_id`) against `help_center.json`.
- `data/train.csv` — Stratified 80% training split of cleaned orders with `is_value_outlier` flag and un-imputed missing values.
- `data/test.csv` — Stratified 20% held-out test split of cleaned orders with `is_value_outlier` flag and un-imputed missing values.
- `data/train_imputed.csv` — Training split with missing numeric values filled by training medians and `weather` filled by training mode.
- `data/test_imputed.csv` — Test split with missing values filled using statistics learned strictly from the training split.
