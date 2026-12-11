# Part E — Serving, MLOps, Monitoring & Responsible AI

## 1. FastAPI Serving & Training-Serving Parity

The production service in [app/main.py](../app/main.py) wraps all three capabilities behind Pydantic-validated HTTP endpoints, loading models once at startup via FastAPI `lifespan` using [src/serving.py](../src/serving.py):

| Endpoint | Method | Behaviour & Guarantees |
| --- | --- | --- |
| `/` | `GET` | Returns welcome message and endpoint directory. |
| `/health` | `GET` | Returns `{"status": "ok"}` for liveness probes. |
| `/info` | `GET` | Returns model names, SHA-256 versions, saved cancellation threshold (`0.10`), and feature lists. |
| `/metrics` | `GET` | Returns monitoring counters, cancel-risk gauge, and latency percentiles. |
| `/predict/eta` | `POST` | Validates order-time payload (`items >= 1`, `weather` in `{clear, rain, heavy_rain}`, etc.) and returns `eta_minutes` and `model_version`. |
| `/predict/cancel-risk` | `POST` | Returns `cancel_probability`, `flag` (`prob >= 0.10`), `threshold`, and `model_version`. |
| `/support/ask` | `POST` | Runs Part D harmful-content filter, two-level prompt-injection guard, ChromaDB+cross-encoder retrieval with dense cosine threshold (`0.25`), and output PII/domain sanitization, returning `answer`, `refused`, `sources`, and `guardrail_decisions`. |

**Eliminating Training-Serving Skew:** Both saved pipelines (`models/eta_pipeline.joblib` and `models/cancel_pipeline.joblib`) embed `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})` as step 0, so the training-set `restaurant_id` frequency dictionary lives inside the serialized pipeline and is never recomputed from live request data. In [tests/api_checks.py](../tests/api_checks.py), `with TestClient(app) as client:` confirms `200` on all endpoints, `422` on invalid inputs (`items=0`, `weather="snow"`), refusal on prompt injection, and exact parity (`max diff = 0.00e+00` for ETA, `<= 8.33e-17` for cancel probability) against the offline pipelines across five complete rows of `data/test.csv`. Full run logs are recorded in [docs/verification_log.md](../docs/verification_log.md).

---

## 2. Packaging & Containerisation

- **Pinned Dependencies ([requirements.txt](../requirements.txt)):** Pins exact runtime dependencies (`fastapi==0.162.5`, `uvicorn==0.54.0`, `pydantic==2.14.4`, `scikit-learn==1.7.2`, `torch==2.14.1+cpu`, `transformers==5.20.2`, `sentence-transformers==6.3.0`, `chromadb==1.5.9`, etc.) with `--extra-index-url https://download.pytorch.org/whl/cpu` at the top so Linux builds pull the CPU PyTorch wheel instead of multi-gigabyte CUDA libraries.
- **Ignore Files ([.gitignore](../.gitignore), [.dockerignore](../.dockerignore)):** Excludes `__pycache__/`, virtual environments (`.venv/`, `venv/`, `env/`), `chroma_db/`, and `logs/predictions.jsonl` from version control and Docker build contexts while retaining `models/` and `data/raw/restaurants.csv` needed by `build_features`.
- **Container Image ([Dockerfile](../Dockerfile)):** Uses `python:3.10-slim`, sets `WORKDIR /app`, copies and installs `requirements.txt` before copying source/models so dependency layers remain cached, exposes port `8000`, and runs `uvicorn app.main:app --host 0.0.0.0 --port 8000`.
- **Container Verification Status:** Docker Desktop's daemon was not running in this environment (`open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified`), so `uvicorn app.main:app --host 127.0.0.1 --port 8000` was started locally and verified to return `{"status":"ok"}` on `GET /health`. In a bare container without `chroma_db/` (rebuilt via `scripts/partD_build_index.py`) or HuggingFace model caches, `POST /support/ask` fails closed and returns `"I don't have information about that. Please contact support."` with `"refused": true`.

---

## 3. Release Gates (`mlops/pipeline_gates.py`)

Three automated gates block model promotion with a non-zero exit code when invariants fail:

1. **Data-Quality Gate (`data/train.csv`):** Verifies zero NaNs remain after pipeline imputation, exact feature counts (`19` engineered -> `30` preprocessed columns), strictly binary `cancelled` target `{0, 1}`, no constant raw or engineered features, and minority-class share `>= 5%` (measured `6.5426%`).
2. **Model Gate:** Verifies ETA test RMSE is at least 30% below the training-mean baseline (`5.5831 <= 10.3247`, `62.15%` reduction), cancel-risk PR-AUC is at least twice the positive rate (`0.3308 >= 0.1313`), and predictions contain zero NaNs.
3. **Output Gate:** Verifies cancel-risk labels lie strictly in `{0, 1}` and all ETA predictions are strictly positive (`min = 21.9595` min).

The `5%` minority-class share threshold is exposed via `--min-minority-share` so teams can relax it for naturally rare events (such as 0.5–2% fraud or severe delivery incidents) without disabling constant-target and schema checks. Both passing (`exit 0`) and deliberately failing (`items=1` constant copy, `exit 1`) runs are logged in [docs/verification_log.md](../docs/verification_log.md).

---

## 4. Structured Logging & Latency Monitoring (`mlops/monitoring.py`)

Every prediction request writes a single JSONL record to `logs/predictions.jsonl` containing only `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms` (never raw request bodies, personal data, or entity IDs). `PredictionMonitor` maintains in-memory counters (`total_predictions`, `total_errors`), a sliding-window gauge (share of last 100 cancel-risk predictions flagged), and latency percentiles.

Across **200 simulated requests** (`100` `/predict/eta` + `100` `/predict/cancel-risk`) via `scripts/partE_simulate_traffic.py` (`total_errors = 0`, cancel-risk last-100 flagged gauge = `0.2800`):

| Latency Statistic | Value (ms) |
| --- | ---: |
| Mean | 43.684 |
| **P50 (Median)** | **39.309** |
| **P95** | **47.004** |
| **P99** | **53.528** |

**Why P99 matters more than the average:** Tail latency at the 99th percentile captures sporadic worst-case stalls (GC pauses, lock contention, or upstream timeouts) that directly trigger checkout SLA failures for high-volume traffic even when the mean looks fast. Twenty sample log lines are pasted in [docs/verification_log.md](../docs/verification_log.md).

---

## 5. Drift Detection (`mlops/drift.py`)

Using `data/train.csv` (`9,568` rows, `193` missing `weather`) as the reference, `mlops/drift.py` evaluates two-sample KS tests and quantile-binned PSI (up to 10 bins with duplicate edges dropped and `1e-4` added to empty bins) across six numeric inputs (ignoring NaNs, marking `prep_time_min` as `"not a model feature"` per the Part B leakage register) plus four-category `weather` PSI (`clear`, `rain`, `heavy_rain`, `missing`).

### (a) Reference (`data/train.csv`) vs Unshifted Test (`data/test.csv`, `n = 2,392`, `46` missing `weather`)

| Input | Role | Bins | KS Stat | KS p-value | PSI | Flag |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `items` | Model feature | 6 | 0.0080 | `9.9962e-01` | 0.0007 | No drift |
| `order_value_inr` | Model feature | 10 | 0.0133 | `8.8611e-01` | 0.0017 | No drift |
| `distance_km` | Model feature | 10 | 0.0142 | `8.4707e-01` | 0.0031 | No drift |
| `prep_time_min` | Not a model feature | 10 | 0.0144 | `8.3238e-01` | 0.0030 | No drift |
| `rider_load` | Model feature | 5 | 0.0048 | `1.0000e+00` | 0.0009 | No drift |
| `promo_used` | Model feature | 1 | 0.0080 | `9.9962e-01` | 0.0000 | No drift |
| `weather` | Model feature (4 categories) | 4 | — | — | 0.0007 | No drift |

### (b) Reference (`data/train.csv`) vs Shifted Test (`distance_km + 4`, `heavy_rain` `184 -> 598/2,392 = 25.00%` via `414` relabelled rows, seed `42`)

| Input | Role | Bins | KS Stat | KS p-value | PSI | Flag |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `items` | Model feature | 6 | 0.0080 | `9.9962e-01` | 0.0007 | No drift |
| `order_value_inr` | Model feature | 10 | 0.0133 | `8.8611e-01` | 0.0017 | No drift |
| `distance_km` | Model feature | 10 | 0.6178 | `3.4091e-321` | **4.8945** | **Significant drift** |
| `prep_time_min` | Not a model feature | 10 | 0.0144 | `8.3238e-01` | 0.0030 | No drift |
| `rider_load` | Model feature | 5 | 0.0048 | `1.0000e+00` | 0.0009 | No drift |
| `promo_used` | Model feature | 1 | 0.0080 | `9.9962e-01` | 0.0000 | No drift |
| `weather` | Model feature (4 categories) | 4 | — | — | **0.2326** | **Significant drift** |

- **Bin Collapse Note:** Because `promo_used` is binary (`~70%` `0`, `~30%` `1`), decile edges collapse to `[0.0, 1.0]` (`1` bin), making its quantile PSI `0.0` by definition; discrete `items` and `rider_load` similarly collapse to `6` and `5` bins respectively.
- **Retraining Rule:** Trigger an automated retraining and threshold-recalibration pipeline whenever any active model feature exhibits significant drift (`PSI > 0.2`) or when two or more active model features remain in the monitor band (`0.1 <= PSI <= 0.2`) alongside a `>= 20%` shift in the rolling cancel-flag gauge across two consecutive weekly windows. Candidate models are only promoted if they pass all three gates in `mlops/pipeline_gates.py` on the refreshed labelled slice.

---

## 6. Responsible AI (`scripts/partE_responsible_ai.py`)

### (i) Fairness Across Cities (`data/test.csv`, Threshold `0.10`)

| City | Orders (`N`) | Positives | Selection Rate | TPR (Recall) | FPR | Precision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Bengaluru | 518 | 33 | 0.1815 | 0.5152 | 0.1588 | 0.1809 |
| Delhi | 450 | 25 | 0.1467 | 0.5200 | 0.1247 | 0.1970 |
| Hyderabad | 426 | 29 | 0.1761 | 0.6897 | 0.1385 | 0.2667 |
| Mumbai | 525 | 29 | 0.2248 | 0.6552 | 0.1996 | 0.1610 |
| Pune | 473 | 41 | 0.1670 | 0.5610 | 0.1296 | 0.2911 |

- **Demographic Parity Difference (`max - min` selection rate):** `0.0781` (`0.2248 - 0.1467`).
- **Equal-Opportunity Difference (`max - min` TPR):** `0.1745` (`0.6897 - 0.5152`).
- **Selection Ratio (`min / max` selection rate):** **`0.6525`** (**flagged `< 0.80`** under the 4/5ths adverse-impact rule).
- **Honest Interpretation:** With only `25–41` positive cancellations per city in `data/test.csv`, each 3–5 order difference swings city TPR by `12–17` percentage points, so point differences carry substantial sampling variance. Even so, Mumbai (`22.48%` selection rate) is flagged roughly `1.53x` as often as Delhi (`14.67%`), driven by differences in order mix (weather, distance, and COD rates); because flagging triggers a *supportive* confirmation rather than service denial, the harm of over-flagging is minor notification friction rather than exclusion.
- **Proposed Mitigation & Trade-off:** Apply city-stratified probability calibration or city-specific thresholds to bring `selection_ratio >= 0.80`; the trade-off is higher expected business cost (`INR`) from either missing true cancellations in higher-risk cities or raising false-positive outreach in lower-risk cities, plus greater threshold estimation variance on small per-city positive counts.

### (ii) Privacy Classification & Logging Policy

Every column/key across all six generated CSV files and two JSON files in `data/raw/` (plus `is_value_outlier` added in `data/train.csv` and `data/test.csv`):

| File | Column / Key | Classification | Rationale |
| --- | --- | --- | --- |
| `restaurants.csv` | `restaurant_id` | Direct identifier | Unique partner key (`1..240`) linking orders and ratings. |
| `restaurants.csv` | `cuisine` | Non-identifying | Coarse 6-value food category. |
| `restaurants.csv` | `rating` | Quasi-identifier | Together with cuisine/prep time narrows down specific partners. |
| `restaurants.csv` | `avg_prep_min` | Quasi-identifier | Restaurant-level operational signature. |
| `restaurants.csv` | `price_tier` | Non-identifying | Coarse 3-level price tier. |
| `customers.csv` | `customer_id` | Direct identifier | Unique customer key (`1..1800`). |
| `customers.csv` | `city` | Quasi-identifier | Coarse geographic attribute aiding linkage. |
| `customers.csv` | `monthly_orders` | Quasi-identifier | Behavioural frequency profile. |
| `customers.csv` | `avg_order_value_inr` | Quasi-identifier | Behavioural spend signature. |
| `customers.csv` | `promo_share` | Quasi-identifier | Behavioural discount-usage signature. |
| `customers.csv` | `late_night_share` | Quasi-identifier | Temporal ordering habit. |
| `orders.csv` | `order_id` | Direct identifier | Unique transaction key (`100001..112000`). |
| `orders.csv` | `customer_id` | Direct identifier | Foreign key identifying the ordering customer. |
| `orders.csv` | `restaurant_id` | Direct identifier | Foreign key identifying the restaurant partner. |
| `orders.csv` | `order_ts` | Quasi-identifier | Exact minute-level timestamp enabling linkage. |
| `orders.csv` | `city` | Quasi-identifier | Delivery city narrowing geographic scope. |
| `orders.csv` | `items` | Quasi-identifier | Basket size (especially anomalous baskets `25–39`). |
| `orders.csv` | `order_value_inr` | Quasi-identifier | Exact spend value aiding transaction matching. |
| `orders.csv` | `distance_km` | Quasi-identifier | Two-decimal distance proxying customer location radius. |
| `orders.csv` | `prep_time_min` | Non-identifying | Kitchen preparation duration. |
| `orders.csv` | `rider_load` | Non-identifying | Fleet concurrency count at dispatch. |
| `orders.csv` | `weather` | Non-identifying | Macro environmental condition (`clear`/`rain`/`heavy_rain`). |
| `orders.csv` | `payment_mode` | Quasi-identifier | Payment preference narrowing customer cohort. |
| `orders.csv` | `promo_used` | Non-identifying | Binary promotion indicator. |
| `orders.csv` | `delivery_time_min` | Non-identifying | Total delivery duration outcome. |
| `orders.csv` | `cancelled` | Non-identifying | Binary cancellation outcome. |
| `orders.csv` | `refund_issued` | Non-identifying | Binary post-order refund outcome. |
| `anomaly_truth.csv` | `order_id` | Direct identifier | Exact order ID of ground-truth anomalous orders. |
| `interactions.csv` | `user_id` | Direct identifier | Unique panel user ID (`1..3000`). |
| `interactions.csv` | `restaurant_id` | Direct identifier | Foreign key to rated restaurant. |
| `interactions.csv` | `rating` | Non-identifying | Integer 1–5 score when isolated from user history. |
| `tickets.csv` | `ticket_id` | Direct identifier | Unique support ticket ID (`1..600`). |
| `tickets.csv` | `text` | Quasi-identifier | Unstructured complaint text that can carry incidental PII in production. |
| `tickets.csv` | `category` | Non-identifying | 6-class support triage category. |
| `help_center.json` | `doc_id` | Non-identifying | Public policy document identifier (`ZPOL-*`). |
| `help_center.json` | `text` | Non-identifying | Public Zomato-style policy prose. |
| `golden_set.json` | `question` | Non-identifying | Synthetic benchmark evaluation question. |
| `golden_set.json` | `expected_doc_id` | Non-identifying | Expected policy document reference. |

*(Note: `data/train.csv` and `data/test.csv` inherit all `orders.csv` columns plus `is_value_outlier`, which is Non-identifying.)*

- **Pseudonymisation vs Anonymisation:** Pseudonymisation replaces direct identifiers with reversible tokens or keyed hashes so records remain linkable to an individual by anyone holding the secret key, whereas anonymisation irreversibly strips or generalises identifying attributes so individuals can no longer be re-identified by any reasonably likely means.
- **Logging Decision:** Prediction logs (`logs/predictions.jsonl`) store **no identifiers at all** (not even pseudonymised `order_id` or `customer_id`, nor raw request payloads), because operational monitoring only requires aggregate latency, model version, prediction distribution, and flag rates; omitting all IDs eliminates key-management overhead and re-identification risk while keeping any per-order audit joins inside the secured transactional database.

### (iii) Model Cards, Decision Records & Risk Register

- [docs/model_card_eta.md](../docs/model_card_eta.md)
- [docs/model_card_cancel_risk.md](../docs/model_card_cancel_risk.md)
- [docs/decisions.md](../docs/decisions.md)

### (iv) Human Oversight Policy (Derived from Part B Stage 2 Cost Sweep)

From the Part B Stage 2 cost formulation (`FN = 120 INR`, `FP = 15 INR`), the training out-of-fold sweep reaches minimum total cost at `threshold = 0.10` (`5,689.28 INR / 1,000` OOF; `5,392.98 INR / 1,000` test), while precision rises sharply from `19.90%` at `0.10` to `46.97%` at `0.40` (OOF cost `7,183.32 INR / 1,000`). Splitting predictions at `0.10` and `0.40` yields three operational bands on `data/test.csv` (`n = 2,392`):

| Cancel-Risk Band | Probability Rule | Operational Action | Expected Volume / 1,000 Orders | Empirical Cancel Rate | Cost Implication |
| --- | --- | --- | ---: | ---: | --- |
| **Low Risk** | `p < 0.10` | **No action** | **819.4** (`1,960 / 2,392`) | `3.32%` | Expected loss (`p * 120 < 12 INR`) is below the `15 INR` intervention cost; saves outreach on ~82% of orders while accepting `~27.2` missed cancellations/1k (`3,261 INR` FN cost/1k). |
| **Medium Risk** | `0.10 <= p < 0.40` | **Proactive confirmation message** | **163.0** (`390 / 2,392`) | `17.18%` | Automated app/SMS prompt handles `~163` moderate-risk orders/1k cheaply at scale (`~2,028 INR` combined outreach/FP equivalent at `15 INR` cap, catching `~28.0` true cancellations/1k worth `3,361 INR` gross). |
| **High Risk** | `p >= 0.40` | **Human support call** | **17.6** (`42 / 2,392`) | `59.52%` | Concentrates live agent effort (`15 INR`/call -> `263 INR`/1k call cost) on the `~18` highest-risk orders/1k where nearly 3 in 5 orders cancel (`~10.5` true cancellations/1k caught, protecting `~1,254 INR`/1k). |

---

## 7. Version Control & Modularity

All Part E serving, release gating, monitoring, drift detection, and Responsible AI logic is organised into focused modules (`src/serving.py`, `app/main.py`, `mlops/monitoring.py`, `mlops/pipeline_gates.py`, `mlops/drift.py`, `scripts/partE_simulate_traffic.py`, `scripts/partE_responsible_ai.py`, `tests/api_checks.py`) and documented in [README.md](../README.md).
