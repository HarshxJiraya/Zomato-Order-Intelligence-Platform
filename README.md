**Live App: [https://zomato-order-intelligence-platform.vercel.app/](https://zomato-order-intelligence-platform.vercel.app/)**

# Zomato Order Intelligence Platform

End-to-end machine learning, retrieval-augmented support, and MLOps serving platform built on synthetic Zomato-style delivery, restaurant, customer, support ticket, and help-center datasets.

## Capabilities

- **Part A — Data Cleaning & Statistical Audit:** Deterministic cleaning, deduplication, IQR outlier flagging, train-only imputation, and non-parametric hypothesis testing (`reports/partA_data_audit.md`).
- **Part B — Delivery ETA & Cancellation-Risk Modeling:** Leak-free `FunctionTransformer(build_features)` pipelines predicting `delivery_time_min` (`Lasso`, test RMSE `5.5831` min, `62.15%` below baseline) and `cancelled` (`LogisticRegression` at cost-tuned threshold `0.10`, test PR-AUC `0.3308`, cost `5,392.98` INR/1,000 orders), benchmarked against a PyTorch `CancelMLP` challenger (`reports/partB_eta_model.md`, `reports/partB_cancel_risk.md`, `reports/partB_neural_challenger.md`).
- **Part C — Customer Intelligence:** K-Means segmentation (`K=3`, Dunn `0.3342`), PCA, anomaly detection (`|z| > 3`, `F1 = 1.0000`), and item-based collaborative filtering (`RMSE = 1.0055`) (`reports/partC_customer_intelligence.md`).
- **Part D — Support Assistant & Guardrails:** Ticket triage, persisted ChromaDB cosine index (`18` policies), cross-encoder reranked RAG (`HR@3 = 0.8750`, `MRR = 0.8620`), dense similarity threshold guardrail (`0.25`), two-level prompt-injection/harmful-content input guards, and PII/domain output sanitization (`reports/partD_support_assistant.md`).
- **Part E — Serving, MLOps, Monitoring & Responsible AI:** FastAPI service (`app/main.py`), release gates (`mlops/pipeline_gates.py`), JSONL monitoring (`mlops/monitoring.py`), KS+PSI drift detection (`mlops/drift.py`), fairness/privacy/oversight documentation, and container packaging (`Dockerfile`, `requirements.txt`).

## Repository Layout

- `app/` — FastAPI application (`main.py`) and Part D assistant stack (`assistant.py`, `retrieval.py`, `triage.py`, `judge.py`, `llm.py`).
- `frontend/` — React + Vite web dashboard (`src/App.jsx`) served at `/` by FastAPI in production.
- `src/` — Reusable cleaning, feature engineering, and serving modules (`cleaning.py`, `features.py`, `serving.py`).
- `guardrails/` — Input security/harmful-content guards (`input_guard.py`) and output PII/link sanitizer (`output_guard.py`).
- `mlops/` — Release gates (`pipeline_gates.py`), structured monitoring (`monitoring.py`), and drift detection (`drift.py`).
- `scripts/` — Reproducible pipeline scripts for Parts A–E.
- `tests/` — Plain-Python API parity and contract assertions (`api_checks.py`).
- `models/` — Serialized pipelines (`eta_pipeline.joblib`, `cancel_pipeline.joblib`), cost threshold (`cancel_threshold.json`), and PyTorch checkpoint (`cancel_mlp.pt`).
- `prompts/` — Triage, RAG, and LLM-judge prompt templates.
- `data/` — Cleaned splits (`train.csv`, `test.csv`, `train_imputed.csv`, `test_imputed.csv`), out-of-scope test questions (`oos_questions.json`), and raw synthetic datasets (`data/raw/`).
- `docs/` — Model cards (`model_card_eta.md`, `model_card_cancel_risk.md`), architecture decisions & risk register (`decisions.md`), and Part E verification log (`verification_log.md`).
- `reports/` — Part A through Part E technical reports.
- `experiments/` — ETA experiment tracking log (`experiment_log.csv`).

## Free-Path Choices

- **Local LLM:** `Qwen/Qwen2.5-0.5B-Instruct` via HuggingFace `transformers` with deterministic greedy decoding (`do_sample=False`, `HF_HUB_OFFLINE=1` when cached).
- **Embeddings & Reranker:** `sentence-transformers/all-MiniLM-L6-v2` (384-dim unit-normalised) persisted in ChromaDB (`chroma_db/`), reranked with `cross-encoder/ms-marco-MiniLM-L-6-v2`.
- **Containerisation:** `Dockerfile` and `.dockerignore` target `python:3.10-slim` with CPU-only PyTorch (`--extra-index-url https://download.pytorch.org/whl/cpu`). Docker Desktop's daemon was unavailable in the local Windows session (`open //./pipe/dockerDesktopLinuxEngine` not found), so live serving was verified directly with `uvicorn app.main:app` (`GET /health` -> `{"status":"ok"}`).

## Exact Reproduction Commands (from Repository Root with `PYTHONPATH=.`)

Run from the repository root (`Zomato Order Intelligence Platform`) in order:

```bash
# Part A — Data cleaning, train/test split, imputation, and audit report
PYTHONPATH=. python scripts/partA_clean_and_audit.py
# Result: Cleaned row count: 11960; train=9568, test=2392; wrote reports/partA_data_audit.md

# Part B Stage 1 — ETA regression modeling & eta_pipeline.joblib export
PYTHONPATH=. python scripts/partB_eta_model.py
# Result: FINAL Lasso test RMSE=5.5831 (MAE=4.1535, R2=0.8567, 62.15% below baseline 14.7496); saved models/eta_pipeline.joblib

# Part B Stage 2 — Cancellation-risk classification, OOF cost sweep & SHAP
PYTHONPATH=. python scripts/partB_cancel_risk.py
# Result: Selected LogisticRegression (CV PR-AUC=0.2630); test PR-AUC=0.3308; threshold=0.10 (cost=5,392.98 INR/1k); saved models/cancel_pipeline.joblib

# Part B Stage 3 — PyTorch CancelMLP challenger benchmark
PYTHONPATH=. python scripts/partB_neural_challenger.py
# Result: CancelMLP test PR-AUC=0.2925, cost=5,882.11 INR/1k (recommended serving Stage 2 LogisticRegression)

# Part C — Customer segmentation, anomaly detection, and collaborative filtering
PYTHONPATH=. python scripts/partC_customer_intelligence.py
# Result: Chosen K=3 (Dunn=0.334182), PCA 95%=3 components, Item-CF RMSE=1.005450 vs global 1.175105

# Part D — Build ChromaDB policy index & run full support assistant evaluation
PYTHONPATH=. python scripts/partD_build_index.py
# Result: Collection count: 18 (384-dim); chunk check 18=18; RF filtered top hit ZPOL-RF-02
PYTHONPATH=. python scripts/partD_evaluate.py
# Result: Few-shot triage acc=0.86; Reranked HR@3=0.8750, MRR=0.8620; threshold=0.25; saved partD_eval_results.json

# Part E — API parity & guardrail checks, release gates, traffic metrics, drift, and Responsible AI
PYTHONPATH=. python tests/api_checks.py
# Result: ALL API CHECKS PASSED (exit 0; ETA/cancel parity <= 8.33e-17, 422 validation, injection refused)
PYTHONPATH=. python mlops/pipeline_gates.py
# Result: OVERALL RELEASE GATE: PASS (exit 0; data_quality_gate, model_gate, output_gate all passed)
PYTHONPATH=. python scripts/partE_simulate_traffic.py
# Result: 200 predictions (0 errors), cancel gauge=0.2800, P50=39.309ms, P95=47.004ms, P99=53.528ms
PYTHONPATH=. python mlops/drift.py
# Result: Unshifted test has no drift (all PSI<=0.0031); shifted test flags distance_km (PSI=4.8945) & weather (PSI=0.2326)
PYTHONPATH=. python scripts/partE_responsible_ai.py
# Result: City selection_ratio=0.6525 (flagged <0.80); 3 oversight bands (819.4 / 163.0 / 17.6 orders per 1k)
```

## Running the Serving API

### Option 1: Local Python Environment

```bash
pip install -r requirements.txt
PYTHONPATH=. python scripts/partD_build_index.py
cd frontend && npm install && npm run build && cd ..
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Open `http://localhost:8000/` in a browser for the web UI, or verify liveness and inspect model metadata via CLI:
```bash
curl http://localhost:8000/health
curl http://localhost:8000/info
```

### Option 2: Docker Container

```bash
docker build -t zomato-order-intel:latest .
docker run -d --name zomato-api -p 8000:8000 zomato-order-intel:latest
curl http://localhost:8000/health
```

*(Note: Without mounting `chroma_db/` and cached HuggingFace models into the container, `POST /support/ask` safely fails closed and returns `"I don't have information about that. Please contact support."` with `"refused": true`.)*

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
| `prep_time_min` | float | Kitchen preparation time in minutes | ~3% missing in raw (excluded from pre-order models) |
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
- `data/oos_questions.json` — 8 out-of-scope evaluation questions (4 `near_domain`, 4 `far_domain`).
- `data/train.csv` / `data/test.csv` — Stratified 80/20 splits of cleaned orders with `is_value_outlier` flag.
- `data/train_imputed.csv` / `data/test_imputed.csv` — Splits with missing values imputed using training-only statistics.
