# Architecture & Responsible AI Decision Records

## Decision Records

### ADR-01: Embed `build_features` Inside Serialized Pipelines to Prevent Training-Serving Skew

- **Context:** Both ETA regression and cancellation-risk classification require joining `restaurants.csv`, computing cyclical hour features, creating `dist_x_rain` and `distance_band`, and mapping `restaurant_id` to training-set `restaurant_order_freq`. Re-implementing this logic separately inside FastAPI would risk subtle feature mismatches or recomputing `freq_counts` on single-row inference requests.
- **Decision:** Wrap `src.features.build_features` as step 0 of both scikit-learn pipelines via `FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})` and enforce via `src.serving.verify_pipeline_uses_build_features` at API startup and in `tests/api_checks.py`.
- **Consequence:** Training and serving execute identical code paths (`max |api - offline| <= 8.33e-17` across 5 test rows). Updating feature logic requires re-running training scripts (`partB_eta_model.py`, `partB_cancel_risk.py`) so serialized `.joblib` artefacts stay synchronized with `src/features.py`.

### ADR-02: Serve Stage 2 `LogisticRegression` at Threshold `0.10` Instead of PyTorch `CancelMLP`

- **Context:** Part B Stage 3 compared the Stage 2 `LogisticRegression` pipeline (`cancel_pipeline.joblib`) against a 4,289-parameter PyTorch MLP (`cancel_mlp.pt`) under the business cost function (`FN = 120 INR`, `FP = 15 INR`).
- **Decision:** Deploy `LogisticRegression` with `threshold = 0.10` (`models/cancel_threshold.json`) and retire `CancelMLP` from the serving path.
- **Consequence:** On `data/test.csv`, `LogisticRegression` achieves higher PR-AUC (`0.3308` vs `0.2925`), higher recall (`0.5860` vs `0.5223`), higher precision (`0.2130` vs `0.1952`), and saves `489.13 INR` per 1,000 orders (`5,392.98` vs `5,882.11 INR`), while keeping container dependencies lean without requiring PyTorch for tabular scoring.

### ADR-03: Omit All Identifiers and Raw Payloads from Prediction Logs

- **Context:** `logs/predictions.jsonl` records every prediction request for latency monitoring, gauge tracking, and auditability, and could accidentally capture `order_id`, `customer_id`, `restaurant_id`, `order_ts`, or raw support questions containing PII.
- **Decision:** Log only six non-identifying operational fields (`timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, `latency_ms`) in `mlops/monitoring.py`, and exclude `logs/` via `.gitignore` and `.dockerignore`.
- **Consequence:** Eliminates re-identification and PII leakage risk in telemetry logs without needing key-rotation infrastructure for pseudonymisation. Per-order post-hoc debugging joins are intentionally sacrificed in prediction logs and handled via separate transactional database audits.

### ADR-04: Three-Band Human Oversight & Fail-Closed Support Guardrails

- **Context:** At the cost-optimal threshold `0.10`, overall precision is `21.30%` (`~181` orders flagged per `1,000`), which exceeds live human support call capacity while still being economically optimal for automated outreach. Meanwhile, `/support/ask` relies on a local 0.5B LLM and ChromaDB index that may be absent in lightweight containers or attacked via prompt injection.
- **Decision:** Split flagged orders into automated confirmation (`0.10 <= p < 0.40`) and human support calls (`p >= 0.40`), and execute `/support/ask` through sequential input guards (harmful content + 2-level injection check), dense similarity threshold (`0.25`), output PII/link sanitization, and safe fail-closed `REFUSAL_TEXT` when `chroma_db/` or HF caches are unavailable.
- **Consequence:** Limits live support calls to `~17.6` per `1,000` orders (`59.52%` empirical cancellation rate) while protecting customers from unsafe or ungrounded LLM responses in both full local and minimal container deployments.

---

## Risk Register

| Risk ID | Risk Description | Likelihood / Impact | Mitigation & Control | Verification / Monitor |
| --- | --- | --- | --- | --- |
| R-01 | Covariate drift (e.g., monsoon `heavy_rain` surge or longer delivery radii) degrades ETA calibration and spikes cancel flags | High / High | Run `mlops/drift.py` (KS + PSI) and track `cancel_flag_gauge` (last 100 predictions) in `mlops/monitoring.py`; trigger retraining when `PSI > 0.2` on >=1 model feature or `>=2` features enter `monitor` (`0.1–0.2`) for 2 consecutive runs | `mlops/drift.py`, `GET /metrics` |
| R-02 | Cross-city fairness disparity (`selection_ratio = 0.6525 < 0.80` between Delhi and Mumbai) | Medium / Medium | Restrict flags to supportive confirmation/outreach rather than service denial; monitor per-city selection & TPR with larger sample windows before applying city-specific calibration | `scripts/partE_responsible_ai.py` |
| R-03 | Prompt injection or off-policy hallucination on `/support/ask` | Medium / High | Sequential harmful-content regex, 2-level prompt-injection classifier, dense cosine threshold (`0.25`), and output PII/domain sanitization | `tests/api_checks.py`, `guardrails/` |
| R-04 | Training-serving feature skew or broken/degenerate batch release | Low / High | Embed `build_features` inside `.joblib` pipelines; enforce `mlops/pipeline_gates.py` (data quality, model metrics, output invariants) before promotion | `mlops/pipeline_gates.py`, `tests/api_checks.py` |
| R-05 | Untrusted `.joblib` deserialization or missing `distance_km` at serving time | Low / High | Verify SHA-256 checksums of `models/*.joblib` at release; enforce strict Pydantic `gt=0` / non-null schema validation returning HTTP `422` | `src/serving.py`, `app/main.py` |
