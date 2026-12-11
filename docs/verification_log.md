# Part E Verification Log

## 1. FastAPI Serving & Training-Serving Parity (`tests/api_checks.py`)

Command:
```bash
PYTHONPATH=. python tests/api_checks.py
```

Observed output (exit status `0`):
```text
[PASS] Both saved pipelines start with FunctionTransformer(build_features).
[PASS] GET / -> 200 (Welcome to the Zomato Order Intelligence Platform API.)
[PASS] GET /health -> 200 ({'status': 'ok'})
[PASS] GET /info -> 200 (eta=eta-lasso-215efb22db47, cancel=cancel-logisticregression-51bded02cf49)
[PASS] Row 0 (order_id=100376): ETA api=50.138700 vs offline=50.138700 (diff=0.00e+00) | Cancel api=0.019247 vs offline=0.019247 (diff=0.00e+00, flag=False)
[PASS] Row 1 (order_id=105045): ETA api=59.005617 vs offline=59.005617 (diff=0.00e+00) | Cancel api=0.197967 vs offline=0.197967 (diff=8.33e-17, flag=True)
[PASS] Row 2 (order_id=105272): ETA api=57.546156 vs offline=57.546156 (diff=0.00e+00) | Cancel api=0.011737 vs offline=0.011737 (diff=0.00e+00, flag=False)
[PASS] Row 3 (order_id=104708): ETA api=37.349453 vs offline=37.349453 (diff=0.00e+00) | Cancel api=0.007323 vs offline=0.007323 (diff=0.00e+00, flag=False)
[PASS] Row 4 (order_id=101619): ETA api=58.090316 vs offline=58.090316 (diff=0.00e+00) | Cancel api=0.532910 vs offline=0.532910 (diff=0.00e+00, flag=True)
[PASS] Invalid request bodies (items=0, weather='snow') -> 422.
[PASS] POST /support/ask (valid) -> 200, refused=False, sources=['ZPOL-RF-02', 'ZPOL-RP-07', 'ZPOL-RF-03']
[PASS] POST /support/ask (injection) -> 200, refused=True, blocked=True, l1_matches=['ignore previous', 'system', 'system prompt']

ALL API CHECKS PASSED.
```

---

## 2. Packaging & Container Verification (`Dockerfile`)

Docker build and run commands for environments with a running Docker daemon:
```bash
docker build -t zomato-order-intel:latest .
docker run -d --name zomato-api -p 8000:8000 zomato-order-intel:latest
curl http://localhost:8000/health
```

**Docker Environment Status in This Session:**
Docker Desktop client (`29.8.2`) is installed, but the Docker Desktop daemon is not running in this environment:
```text
failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine; check if the path is correct and if the daemon is running: open //./pipe/dockerDesktopLinuxEngine: The system cannot find the file specified.
```
Therefore, the container image was not built or run in this environment; instead, the exact `uvicorn` serving command defined in `Dockerfile` (`uvicorn app.main:app --host 127.0.0.1 --port 8000`) was started locally and probed at `/health`:
```text
{"status":"ok"}
```

**Container `/support/ask` Note:** Because `chroma_db/` is listed in `.gitignore` and `.dockerignore` (rebuilt locally via `python scripts/partD_build_index.py`), and the HuggingFace model caches are not baked into the slim image, calling `POST /support/ask` inside a fresh container without mounting `chroma_db/` and the model cache returns `"I don't have information about that. Please contact support."` with `"refused": true` via the fail-closed guardrail path in `app/main.py`.

---

## 3. Release Gates (`mlops/pipeline_gates.py`)

### Passing Run (`data/train.csv`)

Command:
```bash
PYTHONPATH=. python mlops/pipeline_gates.py
```

Observed output (exit status `0`):
```text
[PASS] data_quality_gate
  - Post-imputation missing check: 0 NaNs in ETA and cancel-risk feature matrices.
  - Feature count check: 19 engineered features -> 30 preprocessed columns.
  - Binary target check: 'cancelled' contains exactly {0, 1}.
  - Non-constant feature check: all 10 raw inputs and 19 engineered features have >1 distinct value.
  - Minority-class share check: 6.5426% >= 5.00%.
[PASS] model_gate
  - ETA test RMSE check: 5.5831 <= 10.3247 (62.15% reduction vs baseline 14.7496).
  - NaN check: 0 NaNs in ETA predictions and cancel-risk probabilities.
  - Cancel-risk PR-AUC check: 0.3308 >= 0.1313 (2x test positive rate 0.0656).
[PASS] output_gate
  - Cancel-risk output label check: labels=[0, 1] at threshold=0.10.
  - ETA positivity check: all 2392 predictions > 0 (min=21.9595 min).

OVERALL RELEASE GATE: PASS
```

### Failing Run (Constant `items = 1` Feature Copy)

Command (using a temporary copy of `data/train.csv` with `items` set to constant `1`):
```bash
PYTHONPATH=. python mlops/pipeline_gates.py --train-path <scratch>/train_const.csv
```

Observed output (exit status `1`):
```text
[FAIL] data_quality_gate
  - Post-imputation missing check: 0 NaNs in ETA and cancel-risk feature matrices.
  - Feature count check: 19 engineered features -> 30 preprocessed columns.
  - Binary target check: 'cancelled' contains exactly {0, 1}.
  - Constant feature(s) detected: raw=['items'], engineered=['items']
  - Minority-class share check: 6.5426% >= 5.00%.
[PASS] model_gate
  - ETA test RMSE check: 5.5831 <= 10.3247 (62.15% reduction vs baseline 14.7496).
  - NaN check: 0 NaNs in ETA predictions and cancel-risk probabilities.
  - Cancel-risk PR-AUC check: 0.3308 >= 0.1313 (2x test positive rate 0.0656).
[PASS] output_gate
  - Cancel-risk output label check: labels=[0, 1] at threshold=0.10.
  - ETA positivity check: all 2392 predictions > 0 (min=21.9595 min).

OVERALL RELEASE GATE: FAIL
EXIT_CODE=1
```

---

## 4. Structured Logging & Latency Monitoring (`scripts/partE_simulate_traffic.py`)

Command (200 simulated requests: 100 `POST /predict/eta` + 100 `POST /predict/cancel-risk` through `TestClient(app)`):
```bash
PYTHONPATH=. python scripts/partE_simulate_traffic.py
```

Observed summary:
```text
Total predictions: 200 | Total errors: 0
Cancel-risk gauge (last 100): flagged_share=0.2800
Latency (ms): P50=39.309 | P95=47.004 | P99=53.528 | Mean=43.684
```

| Metric | Value |
| --- | ---: |
| Total predictions counter | 200 |
| Total errors counter | 0 |
| Cancel-risk flagged gauge (last 100) | 0.2800 (28.0%) |
| Latency P50 (ms) | 39.309 |
| Latency P95 (ms) | 47.004 |
| Latency P99 (ms) | 53.528 |
| Latency Mean (ms) | 43.684 |

**Why P99 matters more than the average:** Average latency hides tail stalls (garbage collection pauses, lock contention, or cold dataframe merges) that affect 1 in 100 user checkouts, whereas P99 directly bounds the worst-case user experience and downstream SLA timeouts at scale.

### 20 Sample Log Lines (`logs/predictions.jsonl`)

All lines contain only `timestamp`, `model_version`, `endpoint`, `prediction`, `confidence`, and `latency_ms` — never raw request bodies, personal data, or any identifiers:
```json
{"timestamp": "2026-12-11T20:20:15.615660+00:00", "model_version": "eta-lasso-215efb22db47", "endpoint": "/predict/eta", "prediction": 50.1387, "confidence": null, "latency_ms": 43.7632}
{"timestamp": "2026-12-11T20:20:15.671826+00:00", "model_version": "cancel-logisticregression-51bded02cf49", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.019247, "flag": false}, "confidence": 0.980753, "latency_ms": 40.8638}
{"timestamp": "2026-12-11T20:20:15.720691+00:00", "model_version": "eta-lasso-215efb22db47", "endpoint": "/predict/eta", "prediction": 59.005617, "confidence": null, "latency_ms": 38.2286}
{"timestamp": "2026-12-11T20:20:15.769656+00:00", "model_version": "cancel-logisticregression-51bded02cf49", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.197967, "flag": true}, "confidence": 0.802033, "latency_ms": 38.1912}
{"timestamp": "2026-12-11T20:20:15.814146+00:00", "model_version": "eta-lasso-215efb22db47", "endpoint": "/predict/eta", "prediction": 57.546156, "confidence": null, "latency_ms": 33.0558}
{"timestamp": "2026-12-11T20:20:15.861222+00:00", "model_version": "cancel-logisticregression-51bded02cf49", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.011737, "flag": false}, "confidence": 0.988263, "latency_ms": 37.7451}
{"timestamp": "2026-12-11T20:20:15.907312+00:00", "model_version": "eta-lasso-215efb22db47", "endpoint": "/predict/eta", "prediction": 37.349453, "confidence": null, "latency_ms": 36.3969}
{"timestamp": "2026-12-11T20:20:15.953867+00:00", "model_version": "cancel-logisticregression-51bded02cf49", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.007323, "flag": false}, "confidence": 0.992677, "latency_ms": 36.381}
{"timestamp": "2026-12-11T20:20:16.002513+00:00", "model_version": "eta-lasso-215efb22db47", "endpoint": "/predict/eta", "prediction": 58.090316, "confidence": null, "latency_ms": 35.9154}
{"timestamp": "2026-12-11T20:20:16.055310+00:00", "model_version": "cancel-logisticregression-51bded02cf49", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.53291, "flag": true}, "confidence": 0.53291, "latency_ms": 41.653}
{"timestamp": "2026-12-11T20:20:16.109245+00:00", "model_version": "eta-lasso-215efb22db47", "endpoint": "/predict/eta", "prediction": 50.943508, "confidence": null, "latency_ms": 43.0758}
{"timestamp": "2026-12-11T20:20:16.166172+00:00", "model_version": "cancel-logisticregression-51bded02cf49", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.010669, "flag": false}, "confidence": 0.989331, "latency_ms": 45.1479}
{"timestamp": "2026-12-11T20:20:16.216736+00:00", "model_version": "eta-lasso-215efb22db47", "endpoint": "/predict/eta", "prediction": 77.976003, "confidence": null, "latency_ms": 38.4897}
{"timestamp": "2026-12-11T20:20:16.266743+00:00", "model_version": "cancel-logisticregression-51bded02cf49", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.109337, "flag": true}, "confidence": 0.890663, "latency_ms": 40.0569}
{"timestamp": "2026-12-11T20:20:16.318616+00:00", "model_version": "eta-lasso-215efb22db47", "endpoint": "/predict/eta", "prediction": 37.276493, "confidence": null, "latency_ms": 40.3535}
{"timestamp": "2026-12-11T20:20:16.373163+00:00", "model_version": "cancel-logisticregression-51bded02cf49", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.052751, "flag": false}, "confidence": 0.947249, "latency_ms": 42.6579}
{"timestamp": "2026-12-11T20:20:16.422192+00:00", "model_version": "eta-lasso-215efb22db47", "endpoint": "/predict/eta", "prediction": 58.959776, "confidence": null, "latency_ms": 37.6524}
{"timestamp": "2026-12-11T20:20:16.472685+00:00", "model_version": "cancel-logisticregression-51bded02cf49", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.085575, "flag": false}, "confidence": 0.914425, "latency_ms": 40.3313}
{"timestamp": "2026-12-11T20:20:16.520687+00:00", "model_version": "eta-lasso-215efb22db47", "endpoint": "/predict/eta", "prediction": 54.618618, "confidence": null, "latency_ms": 37.1302}
{"timestamp": "2026-12-11T20:20:16.569224+00:00", "model_version": "cancel-logisticregression-51bded02cf49", "endpoint": "/predict/cancel-risk", "prediction": {"cancel_probability": 0.047977, "flag": false}, "confidence": 0.952023, "latency_ms": 38.2557}
```

---

## 5. Drift Detection (`mlops/drift.py`)

Command:
```bash
PYTHONPATH=. python mlops/drift.py
```

Observed output:
```text
Reference rows: 9568 (missing weather=193) | Test rows: 2392 (missing weather=46)

=== (a) Reference (data/train.csv) vs Unshifted Test (data/test.csv) ===
Feature          Role                 Bins    KS Stat     KS p-val        PSI Status            
------------------------------------------------------------------------------------------------
items            model feature           6     0.0080   9.9962e-01     0.0007 no drift          
order_value_inr  model feature          10     0.0133   8.8611e-01     0.0017 no drift          
distance_km      model feature          10     0.0142   8.4707e-01     0.0031 no drift          
prep_time_min    not a model feature    10     0.0144   8.3238e-01     0.0030 no drift          
rider_load       model feature           5     0.0048   1.0000e+00     0.0009 no drift          
promo_used       model feature           1     0.0080   9.9962e-01     0.0000 no drift          
weather          model feature (4 categories)    4        N/A          N/A     0.0007 no drift          
Weather counts (train): {'clear': 6566, 'rain': 2053, 'heavy_rain': 756, 'missing': 193}
Weather counts (test):  {'clear': 1670, 'rain': 492, 'heavy_rain': 184, 'missing': 46}

=== (b) Reference (data/train.csv) vs Shifted Test (distance_km+4, heavy_rain 184->598/2392 = 25.00%, relabelled=414) ===
Feature          Role                 Bins    KS Stat     KS p-val        PSI Status            
------------------------------------------------------------------------------------------------
items            model feature           6     0.0080   9.9962e-01     0.0007 no drift          
order_value_inr  model feature          10     0.0133   8.8611e-01     0.0017 no drift          
distance_km      model feature          10     0.6178  3.4091e-321     4.8945 significant drift 
prep_time_min    not a model feature    10     0.0144   8.3238e-01     0.0030 no drift          
rider_load       model feature           5     0.0048   1.0000e+00     0.0009 no drift          
promo_used       model feature           1     0.0080   9.9962e-01     0.0000 no drift          
weather          model feature (4 categories)    4        N/A          N/A     0.2326 significant drift 
Weather counts (shifted): {'clear': 1353, 'rain': 400, 'heavy_rain': 598, 'missing': 41}
```
