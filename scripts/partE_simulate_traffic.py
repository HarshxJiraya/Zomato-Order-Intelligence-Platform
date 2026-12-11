"""Send 200 simulated prediction requests through TestClient and report latency percentiles and log samples."""

import json
import os
from pathlib import Path
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
import pandas as pd

from app.main import app, monitor
from mlops.monitoring import DEFAULT_PREDICTIONS_LOG


def row_to_payload(row: pd.Series) -> dict:
    """Build a validated prediction request payload with no IDs or PII."""
    return {
        "restaurant_id": int(row["restaurant_id"]),
        "order_ts": str(row["order_ts"]),
        "city": str(row["city"]),
        "items": int(row["items"]),
        "order_value_inr": float(row["order_value_inr"]),
        "distance_km": float(row["distance_km"]),
        "rider_load": float(row["rider_load"]),
        "weather": str(row["weather"]),
        "payment_mode": str(row["payment_mode"]),
        "promo_used": int(row["promo_used"]),
    }


def main() -> None:
    """Reset log and metrics, send 200 requests (100 ETA + 100 cancel-risk), and print summary."""
    log_path = DEFAULT_PREDICTIONS_LOG
    if log_path.exists():
        log_path.unlink()
    monitor.reset()

    test_df = pd.read_csv(PROJECT_ROOT / "data" / "test.csv")
    complete = test_df.dropna(subset=["distance_km", "rider_load", "weather"]).head(100).reset_index(drop=True)
    assert len(complete) == 100, "Need at least 100 complete rows in data/test.csv"

    with TestClient(app) as client:
        for _, row in complete.iterrows():
            payload = row_to_payload(row)
            r1 = client.post("/predict/eta", json=payload)
            assert r1.status_code == 200, f"ETA request failed: {r1.text}"
            r2 = client.post("/predict/cancel-risk", json=payload)
            assert r2.status_code == 200, f"Cancel-risk request failed: {r2.text}"

        snap = client.get("/metrics").json()

    lat = snap["latency_ms"]
    print(f"Total predictions: {snap['total_predictions']} | Total errors: {snap['total_errors']}")
    print(
        f"Cancel-risk gauge (last {snap['cancel_flag_gauge']['observed_in_window']}): "
        f"flagged_share={snap['cancel_flag_gauge']['flagged_share']:.4f}"
    )
    print(
        f"Latency (ms): P50={lat['p50_ms']:.3f} | P95={lat['p95_ms']:.3f} | "
        f"P99={lat['p99_ms']:.3f} | Mean={lat['mean_ms']:.3f}"
    )

    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 200, f"Expected 200 log lines, found {len(lines)}"
    forbidden_keys = {"order_id", "customer_id", "restaurant_id", "order_ts", "city", "order_value_inr"}
    for line in lines:
        parsed = json.loads(line)
        assert not (forbidden_keys & set(parsed.keys())), f"Forbidden field logged: {parsed.keys()}"

    print("\n--- 20 Sample Log Lines (logs/predictions.jsonl) ---")
    for line in lines[:20]:
        print(line)


if __name__ == "__main__":
    main()
