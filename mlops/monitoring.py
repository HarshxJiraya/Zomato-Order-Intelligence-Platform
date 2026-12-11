"""Structured JSONL prediction logging and in-memory service monitoring metrics."""

from collections import deque
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
from typing import Any, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PREDICTIONS_LOG = PROJECT_ROOT / "logs" / "predictions.jsonl"


class PredictionMonitor:
    """Thread-safe counter, sliding-window gauge, and latency distribution tracker."""

    def __init__(self, log_path: Path = DEFAULT_PREDICTIONS_LOG, gauge_window: int = 100):
        self.log_path = Path(log_path)
        self.gauge_window = int(gauge_window)
        self._lock = threading.Lock()
        self.total_predictions = 0
        self.total_errors = 0
        self._cancel_flags: deque[int] = deque(maxlen=self.gauge_window)
        self._latencies_ms: list[float] = []

    def record_prediction(
        self,
        endpoint: str,
        model_version: str,
        prediction: Any,
        confidence: Optional[float],
        latency_ms: float,
        flagged: Optional[bool] = None,
    ) -> dict:
        """Record a successful prediction, update metrics, and append one JSONL line without PII."""
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "model_version": str(model_version),
            "endpoint": str(endpoint),
            "prediction": prediction,
            "confidence": None if confidence is None else round(float(confidence), 6),
            "latency_ms": round(float(latency_ms), 4),
        }
        line = json.dumps(record, sort_keys=False)

        with self._lock:
            self.total_predictions += 1
            self._latencies_ms.append(float(latency_ms))
            if flagged is not None:
                self._cancel_flags.append(1 if flagged else 0)
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")

        return record

    def record_error(self) -> None:
        """Increment the prediction error counter."""
        with self._lock:
            self.total_errors += 1

    def cancel_flag_rate(self) -> float:
        """Return the share of the last N cancel-risk predictions that were flagged."""
        with self._lock:
            if not self._cancel_flags:
                return 0.0
            return float(sum(self._cancel_flags) / len(self._cancel_flags))

    def latency_summary(self) -> dict:
        """Compute P50, P95, P99, and mean latency in milliseconds."""
        with self._lock:
            if not self._latencies_ms:
                return {
                    "count": 0,
                    "mean_ms": 0.0,
                    "p50_ms": 0.0,
                    "p95_ms": 0.0,
                    "p99_ms": 0.0,
                }
            arr = np.asarray(self._latencies_ms, dtype=float)
            p50, p95, p99 = np.percentile(arr, [50, 95, 99])
            return {
                "count": int(len(arr)),
                "mean_ms": float(np.mean(arr)),
                "p50_ms": float(p50),
                "p95_ms": float(p95),
                "p99_ms": float(p99),
            }

    def snapshot(self) -> dict:
        """Return all counters, the cancel-flag gauge, and latency distribution summary."""
        lat = self.latency_summary()
        with self._lock:
            return {
                "total_predictions": self.total_predictions,
                "total_errors": self.total_errors,
                "cancel_flag_gauge": {
                    "window_size": self.gauge_window,
                    "observed_in_window": len(self._cancel_flags),
                    "flagged_share": float(sum(self._cancel_flags) / len(self._cancel_flags))
                    if self._cancel_flags
                    else 0.0,
                },
                "latency_ms": lat,
            }

    def reset(self) -> None:
        """Clear in-memory counters, gauge, and latency samples."""
        with self._lock:
            self.total_predictions = 0
            self.total_errors = 0
            self._cancel_flags.clear()
            self._latencies_ms.clear()
