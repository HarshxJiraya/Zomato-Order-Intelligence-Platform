"""Shared serving utilities for loading pipelines, validating feature parity, and running predictions."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any
import warnings

import joblib
import pandas as pd

from src.features import CATEGORICAL_FEATURES, FEATURE_COLUMNS, NUMERIC_FEATURES, build_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
ETA_PIPELINE_PATH = MODELS_DIR / "eta_pipeline.joblib"
CANCEL_PIPELINE_PATH = MODELS_DIR / "cancel_pipeline.joblib"
CANCEL_THRESHOLD_PATH = MODELS_DIR / "cancel_threshold.json"

RAW_INPUT_FIELDS = [
    "restaurant_id",
    "order_ts",
    "city",
    "items",
    "order_value_inr",
    "distance_km",
    "rider_load",
    "weather",
    "payment_mode",
    "promo_used",
]

VALID_CITIES = ("Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune")
VALID_WEATHERS = ("clear", "rain", "heavy_rain")
VALID_PAYMENT_MODES = ("upi", "card", "cod", "wallet")


@dataclass
class ServingBundle:
    """Loaded model pipelines, metadata, and versions for serving."""

    eta_pipeline: Any
    cancel_pipeline: Any
    cancel_threshold: float
    eta_model_name: str
    eta_model_version: str
    cancel_model_name: str
    cancel_model_version: str


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def verify_pipeline_uses_build_features(pipeline: Any, label: str) -> None:
    """Assert that the saved pipeline starts with FunctionTransformer(build_features)."""
    if not hasattr(pipeline, "steps") or len(pipeline.steps) == 0:
        raise ValueError(f"{label} pipeline has no steps")
    first_step = pipeline.steps[0][1]
    func = getattr(first_step, "func", None)
    if func is not build_features and getattr(func, "__name__", None) != "build_features":
        raise ValueError(f"{label} pipeline first step must wrap build_features, got {func!r}")


def load_eta_pipeline(path: Path = ETA_PIPELINE_PATH) -> Any:
    """Load and validate the saved ETA regression pipeline."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe = joblib.load(path)
    verify_pipeline_uses_build_features(pipe, "eta")
    return pipe


def load_cancel_pipeline(path: Path = CANCEL_PIPELINE_PATH) -> Any:
    """Load and validate the saved cancellation-risk classification pipeline."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        pipe = joblib.load(path)
    verify_pipeline_uses_build_features(pipe, "cancel")
    model_step = pipe.named_steps.get("model")
    if model_step is not None and not hasattr(model_step, "multi_class"):
        # Pipelines pickled in sklearn 1.9 omit deprecated multi_class needed by sklearn 1.7 predict_proba.
        model_step.multi_class = "deprecated"
    return pipe


def load_cancel_threshold(path: Path = CANCEL_THRESHOLD_PATH) -> dict:
    """Load the saved business-cost threshold configuration JSON."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_serving_bundle(
    eta_path: Path = ETA_PIPELINE_PATH,
    cancel_path: Path = CANCEL_PIPELINE_PATH,
    threshold_path: Path = CANCEL_THRESHOLD_PATH,
) -> ServingBundle:
    """Load all tabular serving artifacts once at API startup."""
    eta_pipe = load_eta_pipeline(eta_path)
    cancel_pipe = load_cancel_pipeline(cancel_path)
    thr_cfg = load_cancel_threshold(threshold_path)

    eta_sha = sha256_file(eta_path)[:12]
    cancel_sha = sha256_file(cancel_path)[:12]
    eta_estimator = type(eta_pipe.named_steps["model"]).__name__
    cancel_estimator = type(cancel_pipe.named_steps["model"]).__name__

    return ServingBundle(
        eta_pipeline=eta_pipe,
        cancel_pipeline=cancel_pipe,
        cancel_threshold=float(thr_cfg["threshold"]),
        eta_model_name=f"ETA {eta_estimator}",
        eta_model_version=f"eta-{eta_estimator.lower()}-{eta_sha}",
        cancel_model_name=f"CancelRisk {cancel_estimator}",
        cancel_model_version=f"cancel-{cancel_estimator.lower()}-{cancel_sha}",
    )


def order_payload_to_dataframe(payload: dict) -> pd.DataFrame:
    """Convert a validated order payload dictionary into a single-row DataFrame."""
    row = {field: payload[field] for field in RAW_INPUT_FIELDS}
    return pd.DataFrame([row])


def get_feature_metadata() -> dict:
    """Return canonical feature lists shared across training and serving."""
    return {
        "raw_input_fields": list(RAW_INPUT_FIELDS),
        "numeric_features": list(NUMERIC_FEATURES),
        "categorical_features": list(CATEGORICAL_FEATURES),
        "engineered_features": list(FEATURE_COLUMNS),
    }
