"""Release gates for data quality, model performance, and prediction output invariants."""

import argparse
from pathlib import Path
import sys
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, root_mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import FEATURE_COLUMNS
from src.serving import (
    CANCEL_PIPELINE_PATH,
    CANCEL_THRESHOLD_PATH,
    ETA_PIPELINE_PATH,
    RAW_INPUT_FIELDS,
    load_cancel_pipeline,
    load_cancel_threshold,
    load_eta_pipeline,
)

EXPECTED_ENGINEERED_FEATURE_COUNT = len(FEATURE_COLUMNS)  # 19
EXPECTED_PREPROCESSED_FEATURE_COUNT = 30


def check_data_quality_gate(
    train_df: pd.DataFrame,
    eta_pipe,
    cancel_pipe,
    min_minority_share: float = 0.05,
) -> Tuple[bool, list[str]]:
    """Validate schema, imputation completeness, feature count, target polarity, variance, and class share."""
    reasons: list[str] = []
    passed = True

    required_cols = set(RAW_INPUT_FIELDS) | {"delivery_time_min", "cancelled"}
    missing_cols = sorted(required_cols - set(train_df.columns))
    if missing_cols:
        passed = False
        reasons.append(f"Missing required columns in training data: {missing_cols}")
        return passed, reasons

    # 1. No missing values after pipeline's imputation
    X_eta = eta_pipe[:-1].transform(train_df)
    X_can = cancel_pipe[:-1].transform(train_df)
    eta_nans = int(np.isnan(X_eta).sum())
    can_nans = int(np.isnan(X_can).sum())
    if eta_nans > 0 or can_nans > 0:
        passed = False
        reasons.append(f"NaN values remain after pipeline imputation (eta={eta_nans}, cancel={can_nans})")
    else:
        reasons.append("Post-imputation missing check: 0 NaNs in ETA and cancel-risk feature matrices.")

    # 2. Exact expected feature count (engineered + preprocessed)
    feats_df = eta_pipe.steps[0][1].transform(train_df)
    eng_count = int(feats_df.shape[1])
    pre_eta_count = int(X_eta.shape[1])
    pre_can_count = int(X_can.shape[1])
    if (
        eng_count != EXPECTED_ENGINEERED_FEATURE_COUNT
        or pre_eta_count != EXPECTED_PREPROCESSED_FEATURE_COUNT
        or pre_can_count != EXPECTED_PREPROCESSED_FEATURE_COUNT
    ):
        passed = False
        reasons.append(
            f"Unexpected feature count: engineered={eng_count} (expected {EXPECTED_ENGINEERED_FEATURE_COUNT}), "
            f"eta_preprocessed={pre_eta_count}, cancel_preprocessed={pre_can_count} "
            f"(expected {EXPECTED_PREPROCESSED_FEATURE_COUNT})"
        )
    else:
        reasons.append(
            f"Feature count check: {eng_count} engineered features -> {pre_eta_count} preprocessed columns."
        )

    # 3. Binary cancelled target
    if train_df["cancelled"].isna().any():
        passed = False
        reasons.append("Target column 'cancelled' contains missing values.")
    else:
        target_vals = set(train_df["cancelled"].unique().tolist())
        if target_vals != {0, 1}:
            passed = False
            reasons.append(f"Target column 'cancelled' is not strictly binary {{0, 1}}: found {sorted(target_vals)}")
        else:
            reasons.append("Binary target check: 'cancelled' contains exactly {0, 1}.")

    # 4. No constant feature (raw serving inputs or engineered features)
    constant_raw = [col for col in RAW_INPUT_FIELDS if train_df[col].nunique(dropna=True) <= 1]
    constant_eng = [col for col in feats_df.columns if feats_df[col].nunique(dropna=True) <= 1]
    if constant_raw or constant_eng:
        passed = False
        reasons.append(
            f"Constant feature(s) detected: raw={constant_raw}, engineered={constant_eng}"
        )
    else:
        reasons.append(
            f"Non-constant feature check: all {len(RAW_INPUT_FIELDS)} raw inputs and "
            f"{len(feats_df.columns)} engineered features have >1 distinct value."
        )

    # 5. Minority-class share >= configurable threshold (default 5%)
    pos_rate = float(train_df["cancelled"].mean())
    minority_share = min(pos_rate, 1.0 - pos_rate)
    if minority_share < min_minority_share:
        passed = False
        reasons.append(
            f"Minority-class share {minority_share:.4%} is below threshold {min_minority_share:.2%}."
        )
    else:
        reasons.append(
            f"Minority-class share check: {minority_share:.4%} >= {min_minority_share:.2%}."
        )

    return passed, reasons


def check_model_gate(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    eta_pipe,
    cancel_pipe,
) -> Tuple[bool, list[str]]:
    """Validate ETA RMSE reduction (>=30%), cancel-risk PR-AUC (>=2x positive rate), and no NaNs."""
    reasons: list[str] = []
    passed = True

    y_train_eta = train_df["delivery_time_min"].to_numpy(dtype=float)
    y_test_eta = test_df["delivery_time_min"].to_numpy(dtype=float)
    y_test_can = test_df["cancelled"].to_numpy(dtype=int)

    baseline_preds = np.full(len(y_test_eta), float(np.mean(y_train_eta)), dtype=float)
    baseline_rmse = float(root_mean_squared_error(y_test_eta, baseline_preds))
    eta_preds = eta_pipe.predict(test_df)
    eta_rmse = float(root_mean_squared_error(y_test_eta, eta_preds))
    reduction_pct = (1.0 - eta_rmse / baseline_rmse) * 100.0

    if eta_rmse > 0.70 * baseline_rmse:
        passed = False
        reasons.append(
            f"ETA test RMSE {eta_rmse:.4f} fails >=30% reduction vs baseline {baseline_rmse:.4f} "
            f"(target <= {0.70 * baseline_rmse:.4f}, reduction={reduction_pct:.2f}%)."
        )
    else:
        reasons.append(
            f"ETA test RMSE check: {eta_rmse:.4f} <= {0.70 * baseline_rmse:.4f} "
            f"({reduction_pct:.2f}% reduction vs baseline {baseline_rmse:.4f})."
        )

    cancel_probs = cancel_pipe.predict_proba(test_df)[:, 1]
    if np.isnan(cancel_probs).any() or np.isnan(eta_preds).any():
        passed = False
        reasons.append("Predicted outputs contain NaN values.")
    else:
        reasons.append("NaN check: 0 NaNs in ETA predictions and cancel-risk probabilities.")

    pos_rate = float(np.mean(y_test_can))
    pr_auc = float(average_precision_score(y_test_can, cancel_probs))
    if pr_auc < 2.0 * pos_rate:
        passed = False
        reasons.append(
            f"Cancel-risk PR-AUC {pr_auc:.4f} is below 2x positive rate ({2.0 * pos_rate:.4f})."
        )
    else:
        reasons.append(
            f"Cancel-risk PR-AUC check: {pr_auc:.4f} >= {2.0 * pos_rate:.4f} "
            f"(2x test positive rate {pos_rate:.4f})."
        )

    return passed, reasons


def check_output_gate(
    test_df: pd.DataFrame,
    eta_pipe,
    cancel_pipe,
    threshold: float,
) -> Tuple[bool, list[str]]:
    """Validate cancel-risk binary labels in {0, 1} and strictly positive ETA predictions."""
    reasons: list[str] = []
    passed = True

    cancel_probs = cancel_pipe.predict_proba(test_df)[:, 1]
    cancel_labels = (cancel_probs >= threshold).astype(int)
    label_set = set(np.unique(cancel_labels).tolist())
    if not label_set.issubset({0, 1}):
        passed = False
        reasons.append(f"Cancel-risk labels contain invalid values outside {{0, 1}}: {sorted(label_set)}")
    else:
        reasons.append(
            f"Cancel-risk output label check: labels={sorted(label_set)} at threshold={threshold:.2f}."
        )

    eta_preds = eta_pipe.predict(test_df)
    min_eta = float(np.min(eta_preds))
    if min_eta <= 0.0:
        passed = False
        reasons.append(f"Non-positive ETA prediction found (min={min_eta:.4f}).")
    else:
        reasons.append(f"ETA positivity check: all {len(eta_preds)} predictions > 0 (min={min_eta:.4f} min).")

    return passed, reasons


def run_all_gates(
    train_path: Path,
    test_path: Path,
    eta_path: Path = ETA_PIPELINE_PATH,
    cancel_path: Path = CANCEL_PIPELINE_PATH,
    threshold_path: Path = CANCEL_THRESHOLD_PATH,
    min_minority_share: float = 0.05,
) -> tuple[bool, dict]:
    """Run all three release gates and return overall pass boolean and per-gate results."""
    train_df = pd.read_csv(train_path)
    test_df = pd.read_csv(test_path)
    eta_pipe = load_eta_pipeline(eta_path)
    cancel_pipe = load_cancel_pipeline(cancel_path)
    threshold = float(load_cancel_threshold(threshold_path)["threshold"])

    dq_ok, dq_reasons = check_data_quality_gate(
        train_df, eta_pipe, cancel_pipe, min_minority_share=min_minority_share
    )
    model_ok, model_reasons = check_model_gate(train_df, test_df, eta_pipe, cancel_pipe)
    out_ok, out_reasons = check_output_gate(test_df, eta_pipe, cancel_pipe, threshold)

    overall_ok = dq_ok and model_ok and out_ok
    report = {
        "data_quality_gate": {"passed": dq_ok, "reasons": dq_reasons},
        "model_gate": {"passed": model_ok, "reasons": model_reasons},
        "output_gate": {"passed": out_ok, "reasons": out_reasons},
        "overall_passed": overall_ok,
    }
    return overall_ok, report


def main() -> int:
    """CLI entry point for release gates; exits non-zero when any gate fails."""
    parser = argparse.ArgumentParser(description="Run MLOps release gates.")
    parser.add_argument("--train-path", default=str(PROJECT_ROOT / "data" / "train.csv"))
    parser.add_argument("--test-path", default=str(PROJECT_ROOT / "data" / "test.csv"))
    parser.add_argument("--min-minority-share", type=float, default=0.05)
    args = parser.parse_args()

    overall_ok, report = run_all_gates(
        train_path=Path(args.train_path),
        test_path=Path(args.test_path),
        min_minority_share=args.min_minority_share,
    )

    for gate_name in ("data_quality_gate", "model_gate", "output_gate"):
        res = report[gate_name]
        status = "PASS" if res["passed"] else "FAIL"
        print(f"[{status}] {gate_name}")
        for reason in res["reasons"]:
            print(f"  - {reason}")

    print(f"\nOVERALL RELEASE GATE: {'PASS' if overall_ok else 'FAIL'}")
    return 0 if overall_ok else 1


if __name__ == "__main__":
    sys.exit(main())
