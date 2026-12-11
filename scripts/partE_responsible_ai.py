"""Compute Responsible AI fairness metrics, privacy schema inventory, and human-oversight policy numbers."""

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_predict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import build_eta_pipeline

from src.serving import (
    CANCEL_PIPELINE_PATH,
    CANCEL_THRESHOLD_PATH,
    load_cancel_pipeline,
    load_cancel_threshold,
)


def compute_city_fairness(test_df: pd.DataFrame, probs: np.ndarray, threshold: float) -> dict:
    """Compute per-city classification rates and aggregate fairness disparities."""
    y_true = test_df["cancelled"].to_numpy(dtype=int)
    y_pred = (probs >= threshold).astype(int)

    work = test_df[["city"]].copy()
    work["y_true"] = y_true
    work["y_pred"] = y_pred

    city_rows = []
    for city, grp in work.groupby("city"):
        n = int(len(grp))
        positives = int(grp["y_true"].sum())
        cm = confusion_matrix(grp["y_true"], grp["y_pred"], labels=[0, 1])
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        sel_rate = (tp + fp) / n if n > 0 else 0.0
        tpr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        city_rows.append(
            {
                "city": city,
                "n": n,
                "positives": positives,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "selection_rate": sel_rate,
                "tpr": tpr,
                "fpr": fpr,
                "precision": prec,
            }
        )

    city_rows.sort(key=lambda r: r["city"])
    sel_rates = [r["selection_rate"] for r in city_rows]
    tprs = [r["tpr"] for r in city_rows]
    dp_diff = max(sel_rates) - min(sel_rates)
    eo_diff = max(tprs) - min(tprs)
    sel_ratio = min(sel_rates) / max(sel_rates) if max(sel_rates) > 0 else 0.0

    return {
        "threshold": threshold,
        "cities": city_rows,
        "demographic_parity_difference": dp_diff,
        "equal_opportunity_difference": eo_diff,
        "selection_ratio": sel_ratio,
        "flagged_four_fifths": sel_ratio < 0.80,
    }


def compute_oversight_bands(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    cancel_pipe,
    opt_threshold: float,
    high_threshold: float = 0.40,
) -> dict:
    """Derive 3-band human oversight volumes per 1,000 orders and cost implications."""
    # Recompute OOF cost curve summary and test distribution across the 3 bands
    y_train = train_df["cancelled"].to_numpy(dtype=int)
    freq_counts = train_df["restaurant_id"].value_counts().to_dict()
    oof_pipe = build_eta_pipeline(LogisticRegression(max_iter=1000, random_state=42), freq_counts, drop_first=True)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = cross_val_predict(
        oof_pipe,
        train_df,
        y_train,
        cv=skf,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    test_probs = cancel_pipe.predict_proba(test_df)[:, 1]
    y_test = test_df["cancelled"].to_numpy(dtype=int)

    # Check cost at key thresholds from OOF sweep
    sweep_info = {}
    for thr in [0.10, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50]:
        pred = (oof_probs >= thr).astype(int)
        cm = confusion_matrix(y_train, pred, labels=[0, 1])
        tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
        cost_1k = ((120.0 * fn + 15.0 * fp) / len(y_train)) * 1000.0
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        sweep_info[thr] = {"oof_cost_1k": cost_1k, "oof_precision": prec, "oof_recall": rec, "oof_fp": fp, "oof_fn": fn}

    # Three bands on test set (and OOF)
    bands = [
        ("Low Risk (< 0.10)", f"p < {opt_threshold:.2f}", "No action", test_probs < opt_threshold),
        (
            f"Medium Risk ({opt_threshold:.2f} <= p < {high_threshold:.2f})",
            f"{opt_threshold:.2f} <= p < {high_threshold:.2f}",
            "Proactive confirmation message",
            (test_probs >= opt_threshold) & (test_probs < high_threshold),
        ),
        (
            f"High Risk (>= {high_threshold:.2f})",
            f"p >= {high_threshold:.2f}",
            "Human support call",
            test_probs >= high_threshold,
        ),
    ]

    band_rows = []
    n_test = len(test_df)
    for name, rule, action, mask in bands:
        count = int(mask.sum())
        pos = int(y_test[mask].sum())
        per_1k = (count / n_test) * 1000.0
        pos_rate = pos / count if count > 0 else 0.0
        band_rows.append(
            {
                "band": name,
                "rule": rule,
                "action": action,
                "test_count": count,
                "orders_per_1000": per_1k,
                "actual_cancellations_in_band": pos,
                "band_cancel_rate": pos_rate,
            }
        )

    return {
        "sweep_reference": sweep_info,
        "bands": band_rows,
    }


def list_generated_data_schemas() -> dict:
    """Read exact column/key names of all six CSVs and two JSON files in data/raw."""
    raw_dir = PROJECT_ROOT / "data" / "raw"
    csv_files = [
        "restaurants.csv",
        "customers.csv",
        "orders.csv",
        "anomaly_truth.csv",
        "interactions.csv",
        "tickets.csv",
    ]
    json_files = [
        "help_center.json",
        "golden_set.json",
    ]
    schemas = {}
    for fname in csv_files:
        df = pd.read_csv(raw_dir / fname, nrows=2)
        schemas[fname] = list(df.columns)
    for fname in json_files:
        data = json.loads((raw_dir / fname).read_text(encoding="utf-8"))
        schemas[fname] = list(data[0].keys())
    return schemas


def main() -> None:
    """Compute and print fairness, oversight, and data schema outputs."""
    test_df = pd.read_csv(PROJECT_ROOT / "data" / "test.csv")
    train_df = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
    cancel_pipe = load_cancel_pipeline(CANCEL_PIPELINE_PATH)
    threshold = float(load_cancel_threshold(CANCEL_THRESHOLD_PATH)["threshold"])
    probs = cancel_pipe.predict_proba(test_df)[:, 1]

    fairness = compute_city_fairness(test_df, probs, threshold)
    print("=== Fairness by City (test.csv, threshold=0.10) ===")
    for c in fairness["cities"]:
        print(
            f"{c['city']:<12} N={c['n']:>3d} Pos={c['positives']:>2d} | "
            f"Sel={c['selection_rate']:.4f} TPR={c['tpr']:.4f} "
            f"FPR={c['fpr']:.4f} Prec={c['precision']:.4f}"
        )
    print(f"Demographic parity diff: {fairness['demographic_parity_difference']:.4f}")
    print(f"Equal opportunity diff:  {fairness['equal_opportunity_difference']:.4f}")
    print(
        f"Selection ratio (min/max): {fairness['selection_ratio']:.4f} "
        f"(flagged <0.80: {fairness['flagged_four_fifths']})"
    )

    oversight = compute_oversight_bands(train_df, test_df, cancel_pipe, threshold, high_threshold=0.40)
    print("\n=== OOF Sweep Checkpoints ===")
    for thr, info in oversight["sweep_reference"].items():
        print(
            f"thr={thr:.2f}: OOF cost={info['oof_cost_1k']:.2f} INR/1k, "
            f"prec={info['oof_precision']:.4f}, FP={info['oof_fp']}, FN={info['oof_fn']}"
        )
    print("\n=== 3-Band Human Oversight Policy (per 1,000 orders) ===")
    for b in oversight["bands"]:
        print(
            f"{b['band']:<32} | {b['action']:<30} | count={b['test_count']:>4d} "
            f"({b['orders_per_1000']:>6.1f}/1k) | cancel_rate={b['band_cancel_rate']:.4f}"
        )

    print("\n=== Generated Raw Data Schemas ===")
    for fname, cols in list_generated_data_schemas().items():
        print(f"{fname}: {cols}")


if __name__ == "__main__":
    main()
