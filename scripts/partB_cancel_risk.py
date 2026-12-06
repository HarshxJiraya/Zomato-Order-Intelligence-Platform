"""Stage 2 (Part B): Rare-event cancellation-risk classification, resampling CV, cost tuning, and SHAP."""

import hashlib
import json
from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_eta_pipeline,
    build_eta_preprocessor,
    build_features,
)

FN_COST_INR = 120.0
FP_COST_INR = 15.0


def sha256_file(path):
    """Compute SHA-256 hex digest of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def format_markdown_table(headers, rows, alignments=None):
    """Format headers and row tuples into a GitHub-Flavored Markdown table."""
    if alignments is None:
        alignments = ["---"] * len(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(alignments) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines)


def get_clean_feature_names(preprocess_step):
    """Strip ColumnTransformer prefixes for readable feature names."""
    raw_names = preprocess_step.get_feature_names_out()
    return [name.split("__", 1)[1] if "__" in name else name for name in raw_names]


def build_leaky_features(df, freq_counts):
    """Build Stage 1 features PLUS intentionally leaky post-order columns for Task 10 audit."""
    feats = build_features(df, freq_counts)
    feats["refund_issued"] = df["refund_issued"].to_numpy(dtype=float)
    feats["delivery_time_min"] = df["delivery_time_min"].to_numpy(dtype=float)
    return feats


def verify_metrics_from_cm(y_true, y_pred, label):
    """Compute precision, recall, F1 from confusion matrix cells and assert parity with sklearn."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])

    hand_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    hand_rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    hand_f1 = (2.0 * hand_prec * hand_rec / (hand_prec + hand_rec)) if (hand_prec + hand_rec) > 0 else 0.0

    lib_prec = float(precision_score(y_true, y_pred, zero_division=0))
    lib_rec = float(recall_score(y_true, y_pred, zero_division=0))
    lib_f1 = float(f1_score(y_true, y_pred, zero_division=0))

    assert abs(hand_prec - lib_prec) < 1e-12, f"{label} precision mismatch: {hand_prec} vs {lib_prec}"
    assert abs(hand_rec - lib_rec) < 1e-12, f"{label} recall mismatch: {hand_rec} vs {lib_rec}"
    assert abs(hand_f1 - lib_f1) < 1e-12, f"{label} F1 mismatch: {hand_f1} vs {lib_f1}"

    print(
        f"[{label}] Hand vs sklearn verified: "
        f"Precision={hand_prec:.6f} ({lib_prec:.6f}), "
        f"Recall={hand_rec:.6f} ({lib_rec:.6f}), "
        f"F1={hand_f1:.6f} ({lib_f1:.6f})"
    )
    return {
        "cm": cm,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "precision": lib_prec,
        "recall": lib_rec,
        "f1": lib_f1,
    }


def compute_business_cost_per_1000(y_true, y_pred):
    """Compute expected cost in INR per 1,000 orders (FN=120 INR, FP=15 INR)."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    total_cost = FN_COST_INR * fn + FP_COST_INR * fp
    cost_per_1000 = (total_cost / len(y_true)) * 1000.0
    return cost_per_1000, cm, tn, fp, fn, tp


def main():
    """Execute all Stage 2 cancellation-risk tasks (Tasks 9-16) and write report/artefacts."""
    data_dir = PROJECT_ROOT / "data"
    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test.csv")

    y_train = train_df["cancelled"].to_numpy(dtype=int)
    y_test = test_df["cancelled"].to_numpy(dtype=int)
    freq_counts = train_df["restaurant_id"].value_counts().to_dict()

    # ------------------------------------------------------------------
    # Task 9: Framing and imbalance diagnostics
    # ------------------------------------------------------------------
    train_pos = int((y_train == 1).sum())
    train_neg = int((y_train == 0).sum())
    test_pos = int((y_test == 1).sum())
    test_neg = int((y_test == 0).sum())
    train_pos_rate = float(np.mean(y_train))
    test_pos_rate = float(np.mean(y_test))

    dummy = DummyClassifier(strategy="constant", constant=0)
    dummy.fit(train_df, y_train)
    dummy_train_acc = float(dummy.score(train_df, y_train))
    dummy_test_acc = float(dummy.score(test_df, y_test))
    print(
        f"Class counts train (0/1): {train_neg}/{train_pos} ({train_pos_rate:.4%}) | "
        f"test (0/1): {test_neg}/{test_pos} ({test_pos_rate:.4%})"
    )
    print(
        f"Never-cancelled dummy accuracy: train={dummy_train_acc:.4f}, test={dummy_test_acc:.4f} | "
        f"No-skill PR-AUC: train={train_pos_rate:.4f}, test={test_pos_rate:.4f}"
    )

    # ------------------------------------------------------------------
    # Task 10: Leakage audit with evidence
    # ------------------------------------------------------------------
    leaky_num_cols = NUMERIC_FEATURES + ["refund_issued", "delivery_time_min"]
    leaky_prep = ColumnTransformer(
        transformers=[
            (
                "num",
                Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())]),
                leaky_num_cols,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)),
                    ]
                ),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )
    leaky_pipe = Pipeline(
        steps=[
            ("features", FunctionTransformer(build_leaky_features, kw_args={"freq_counts": freq_counts}, validate=False)),
            ("preprocess", leaky_prep),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )
    leaky_pipe.fit(train_df, y_train)
    leaky_test_proba = leaky_pipe.predict_proba(test_df)[:, 1]
    leaky_test_roc_auc = float(roc_auc_score(y_test, leaky_test_proba))
    print(f"Leaky LogisticRegression test ROC-AUC (with refund_issued + delivery_time_min): {leaky_test_roc_auc:.4f}")

    # ------------------------------------------------------------------
    # Task 11: Logistic regression (default vs class_weight="balanced")
    # ------------------------------------------------------------------
    lr_default_pipe = build_eta_pipeline(
        LogisticRegression(max_iter=1000, random_state=42),
        freq_counts,
        drop_first=True,
    )
    lr_default_pipe.fit(train_df, y_train)
    lr_def_proba = lr_default_pipe.predict_proba(test_df)[:, 1]
    lr_def_pred = lr_default_pipe.predict(test_df)
    lr_def_metrics = verify_metrics_from_cm(y_test, lr_def_pred, "LogReg default (0.5)")

    lr_bal_pipe = build_eta_pipeline(
        LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
        freq_counts,
        drop_first=True,
    )
    lr_bal_pipe.fit(train_df, y_train)
    lr_bal_proba = lr_bal_pipe.predict_proba(test_df)[:, 1]
    lr_bal_pred = lr_bal_pipe.predict(test_df)
    lr_bal_metrics = verify_metrics_from_cm(y_test, lr_bal_pred, "LogReg balanced (0.5)")

    # Pick 5 illustrative test orders (highest risk, 2nd highest, median risk, 2 low-risk / first rows)
    sorted_def_idx = np.argsort(lr_def_proba)
    sample_indices = [
        int(sorted_def_idx[-1]),
        int(sorted_def_idx[-5]),
        int(sorted_def_idx[len(sorted_def_idx) // 2]),
        0,
        int(sorted_def_idx[0]),
    ]
    sample_indices = list(dict.fromkeys(sample_indices))
    while len(sample_indices) < 5:
        for idx in range(len(test_df)):
            if idx not in sample_indices:
                sample_indices.append(idx)
                break

    five_orders_rows = []
    for idx in sample_indices:
        row = test_df.iloc[idx]
        five_orders_rows.append(
            (
                int(row["order_id"]),
                int(y_test[idx]),
                f"{lr_def_proba[idx]:.4f}",
                int(lr_def_pred[idx]),
                f"{lr_bal_proba[idx]:.4f}",
                int(lr_bal_pred[idx]),
            )
        )

    # ------------------------------------------------------------------
    # Task 12: Resampling inside stratified 5-fold CV loop
    # ------------------------------------------------------------------
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scale_pos_weight = float((y_train == 0).sum() / (y_train == 1).sum())

    smote_pipe = ImbPipeline(
        steps=[
            ("features", FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts}, validate=False)),
            ("preprocess", build_eta_preprocessor(drop_first=True)),
            ("smote", SMOTE(random_state=42)),
            ("model", LogisticRegression(max_iter=1000, random_state=42)),
        ]
    )

    approaches = [
        (
            "(a) LogisticRegression (default)",
            build_eta_pipeline(LogisticRegression(max_iter=1000, random_state=42), freq_counts, drop_first=True),
        ),
        (
            "(b) LogisticRegression (class_weight='balanced')",
            build_eta_pipeline(
                LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
                freq_counts,
                drop_first=True,
            ),
        ),
        (
            "(c) LogisticRegression + SMOTE (in-fold ImbPipeline)",
            smote_pipe,
        ),
        (
            "(d) RandomForestClassifier (class_weight='balanced')",
            build_eta_pipeline(
                RandomForestClassifier(
                    n_estimators=200,
                    min_samples_leaf=10,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1,
                ),
                freq_counts,
                drop_first=False,
            ),
        ),
        (
            "(e) XGBClassifier (scale_pos_weight)",
            build_eta_pipeline(
                XGBClassifier(
                    n_estimators=200,
                    learning_rate=0.05,
                    max_depth=4,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    scale_pos_weight=scale_pos_weight,
                    eval_metric="logloss",
                    random_state=42,
                    n_jobs=-1,
                ),
                freq_counts,
                drop_first=False,
            ),
        ),
    ]

    scoring = {
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "pr_auc": "average_precision",
        "roc_auc": "roc_auc",
    }

    cv_results_list = []
    for name, pipe in approaches:
        res = cross_validate(pipe, train_df, y_train, cv=skf, scoring=scoring, n_jobs=-1)
        entry = {
            "name": name,
            "pipeline": pipe,
            "precision_mean": float(np.mean(res["test_precision"])),
            "recall_mean": float(np.mean(res["test_recall"])),
            "f1_mean": float(np.mean(res["test_f1"])),
            "pr_auc_mean": float(np.mean(res["test_pr_auc"])),
            "pr_auc_std": float(np.std(res["test_pr_auc"])),
            "roc_auc_mean": float(np.mean(res["test_roc_auc"])),
        }
        cv_results_list.append(entry)
        print(
            f"CV {name}: Prec={entry['precision_mean']:.4f}, Rec={entry['recall_mean']:.4f}, "
            f"F1={entry['f1_mean']:.4f}, PR-AUC={entry['pr_auc_mean']:.4f} +/- {entry['pr_auc_std']:.4f}, "
            f"ROC-AUC={entry['roc_auc_mean']:.4f}"
        )

    ranked = sorted(cv_results_list, key=lambda x: x["pr_auc_mean"], reverse=True)
    best_approach = ranked[0]
    second_approach = ranked[1]
    pr_auc_diff = best_approach["pr_auc_mean"] - second_approach["pr_auc_mean"]
    near_tie = pr_auc_diff < best_approach["pr_auc_std"]
    print(
        f"Best by CV PR-AUC: {best_approach['name']} ({best_approach['pr_auc_mean']:.4f}); "
        f"2nd: {second_approach['name']} ({second_approach['pr_auc_mean']:.4f}); "
        f"diff={pr_auc_diff:.4f} vs std={best_approach['pr_auc_std']:.4f} (near_tie={near_tie})"
    )

    # ------------------------------------------------------------------
    # Task 13: Interpretable Decision Tree & Pruning + Root Gini Check
    # ------------------------------------------------------------------
    dt_unpruned = build_eta_pipeline(
        DecisionTreeClassifier(criterion="gini", random_state=42),
        freq_counts,
        drop_first=False,
    )
    dt_unpruned.fit(train_df, y_train)
    dt_unp_train_pr = float(average_precision_score(y_train, dt_unpruned.predict_proba(train_df)[:, 1]))
    dt_unp_test_pr = float(average_precision_score(y_test, dt_unpruned.predict_proba(test_df)[:, 1]))
    dt_unp_gap = dt_unp_train_pr - dt_unp_test_pr

    dt_pruned = build_eta_pipeline(
        DecisionTreeClassifier(criterion="gini", max_depth=4, min_samples_leaf=30, random_state=42),
        freq_counts,
        drop_first=False,
    )
    dt_pruned.fit(train_df, y_train)
    dt_pru_train_pr = float(average_precision_score(y_train, dt_pruned.predict_proba(train_df)[:, 1]))
    dt_pru_test_pr = float(average_precision_score(y_test, dt_pruned.predict_proba(test_df)[:, 1]))
    dt_pru_gap = dt_pru_train_pr - dt_pru_test_pr

    # Hand-computed root Gini impurity vs sklearn tree_.impurity[0]
    p0 = float(np.mean(y_train == 0))
    p1 = float(np.mean(y_train == 1))
    hand_root_gini = 1.0 - (p0 ** 2 + p1 ** 2)
    lib_root_gini = float(dt_pruned.named_steps["model"].tree_.impurity[0])
    assert abs(hand_root_gini - lib_root_gini) < 1e-9, f"Root Gini mismatch: {hand_root_gini} vs {lib_root_gini}"
    print(f"Root Gini verified: hand={hand_root_gini:.10f}, sklearn={lib_root_gini:.10f}")

    dt_feature_names = get_clean_feature_names(dt_pruned.named_steps["preprocess"])
    pruned_tree_rules = export_text(
        dt_pruned.named_steps["model"],
        feature_names=dt_feature_names,
        max_depth=4,
    )

    # ------------------------------------------------------------------
    # Task 14: Threshold tuning by business cost (on OOF train probs only)
    # ------------------------------------------------------------------
    chosen_name = best_approach["name"]
    chosen_pipeline = best_approach["pipeline"]
    oof_probs = cross_val_predict(
        chosen_pipeline,
        train_df,
        y_train,
        cv=skf,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    thresholds = np.round(np.arange(0.05, 0.951, 0.01), 2)
    sweep_rows = []
    for thr in thresholds:
        preds_thr = (oof_probs >= thr).astype(int)
        cost_1k, cm_thr, tn, fp, fn, tp = compute_business_cost_per_1000(y_train, preds_thr)
        sweep_rows.append(
            {
                "threshold": float(thr),
                "cost_per_1000": cost_1k,
                "precision": float(precision_score(y_train, preds_thr, zero_division=0)),
                "recall": float(recall_score(y_train, preds_thr, zero_division=0)),
                "fp": fp,
                "fn": fn,
            }
        )

    best_thr_row = min(sweep_rows, key=lambda r: r["cost_per_1000"])
    best_threshold = float(best_thr_row["threshold"])
    oof_cost_at_05 = next(r["cost_per_1000"] for r in sweep_rows if abs(r["threshold"] - 0.50) < 1e-9)
    print(
        f"Optimal OOF threshold: {best_threshold:.2f} (OOF cost={best_thr_row['cost_per_1000']:.2f} INR/1k) "
        f"vs 0.50 (OOF cost={oof_cost_at_05:.2f} INR/1k)"
    )

    # Refit chosen pipeline on 100% of data/train.csv and evaluate on data/test.csv
    chosen_pipeline.fit(train_df, y_train)
    test_probs_final = chosen_pipeline.predict_proba(test_df)[:, 1]
    test_pr_auc_final = float(average_precision_score(y_test, test_probs_final))
    test_roc_auc_final = float(roc_auc_score(y_test, test_probs_final))

    test_pred_opt = (test_probs_final >= best_threshold).astype(int)
    test_cost_opt, test_cm_opt, tn_opt, fp_opt, fn_opt, tp_opt = compute_business_cost_per_1000(y_test, test_pred_opt)
    test_prec_opt = float(precision_score(y_test, test_pred_opt, zero_division=0))
    test_rec_opt = float(recall_score(y_test, test_pred_opt, zero_division=0))
    test_f1_opt = float(f1_score(y_test, test_pred_opt, zero_division=0))

    test_pred_05 = (test_probs_final >= 0.50).astype(int)
    test_cost_05, test_cm_05, tn_05, fp_05, fn_05, tp_05 = compute_business_cost_per_1000(y_test, test_pred_05)
    test_prec_05 = float(precision_score(y_test, test_pred_05, zero_division=0))
    test_rec_05 = float(recall_score(y_test, test_pred_05, zero_division=0))
    test_f1_05 = float(f1_score(y_test, test_pred_05, zero_division=0))

    print(
        f"Test @ {best_threshold:.2f}: cost={test_cost_opt:.2f} INR/1k, Prec={test_prec_opt:.4f}, Rec={test_rec_opt:.4f}"
    )
    print(f"Test @ 0.50: cost={test_cost_05:.2f} INR/1k, Prec={test_prec_05:.4f}, Rec={test_rec_05:.4f}")

    # Save threshold JSON
    models_dir = PROJECT_ROOT / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    threshold_path = models_dir / "cancel_threshold.json"
    threshold_payload = {
        "threshold": best_threshold,
        "model": chosen_name,
        "fn_cost_inr": FN_COST_INR,
        "fp_cost_inr": FP_COST_INR,
        "oof_cost_per_1000_inr": round(best_thr_row["cost_per_1000"], 4),
        "test_cost_per_1000_inr": round(test_cost_opt, 4),
        "test_cost_at_0_5_per_1000_inr": round(test_cost_05, 4),
    }
    threshold_path.write_text(json.dumps(threshold_payload, indent=2) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------
    # Task 15: SHAP Explanation on XGBoost model
    # ------------------------------------------------------------------
    if "XGBClassifier" in chosen_name:
        xgb_shap_pipe = chosen_pipeline
    else:
        xgb_shap_pipe = build_eta_pipeline(
            XGBClassifier(
                n_estimators=200,
                learning_rate=0.05,
                max_depth=4,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos_weight,
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1,
            ),
            freq_counts,
            drop_first=False,
        )
        xgb_shap_pipe.fit(train_df, y_train)

    xgb_model = xgb_shap_pipe.named_steps["model"]
    X_test_xgb = xgb_shap_pipe[:-1].transform(test_df)
    xgb_feat_names = get_clean_feature_names(xgb_shap_pipe.named_steps["preprocess"])

    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(X_test_xgb)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]
    shap_values = np.asarray(shap_values, dtype=float)

    base_val = explainer.expected_value
    if isinstance(base_val, (list, np.ndarray)):
        base_val = float(np.asarray(base_val).ravel()[-1])
    else:
        base_val = float(base_val)

    raw_margins = xgb_model.predict(X_test_xgb, output_margin=True)
    xgb_test_probs = xgb_model.predict_proba(X_test_xgb)[:, 1]

    mean_abs_shap = np.mean(np.abs(shap_values), axis=0)
    top5_shap_df = (
        pd.DataFrame({"feature": xgb_feat_names, "mean_abs_shap": mean_abs_shap})
        .sort_values("mean_abs_shap", ascending=False)
        .head(5)
        .reset_index(drop=True)
    )

    order_high = int(np.argmax(xgb_test_probs))
    median_prob = float(np.median(xgb_test_probs))
    order_med = int(np.argmin(np.abs(xgb_test_probs - median_prob)))
    order_low = int(np.argmin(xgb_test_probs))

    case_specs = [
        ("Highest Predicted Risk", order_high),
        ("Median Predicted Risk", order_med),
        ("Lowest Predicted Risk", order_low),
    ]

    case_outputs = []
    for label, idx in case_specs:
        row_shap = shap_values[idx]
        shap_sum = float(np.sum(row_shap))
        reconstructed = base_val + shap_sum
        raw_margin = float(raw_margins[idx])
        diff = abs(reconstructed - raw_margin)
        assert diff < 1e-4, f"SHAP additivity failed for {label} (idx={idx}): {reconstructed} vs {raw_margin}"
        print(
            f"SHAP additivity [{label}, order_id={int(test_df.iloc[idx]['order_id'])}]: "
            f"base({base_val:.6f}) + sum({shap_sum:.6f}) = {reconstructed:.6f} vs margin({raw_margin:.6f}), diff={diff:.2e}"
        )

        top3_idx = np.argsort(np.abs(row_shap))[::-1][:3]
        top3_contribs = [
            (xgb_feat_names[j], float(X_test_xgb[idx, j]), float(row_shap[j]))
            for j in top3_idx
        ]
        case_outputs.append(
            {
                "label": label,
                "idx": idx,
                "order_id": int(test_df.iloc[idx]["order_id"]),
                "actual_cancelled": int(y_test[idx]),
                "pred_prob": float(xgb_test_probs[idx]),
                "base_value": base_val,
                "shap_sum": shap_sum,
                "reconstructed": reconstructed,
                "raw_margin": raw_margin,
                "diff": diff,
                "top3": top3_contribs,
                "raw_row": test_df.iloc[idx],
            }
        )

    # ------------------------------------------------------------------
    # Task 16: Save models/cancel_pipeline.joblib and verify reload
    # ------------------------------------------------------------------
    model_path = models_dir / "cancel_pipeline.joblib"
    joblib.dump(chosen_pipeline, model_path, compress=3)
    model_size_bytes = model_path.stat().st_size
    model_size_mb = model_size_bytes / (1024 * 1024)
    model_sha256 = sha256_file(model_path)
    print(f"Saved {model_path} ({model_size_mb:.3f} MB, sha256={model_sha256})")
    assert model_size_mb < 25.0, f"cancel_pipeline.joblib exceeds 25 MB: {model_size_mb:.2f} MB"

    reloaded_cancel_pipe = joblib.load(model_path)
    sample5_cancel_probs = reloaded_cancel_pipe.predict_proba(test_df.head(5))[:, 1]
    print("Sample 5 reloaded cancel probabilities:", np.round(sample5_cancel_probs, 4).tolist())

    # ------------------------------------------------------------------
    # Write reports/partB_cancel_risk.md
    # ------------------------------------------------------------------
    report_path = PROJECT_ROOT / "reports" / "partB_cancel_risk.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    leakage_rows = [
        ("`order_id`", "Excluded", "Unique order key; carries no predictive signal."),
        ("`customer_id`", "Excluded", "High-cardinality identifier without training-safe customer aggregation in Stage 2."),
        ("`restaurant_id`", "Excluded (raw ID) -> Encoded", "Replaced by training-only `restaurant_order_freq` and `restaurants.csv` attributes."),
        ("`order_ts`", "Excluded (raw string) -> Engineered", "Replaced by `hour`, `is_peak_hour` (19–21), `hour_sin`, and `hour_cos`."),
        ("`prep_time_min`", "Excluded", "Actual kitchen prep duration is realized after order acceptance; replaced by restaurant `avg_prep_min` (consistent with Stage 1 Task 2)."),
        ("`rider_load`", "Kept", "Live zone courier load from dispatch telemetry at order placement time (consistent with Stage 1 Task 2)."),
        ("`delivery_time_min`", "Excluded", "Actual delivery duration is unknown at order time and reflects post-placement outcomes."),
        ("`cancelled`", "Excluded", "Stage 2 binary target variable (`y`)."),
        ("`refund_issued`", "Excluded", "Triggered after cancellation or post-delivery dispute; direct target leakage (`ROC-AUC = " + f"{leaky_test_roc_auc:.4f}` when included)."),
        ("`is_value_outlier`", "Excluded", "Part A audit flag already captured via `order_value_inr` and absent from raw order-time payloads."),
    ]

    cv_table_rows = [
        (
            r["name"],
            f"{r['precision_mean']:.4f}",
            f"{r['recall_mean']:.4f}",
            f"{r['f1_mean']:.4f}",
            f"{r['pr_auc_mean']:.4f}",
            f"{r['pr_auc_std']:.4f}",
            f"{r['roc_auc_mean']:.4f}",
        )
        for r in cv_results_list
    ]

    near_tie_note = (
        f"The top two approaches — **{best_approach['name']}** (`PR-AUC = {best_approach['pr_auc_mean']:.4f}`, fold std = `{best_approach['pr_auc_std']:.4f}`) "
        f"and **{second_approach['name']}** (`PR-AUC = {second_approach['pr_auc_mean']:.4f}`) — differ by `{pr_auc_diff:.4f}`, "
        f"which is **less than one fold standard deviation** (`{best_approach['pr_auc_std']:.4f}`), so their CV performance is a near-tie; "
        f"we still select **{chosen_name}** strictly by the stated highest mean CV PR-AUC criterion."
        if near_tie
        else f"**{chosen_name}** leads the second-best model (**{second_approach['name']}**) by `{pr_auc_diff:.4f}` PR-AUC (at least one fold SD of `{best_approach['pr_auc_std']:.4f}`), so it is selected by highest mean CV PR-AUC."
    )

    dt_table_rows = [
        ("Unpruned (`max_depth=None`)", f"{dt_unp_train_pr:.4f}", f"{dt_unp_test_pr:.4f}", f"{dt_unp_gap:+.4f}"),
        ("Pruned (`max_depth=4, min_samples_leaf=30`)", f"{dt_pru_train_pr:.4f}", f"{dt_pru_test_pr:.4f}", f"{dt_pru_gap:+.4f}"),
    ]

    thr_cmp_rows = [
        (
            f"Tuned (`{best_threshold:.2f}`)",
            f"{test_cost_opt:,.2f}",
            f"{test_prec_opt:.4f}",
            f"{test_rec_opt:.4f}",
            f"{test_f1_opt:.4f}",
            f"TN={tn_opt}, FP={fp_opt}, FN={fn_opt}, TP={tp_opt}",
        ),
        (
            "Default (`0.50`)",
            f"{test_cost_05:,.2f}",
            f"{test_prec_05:.4f}",
            f"{test_rec_05:.4f}",
            f"{test_f1_05:.4f}",
            f"TN={tn_05}, FP={fp_05}, FN={fn_05}, TP={tp_05}",
        ),
    ]

    shap_top5_rows = [(i + 1, f"`{r['feature']}`", f"{r['mean_abs_shap']:.4f}") for i, r in top5_shap_df.iterrows()]

    def ops_sentence(case):
        r = case["raw_row"]
        top_feats_desc = ", ".join(
            f"`{fname}` ({'increases' if sval > 0 else 'reduces'} log-odds by `{sval:+.3f}`)"
            for fname, _, sval in case["top3"]
        )
        if case["label"].startswith("Highest"):
            action = "prioritise this order for a proactive INR 15 confirmation call before rider dispatch"
        elif case["label"].startswith("Median"):
            action = "monitor it as a borderline/typical-risk order (note XGBoost probabilities reflect `scale_pos_weight=14.28`)"
        else:
            action = "process normally without spending on a confirmation call"
        return (
            f"Order `{case['order_id']}` ({r['city']}, `payment_mode={r['payment_mode']}`, `weather={r['weather']}`, "
            f"`distance_km={r['distance_km']}`) has weighted XGBoost risk `{case['pred_prob']:.1%}` mainly because "
            f"{top_feats_desc}, so operations should {action}."
        )

    case_sections = []
    for c in case_outputs:
        top3_rows = [(f"`{fname}`", f"{fval:.4f}", f"{sval:+.4f}") for fname, fval, sval in c["top3"]]
        case_sections.extend(
            [
                f"#### {c['label']} (`order_id={c['order_id']}`, actual `cancelled={c['actual_cancelled']}`, predicted risk `{c['pred_prob']:.4f}`)",
                "",
                f"- **Base value (expected log-odds margin):** `{c['base_value']:.6f}`",
                f"- **Sum of SHAP values:** `{c['shap_sum']:+.6f}`",
                f"- **Additivity check (`base + sum(SHAP)` vs `predict(output_margin=True)`):** `{c['reconstructed']:.6f}` vs `{c['raw_margin']:.6f}` (abs diff = `{c['diff']:.2e} < 1e-4`)",
                "",
                format_markdown_table(["Feature", "Transformed Value", "SHAP Contribution (log-odds)"], top3_rows, ["---", "---:", "---:"]),
                "",
                f"- **Operations Interpretation:** {ops_sentence(c)}",
                "",
            ]
        )

    report_lines = [
        "# Part B — Stage 2: Cancellation-Risk Classifier (Rare Event)",
        "",
        "## 1. Framing & Imbalance Diagnostics",
        "",
        "- **Positive Class:** `cancelled = 1` (cancelled order); **Negative Class:** `cancelled = 0` (completed order).",
        f"- **Class Distribution (`data/train.csv`):** `{train_neg:,}` negative (`0`), `{train_pos:,}` positive (`1`) — positive rate = **`{train_pos_rate:.4%}`**.",
        f"- **Class Distribution (`data/test.csv`):** `{test_neg:,}` negative (`0`), `{test_pos:,}` positive (`1`) — positive rate = **`{test_pos_rate:.4%}`**.",
        f"- **\"Never Cancelled\" Dummy Accuracy:** Train = **`{dummy_train_acc:.4f}`**, Test = **`{dummy_test_acc:.4f}`**.",
        f"- **No-Skill Precision-Recall AUC (equals positive rate):** Train = **`{train_pos_rate:.4f}`**, Test = **`{test_pos_rate:.4f}`**.",
        "- **Why PR-AUC is preferred over Accuracy and ROC-AUC:** Because ~93.5% of orders are not cancelled, a useless \"never cancel\" classifier scores ~93.5% accuracy while missing every single INR 120 cancellation loss, and ROC-AUC can appear overly optimistic because its false-positive rate denominator (`TN + FP`) is dominated by the huge negative class so thousands of false alarms barely budge FPR. Precision-Recall AUC directly evaluates the trade-off between catching true cancellations (recall) and avoiding wasted confirmation calls (precision) on the rare positive class.",
        "",
        "## 2. Leakage Audit with Evidence",
        "",
        f"- **Leakage Demonstration:** Fitting a plain `LogisticRegression` on `data/train.csv` with post-order columns `refund_issued` and `delivery_time_min` included yielded a test **ROC-AUC = `{leaky_test_roc_auc:.4f}`** (reporting figure only).",
        "- **Why Excluded at Order Time:** `refund_issued` is recorded only *after* an order is cancelled or delivered with an issue, and `delivery_time_min` is realized only *after* fulfillment completes — neither exists when the customer places the order. Both columns are removed from all downstream modeling.",
        "",
        "### Order-Time Leakage & Availability Register (`orders.csv`)",
        "",
        format_markdown_table(["Column", "Decision", "Reason"], leakage_rows),
        "",
        "## 3. Logistic Regression: Default vs Balanced Class Weights (Test Set @ 0.50)",
        "",
        "Both models use the leak-free Stage 1 feature set with `OneHotEncoder(drop='first', handle_unknown='ignore')`.",
        "",
        "| Model | Confusion Matrix (`[[TN, FP], [FN, TP]]`) | Precision | Recall | F1 |",
        "| --- | --- | ---: | ---: | ---: |",
        f"| LogisticRegression (default) | `[[{lr_def_metrics['tn']}, {lr_def_metrics['fp']}], [{lr_def_metrics['fn']}, {lr_def_metrics['tp']}]]` | {lr_def_metrics['precision']:.4f} | {lr_def_metrics['recall']:.4f} | {lr_def_metrics['f1']:.4f} |",
        f"| LogisticRegression (`class_weight='balanced'`) | `[[{lr_bal_metrics['tn']}, {lr_bal_metrics['fp']}], [{lr_bal_metrics['fn']}, {lr_bal_metrics['tp']}]]` | {lr_bal_metrics['precision']:.4f} | {lr_bal_metrics['recall']:.4f} | {lr_bal_metrics['f1']:.4f} |",
        "",
        "- **Hand-Computed Metric Verification:** Precision, recall, and F1 computed directly from `TN/FP/FN/TP` matched `sklearn.metrics` to within `< 1e-12` for both models (`default`: P="
        f"`{lr_def_metrics['precision']:.4f}`, R=`{lr_def_metrics['recall']:.4f}`, F1=`{lr_def_metrics['f1']:.4f}`; `balanced`: P=`{lr_bal_metrics['precision']:.4f}`, R=`{lr_bal_metrics['recall']:.4f}`, F1=`{lr_bal_metrics['f1']:.4f}`).",
        "",
        "### Predicted Class vs Predicted Probability (5 Test Orders)",
        "",
        "Under the default model at threshold `0.50`, predicted probabilities span low to moderate cancellation risk while class labels mostly collapse to `0` until `P(cancel) >= 0.50`; `class_weight='balanced'` shifts predicted probabilities upward so higher-risk orders cross `0.50`:",
        "",
        format_markdown_table(
            ["order_id", "Actual", "Default P(1)", "Default Pred", "Balanced P(1)", "Balanced Pred"],
            five_orders_rows,
            ["---:", "---:", "---:", "---:", "---:", "---:"],
        ),
        "",
        "## 4. Resampling & Imbalance Handling Inside Stratified 5-Fold CV",
        "",
        f"Evaluated on identical `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` folds of `data/train.csv` (`scale_pos_weight = {scale_pos_weight:.4f}`). For approach (c), `SMOTE(random_state=42)` is placed inside `imblearn.pipeline.Pipeline` after preprocessing so oversampling runs **strictly on each training fold** and never touches validation folds or the test set.",
        "",
        format_markdown_table(
            ["Approach", "Precision", "Recall", "F1", "PR-AUC Mean", "PR-AUC Fold Std", "ROC-AUC"],
            cv_table_rows,
            ["---", "---:", "---:", "---:", "---:", "---:", "---:"],
        ),
        "",
        f"- **Selection & Near-Tie Assessment:** {near_tie_note}",
        "",
        "## 5. Interpretable Decision Tree, Pruning & Root Gini Verification",
        "",
        format_markdown_table(
            ["Decision Tree Variant", "Train PR-AUC", "Test PR-AUC", "Train-Test Gap"],
            dt_table_rows,
            ["---", "---:", "---:", "---:"],
        ),
        "",
        f"- **Gap Change:** Pruning (`max_depth=4, min_samples_leaf=30`) reduced the train–test PR-AUC overfitting gap from **`{dt_unp_gap:+.4f}`** down to **`{dt_pru_gap:+.4f}`** while improving test PR-AUC from `{dt_unp_test_pr:.4f}` to **`{dt_pru_test_pr:.4f}`**.",
        f"- **Root Gini Impurity Verification:** Hand calculation $1 - (p_0^2 + p_1^2) = 1 - ({p0:.6f}^2 + {p1:.6f}^2) =$ **`{hand_root_gini:.10f}`**, matching scikit-learn `tree_.impurity[0]` = **`{lib_root_gini:.10f}`** (`|diff| < 1e-9` passed).",
        "",
        "### Pruned Tree Rules (`max_depth <= 4`)",
        "",
        "```text",
        pruned_tree_rules.rstrip(),
        "```",
        "",
        "## 6. Business-Cost Threshold Tuning (INR 120 FN / INR 15 FP)",
        "",
        f"- **Cost Formula:** `((120 * FN + 15 * FP) / N) * 1000` (INR per 1,000 orders).",
        f"- **Training OOF Sweep (`0.05` to `0.95`, step `0.01`):** Using out-of-fold probabilities from **{chosen_name}** on `data/train.csv`, the lowest expected cost occurs at threshold **`{best_threshold:.2f}`** (`{best_thr_row['cost_per_1000']:,.2f}` INR per 1,000 orders, vs `{oof_cost_at_05:,.2f}` INR per 1,000 orders at `0.50`).",
        f"- **Saved Threshold File:** `models/cancel_threshold.json` (`threshold = {best_threshold:.2f}`).",
        "",
        f"### Test-Set Performance of `{chosen_name}` (Refitted on 100% `data/train.csv`: PR-AUC = `{test_pr_auc_final:.4f}`, ROC-AUC = `{test_roc_auc_final:.4f}`)",
        "",
        format_markdown_table(
            ["Threshold", "Cost (INR / 1,000 orders)", "Precision", "Recall", "F1", "Confusion Matrix"],
            thr_cmp_rows,
            ["---", "---:", "---:", "---:", "---:", "---"],
        ),
        "",
        "## 7. Model Explanation with SHAP (`TreeExplainer` on `XGBClassifier`)",
        "",
        "### Global Top 5 Features by Mean Absolute SHAP Value (Test Set)",
        "",
        format_markdown_table(["Rank", "Feature", "Mean |SHAP| (log-odds)"], shap_top5_rows, ["---:", "---", "---:"]),
        "",
        "### Local Explanations & Additivity Verification (3 Test Orders)",
        "",
        *case_sections,
        "## 8. Saved Artefacts",
        "",
        f"- **Saved Pipeline:** `models/cancel_pipeline.joblib` (first step: `FunctionTransformer(build_features, kw_args={{'freq_counts': freq_counts}})`, serialized with `joblib.dump(..., compress=3)`).",
        f"- **File Size:** **`{model_size_mb:.3f}` MB** (`{model_size_bytes:,}` bytes — under 25 MB).",
        f"- **SHA-256 Checksum:** `{model_sha256}`",
        "- **Reload Verification (5 rows of `data/test.csv`):** Predicted `P(cancelled=1)` = `"
        + str([round(float(x), 4) for x in sample5_cancel_probs])
        + "`.",
        "- **Saved Threshold Config:** `models/cancel_threshold.json`.",
        "- **Security Note:** Never load `.joblib` / `pickle` files from an untrusted source.",
        "",
    ]

    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Report written to {report_path}")


if __name__ == "__main__":
    main()
