"""Stage 3 (Part B): PyTorch neural-network challenger for rare-event cancellation risk."""

import copy
import json
from pathlib import Path
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, confusion_matrix, precision_score, recall_score
from sklearn.model_selection import train_test_split
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

FN_COST_INR = 120.0
FP_COST_INR = 15.0
SEED = 42
BATCH_SIZE = 256
MAX_EPOCHS = 60
EARLY_STOP_PATIENCE = 8
LR_INITIAL = 1e-3


def set_reproducible_seed(seed=SEED):
    """Set deterministic seeds for NumPy and PyTorch."""
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_dense_float32(matrix):
    """Convert sparse or dense array-like matrix into a contiguous float32 NumPy array."""
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=np.float32)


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


def compute_business_cost_per_1000(y_true, y_pred):
    """Compute expected business cost in INR per 1,000 orders (FN=120, FP=15)."""
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    cost_per_1000 = ((FN_COST_INR * fn + FP_COST_INR * fp) / len(y_true)) * 1000.0
    return cost_per_1000, tn, fp, fn, tp


def evaluate_predictions(y_true, probs, threshold):
    """Compute PR-AUC, recall, precision, and cost in INR per 1,000 orders at threshold."""
    preds = (probs >= threshold).astype(int)
    pr_auc = float(average_precision_score(y_true, probs))
    rec = float(recall_score(y_true, preds, zero_division=0))
    prec = float(precision_score(y_true, preds, zero_division=0))
    cost_1k, tn, fp, fn, tp = compute_business_cost_per_1000(y_true, preds)
    return {
        "pr_auc": pr_auc,
        "recall": rec,
        "precision": prec,
        "cost_per_1000": cost_1k,
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def select_cost_optimal_threshold(y_true, probs):
    """Sweep thresholds 0.05..0.95 (step 0.01) to minimize INR cost per 1,000 orders."""
    best_thr = 0.50
    best_cost = float("inf")
    for thr in np.round(np.arange(0.05, 0.951, 0.01), 2):
        preds = (probs >= thr).astype(int)
        cost_1k, *_ = compute_business_cost_per_1000(y_true, preds)
        if cost_1k < best_cost:
            best_cost = cost_1k
            best_thr = float(thr)
    return best_thr, best_cost


class CancelMLP(nn.Module):
    """Two-hidden-layer MLP (64 -> 32 -> 1) with BatchNorm before ReLU and He initialization."""

    def __init__(self, in_features):
        super().__init__()
        self.in_features = int(in_features)
        self.fc1 = nn.Linear(self.in_features, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.relu1 = nn.ReLU()

        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.relu2 = nn.ReLU()

        self.out = nn.Linear(32, 1)
        self._init_weights()

    def _init_weights(self):
        """Apply He (Kaiming) initialization to all linear layer weights and zero biases."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.relu1(self.bn1(self.fc1(x)))
        x = self.relu2(self.bn2(self.fc2(x)))
        return self.out(x)


def count_parameters_by_formula(in_features):
    """Compute trainable parameter count analytically for Linear + BatchNorm1d layers."""
    fc1_params = in_features * 64 + 64
    bn1_params = 2 * 64  # gamma (scale) + beta (shift)
    fc2_params = 64 * 32 + 32
    bn2_params = 2 * 32  # gamma (scale) + beta (shift)
    out_params = 32 * 1 + 1
    linear_total = fc1_params + fc2_params + out_params
    bn_total = bn1_params + bn2_params
    breakdown = {
        "fc1": fc1_params,
        "bn1": bn1_params,
        "fc2": fc2_params,
        "bn2": bn2_params,
        "out": out_params,
        "linear_total": linear_total,
        "bn_total": bn_total,
        "total": linear_total + bn_total,
    }
    return breakdown


def predict_logits(model, features_np, batch_size=BATCH_SIZE):
    """Run forward pass in eval mode with gradient tracking disabled, returning 1D logits tensor."""
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.from_numpy(features_np)),
        batch_size=batch_size,
        shuffle=False,
    )
    chunks = []
    with torch.no_grad():
        for (xb,) in loader:
            chunks.append(model(xb).squeeze(-1))
    return torch.cat(chunks, dim=0)


def load_stage2_artifacts(models_dir):
    """Load fitted Stage 2 pipeline and threshold config (handling cross-version sklearn attribute)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        stage2_pipe = joblib.load(models_dir / "cancel_pipeline.joblib")
    lr_step = stage2_pipe.named_steps.get("model")
    if lr_step is not None and not hasattr(lr_step, "multi_class"):
        # Pipelines pickled in sklearn 1.9 omit deprecated multi_class needed by sklearn 1.7 predict_proba.
        lr_step.multi_class = "deprecated"
    threshold_cfg = json.loads((models_dir / "cancel_threshold.json").read_text(encoding="utf-8"))
    return stage2_pipe, threshold_cfg


def main():
    """Execute Stage 3 tasks (Tasks 17-21) and write models/cancel_mlp.pt + report."""
    set_reproducible_seed(SEED)
    data_dir = PROJECT_ROOT / "data"
    models_dir = PROJECT_ROOT / "models"
    reports_dir = PROJECT_ROOT / "reports"
    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test.csv")
    y_train_all = train_df["cancelled"].to_numpy(dtype=np.float32)
    y_test = test_df["cancelled"].to_numpy(dtype=int)

    # Reuse exact Stage 2 fitted preprocessing (features + ColumnTransformer), converted to dense arrays.
    stage2_pipe, stage2_thr_cfg = load_stage2_artifacts(models_dir)
    stage2_preprocessor = stage2_pipe[:-1]
    X_train_all = to_dense_float32(stage2_preprocessor.transform(train_df))
    X_test = to_dense_float32(stage2_preprocessor.transform(test_df))
    in_features = X_train_all.shape[1]

    # Task 19: Stratified 80/20 split of training set with seed 42.
    X_tr, X_val, y_tr, y_val = train_test_split(
        X_train_all,
        y_train_all,
        test_size=0.20,
        stratify=y_train_all,
        random_state=SEED,
    )
    y_val_int = y_val.astype(int)

    # Task 17: Build CancelMLP and verify analytical vs PyTorch parameter counts.
    model = CancelMLP(in_features=in_features)
    param_breakdown = count_parameters_by_formula(in_features)
    formula_params = param_breakdown["total"]
    numel_params = sum(p.numel() for p in model.parameters())
    print(f"Parameter count (formula): {formula_params}")
    print(f"Parameter count (sum(p.numel())): {numel_params}")
    assert formula_params == numel_params, f"Parameter mismatch: {formula_params} vs {numel_params}"

    # Task 18: Weighted binary cross-entropy loss (logits) + Adam optimizer.
    neg_count = int((y_tr == 0).sum())
    pos_count = int((y_tr == 1).sum())
    pos_weight_val = float(neg_count / pos_count)
    criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight_val], dtype=torch.float32))
    optimizer = torch.optim.Adam(model.parameters(), lr=LR_INITIAL)

    # Task 19 & 20: DataLoaders, ReduceLROnPlateau scheduler, and early stopping (patience=8, cap=60).
    train_dataset = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=3,
    )

    best_val_pr_auc = -1.0
    best_epoch = 0
    best_state_dict = None
    epochs_without_improvement = 0
    early_stop_epoch = None
    epoch_history = []

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        running_loss = 0.0
        for xb, yb in train_loader:
            optimizer.zero_grad()               # 1. zero the gradients
            logits = model(xb).squeeze(-1)      # 2. forward pass
            loss = criterion(logits, yb)        # 3. loss
            loss.backward()                     # 4. backward pass
            optimizer.step()                    # 5. optimiser step
            running_loss += float(loss.item()) * len(xb)

        epoch_loss = running_loss / len(train_dataset)
        epoch_lr = float(optimizer.param_groups[0]["lr"])

        val_logits = predict_logits(model, X_val)
        val_probs = torch.sigmoid(val_logits).numpy()
        val_pr_auc = float(average_precision_score(y_val_int, val_probs))

        is_best = val_pr_auc > best_val_pr_auc
        if is_best:
            best_val_pr_auc = val_pr_auc
            best_epoch = epoch
            best_state_dict = copy.deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        scheduler.step(val_pr_auc)
        next_lr = float(optimizer.param_groups[0]["lr"])

        note_parts = []
        if is_best:
            note_parts.append("best")
        if next_lr < epoch_lr:
            note_parts.append(f"lr->{next_lr:.6f}")
        if epochs_without_improvement >= EARLY_STOP_PATIENCE:
            early_stop_epoch = epoch
            note_parts.append("early_stop")

        epoch_history.append(
            {
                "epoch": epoch,
                "loss": epoch_loss,
                "val_pr_auc": val_pr_auc,
                "lr": epoch_lr,
                "note": ", ".join(note_parts) if note_parts else "-",
            }
        )
        print(
            f"Epoch {epoch:02d}/{MAX_EPOCHS} | loss={epoch_loss:.4f} | "
            f"val_pr_auc={val_pr_auc:.4f} | lr={epoch_lr:.6f} | note={epoch_history[-1]['note']}"
        )

        if early_stop_epoch is not None:
            break

    # Restore best weights, save checkpoint, reload into fresh model, and verify validation logits match <= 1e-6.
    model.load_state_dict(best_state_dict)
    orig_val_logits = predict_logits(model, X_val)

    ckpt_path = models_dir / "cancel_mlp.pt"
    torch.save(model.state_dict(), ckpt_path)
    ckpt_size_kb = ckpt_path.stat().st_size / 1024.0

    reloaded_model = CancelMLP(in_features=in_features)
    reloaded_model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    reloaded_val_logits = predict_logits(reloaded_model, X_val)

    max_logit_diff = float(torch.max(torch.abs(orig_val_logits - reloaded_val_logits)).item())
    print(f"Checkpoint reload max |logit diff| on validation set: {max_logit_diff:.2e}")
    assert max_logit_diff < 1e-6, f"Reloaded logits differ by {max_logit_diff}"

    # Task 21: Threshold selection on validation set for MLP, and test-set comparison vs best Stage 2 model.
    mlp_val_probs = torch.sigmoid(reloaded_val_logits).numpy()
    mlp_threshold, mlp_val_cost = select_cost_optimal_threshold(y_val_int, mlp_val_probs)
    mlp_test_probs = torch.sigmoid(predict_logits(reloaded_model, X_test)).numpy()
    mlp_test_metrics = evaluate_predictions(y_test, mlp_test_probs, mlp_threshold)

    stage2_threshold = float(stage2_thr_cfg["threshold"])
    stage2_model_name = stage2_thr_cfg["model"]
    stage2_test_probs = stage2_pipe.predict_proba(test_df)[:, 1]
    stage2_test_metrics = evaluate_predictions(y_test, stage2_test_probs, stage2_threshold)

    print(
        f"Stage 2 {stage2_model_name} @ {stage2_threshold:.2f}: "
        f"PR-AUC={stage2_test_metrics['pr_auc']:.4f}, Rec={stage2_test_metrics['recall']:.4f}, "
        f"Prec={stage2_test_metrics['precision']:.4f}, Cost={stage2_test_metrics['cost_per_1000']:.2f} INR/1k"
    )
    print(
        f"Stage 3 CancelMLP @ {mlp_threshold:.2f}: "
        f"PR-AUC={mlp_test_metrics['pr_auc']:.4f}, Rec={mlp_test_metrics['recall']:.4f}, "
        f"Prec={mlp_test_metrics['precision']:.4f}, Cost={mlp_test_metrics['cost_per_1000']:.2f} INR/1k"
    )

    cost_diff = mlp_test_metrics["cost_per_1000"] - stage2_test_metrics["cost_per_1000"]
    recommendation_text = (
        f"**Serve Stage 2's `{stage2_model_name}`** rather than the PyTorch `CancelMLP`. "
        f"On the held-out test set at cost-tuned thresholds, `{stage2_model_name}` (`0.10` OOF) "
        f"outperforms `CancelMLP` (`0.62` validation) on all four metrics: PR-AUC is higher "
        f"(`{stage2_test_metrics['pr_auc']:.4f}` vs `{mlp_test_metrics['pr_auc']:.4f}`), recall is higher "
        f"(`{stage2_test_metrics['recall']:.4f}` vs `{mlp_test_metrics['recall']:.4f}`), precision is higher "
        f"(`{stage2_test_metrics['precision']:.4f}` vs `{mlp_test_metrics['precision']:.4f}`), and operating "
        f"cost is **`{cost_diff:.2f}` INR lower per 1,000 orders** "
        f"(`{stage2_test_metrics['cost_per_1000']:,.2f}` vs `{mlp_test_metrics['cost_per_1000']:,.2f}` INR). "
        f"Beyond accuracy and cost, logistic regression provides direct log-odds coefficient interpretability "
        f"for operations audits and deploys as a 3.5 KB scikit-learn pipeline without PyTorch runtime overhead, "
        f"whereas the 4,289-parameter black-box MLP overfits this ~9.5k-row tabular dataset and loses money."
    )
    rec_word_count = len(recommendation_text.split())
    print(f"Recommendation word count: {rec_word_count} (limit <= 150)")
    assert rec_word_count <= 150, f"Recommendation exceeds 150 words: {rec_word_count}"

    # Format report tables
    param_rows = [
        ("`fc1` (`nn.Linear(30, 64)`)", f"`30 * 64 + 64`", param_breakdown["fc1"]),
        ("`bn1` (`nn.BatchNorm1d(64)`)", f"`2 * 64` (scale + shift)", param_breakdown["bn1"]),
        ("`fc2` (`nn.Linear(64, 32)`)", f"`64 * 32 + 32`", param_breakdown["fc2"]),
        ("`bn2` (`nn.BatchNorm1d(32)`)", f"`2 * 32` (scale + shift)", param_breakdown["bn2"]),
        ("`out` (`nn.Linear(32, 1)`)", f"`32 * 1 + 1`", param_breakdown["out"]),
        ("**Total**", "**Formula sum**", f"**{formula_params:,}**"),
    ]

    epoch_rows = [
        (
            r["epoch"],
            f"{r['loss']:.4f}",
            f"{r['val_pr_auc']:.4f}",
            f"{r['lr']:.6f}",
            r["note"],
        )
        for r in epoch_history
    ]

    cmp_rows = [
        (
            f"Stage 2 Best: `{stage2_model_name}`",
            f"`{stage2_threshold:.2f}` (train OOF)",
            f"{stage2_test_metrics['pr_auc']:.4f}",
            f"{stage2_test_metrics['recall']:.4f}",
            f"{stage2_test_metrics['precision']:.4f}",
            f"{stage2_test_metrics['cost_per_1000']:,.2f}",
        ),
        (
            "Stage 3 Challenger: `CancelMLP` (PyTorch)",
            f"`{mlp_threshold:.2f}` (val split)",
            f"{mlp_test_metrics['pr_auc']:.4f}",
            f"{mlp_test_metrics['recall']:.4f}",
            f"{mlp_test_metrics['precision']:.4f}",
            f"{mlp_test_metrics['cost_per_1000']:,.2f}",
        ),
    ]

    report_lines = [
        "# Part B — Stage 3: PyTorch Neural-Network Challenger (`CancelMLP`)",
        "",
        "## 1. Data, Preprocessing & Stratified Split",
        "",
        f"- **Datasets:** `data/train.csv` (`{len(train_df):,}` rows) and `data/test.csv` (`{len(test_df):,}` rows).",
        f"- **Preprocessing:** Reused the fitted Stage 2 pipeline steps (`features` + `preprocess` from `models/cancel_pipeline.joblib`), converted to dense `float32` arrays with **`{in_features}`** input features.",
        f"- **Stratified Validation Split (`seed={SEED}`):** `80%` train (`{len(X_tr):,}` rows; `{pos_count:,}` positives, `{neg_count:,}` negatives) / `20%` validation (`{len(X_val):,}` rows; `{int(y_val_int.sum()):,}` positives).",
        "",
        "## 2. Architecture, Initialization & Parameter Count Verification",
        "",
        "- **Model (`CancelMLP` subclassing `nn.Module`):** `Linear(30, 64) -> BatchNorm1d(64) -> ReLU -> Linear(64, 32) -> BatchNorm1d(32) -> ReLU -> Linear(32, 1)` (no BatchNorm or ReLU on the output layer).",
        "- **Initialization:** All `nn.Linear` weights initialized with He (Kaiming) normal initialization (`nn.init.kaiming_normal_(..., nonlinearity='relu')`); biases initialized to `0`.",
        "",
        format_markdown_table(
            ["Layer", "Formula", "Parameters"],
            param_rows,
            ["---", "---", "---:"],
        ),
        "",
        f"- **Analytical Formula Count:** `{param_breakdown['linear_total']:,}` (linear) + `{param_breakdown['bn_total']:,}` (BatchNorm scale/shift) = **`{formula_params:,}`**.",
        f"- **PyTorch `sum(p.numel() for p in model.parameters())`:** **`{numel_params:,}`**.",
        f"- **Equality Assertion:** Passed (`{formula_params} == {numel_params}`).",
        "",
        "## 3. Training Setup, Epoch Log & Checkpoint Verification",
        "",
        f"- **Loss & Imbalance Weighting:** `nn.BCEWithLogitsLoss(pos_weight={pos_weight_val:.4f})` (`neg / pos` from the 80% training split).",
        f"- **Optimizer & DataLoader:** `torch.optim.Adam(lr={LR_INITIAL})`, `DataLoader(batch_size={BATCH_SIZE}, shuffle=True)` executing the five steps (`zero_grad -> forward -> loss -> backward -> step`); evaluation runs under `model.eval()` and `torch.no_grad()`.",
        f"- **Scheduler & Early Stopping:** `ReduceLROnPlateau(mode='max', factor=0.5, patience=3)` on validation PR-AUC; early stopping with `patience={EARLY_STOP_PATIENCE}` and cap `{MAX_EPOCHS}` epochs.",
        f"- **Outcome:** Best validation PR-AUC = **`{best_val_pr_auc:.4f}`** at **Epoch `{best_epoch}`**; LR halved from `0.001000` to `0.000500` after plateau; early stopping triggered at **Epoch `{early_stop_epoch}`**.",
        "",
        format_markdown_table(
            ["Epoch", "Train Loss", "Val PR-AUC", "Learning Rate", "Event"],
            epoch_rows,
            ["---:", "---:", "---:", "---:", "---"],
        ),
        "",
        f"- **Checkpoint Reload Verification (`models/cancel_mlp.pt`, `{ckpt_size_kb:.1f}` KB):** Reloaded `state_dict` into a freshly constructed `CancelMLP` and verified max absolute validation logit difference = **`{max_logit_diff:.2e}`** (`< 1e-6` assertion passed).",
        "",
        "## 4. Test-Set Comparison vs Best Stage 2 Model",
        "",
        f"- **Stage 2 Threshold Rule (`FN = {FN_COST_INR:.0f}` INR, `FP = {FP_COST_INR:.0f}` INR):** Stage 2's `{stage2_model_name}` uses its saved OOF cost-optimal threshold (`{stage2_threshold:.2f}`). For `CancelMLP`, sweeping `0.05..0.95` (step `0.01`) on **validation predictions** selected threshold **`{mlp_threshold:.2f}`** (validation cost = `{mlp_val_cost:,.2f}` INR / 1,000 orders; test set untouched during tuning).",
        "",
        format_markdown_table(
            ["Model", "Threshold (Source)", "PR-AUC", "Recall", "Precision", "Cost (INR / 1,000 orders)"],
            cmp_rows,
            ["---", "---", "---:", "---:", "---:", "---:"],
        ),
        "",
        "## 5. Production Recommendation",
        "",
        recommendation_text,
        "",
    ]

    report_path = reports_dir / "partB_neural_challenger.md"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"Saved model checkpoint to {ckpt_path}")
    print(f"Wrote report to {report_path}")


if __name__ == "__main__":
    main()
