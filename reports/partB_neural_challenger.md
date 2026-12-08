# Part B — Stage 3: PyTorch Neural-Network Challenger (`CancelMLP`)

## 1. Data, Preprocessing & Stratified Split

- **Datasets:** `data/train.csv` (`9,568` rows) and `data/test.csv` (`2,392` rows).
- **Preprocessing:** Reused the fitted Stage 2 pipeline steps (`features` + `preprocess` from `models/cancel_pipeline.joblib`), converted to dense `float32` arrays with **`30`** input features.
- **Stratified Validation Split (`seed=42`):** `80%` train (`7,654` rows; `501` positives, `7,153` negatives) / `20%` validation (`1,914` rows; `125` positives).

## 2. Architecture, Initialization & Parameter Count Verification

- **Model (`CancelMLP` subclassing `nn.Module`):** `Linear(30, 64) -> BatchNorm1d(64) -> ReLU -> Linear(64, 32) -> BatchNorm1d(32) -> ReLU -> Linear(32, 1)` (no BatchNorm or ReLU on the output layer).
- **Initialization:** All `nn.Linear` weights initialized with He (Kaiming) normal initialization (`nn.init.kaiming_normal_(..., nonlinearity='relu')`); biases initialized to `0`.

| Layer | Formula | Parameters |
| --- | --- | ---: |
| `fc1` (`nn.Linear(30, 64)`) | `30 * 64 + 64` | 1984 |
| `bn1` (`nn.BatchNorm1d(64)`) | `2 * 64` (scale + shift) | 128 |
| `fc2` (`nn.Linear(64, 32)`) | `64 * 32 + 32` | 2080 |
| `bn2` (`nn.BatchNorm1d(32)`) | `2 * 32` (scale + shift) | 64 |
| `out` (`nn.Linear(32, 1)`) | `32 * 1 + 1` | 33 |
| **Total** | **Formula sum** | **4,289** |

- **Analytical Formula Count:** `4,097` (linear) + `192` (BatchNorm scale/shift) = **`4,289`**.
- **PyTorch `sum(p.numel() for p in model.parameters())`:** **`4,289`**.
- **Equality Assertion:** Passed (`4289 == 4289`).

## 3. Training Setup, Epoch Log & Checkpoint Verification

- **Loss & Imbalance Weighting:** `nn.BCEWithLogitsLoss(pos_weight=14.2774)` (`neg / pos` from the 80% training split).
- **Optimizer & DataLoader:** `torch.optim.Adam(lr=0.001)`, `DataLoader(batch_size=256, shuffle=True)` executing the five steps (`zero_grad -> forward -> loss -> backward -> step`); evaluation runs under `model.eval()` and `torch.no_grad()`.
- **Scheduler & Early Stopping:** `ReduceLROnPlateau(mode='max', factor=0.5, patience=3)` on validation PR-AUC; early stopping with `patience=8` and cap `60` epochs.
- **Outcome:** Best validation PR-AUC = **`0.2828`** at **Epoch `10`**; LR halved from `0.001000` to `0.000500` after plateau; early stopping triggered at **Epoch `18`**.

| Epoch | Train Loss | Val PR-AUC | Learning Rate | Event |
| ---: | ---: | ---: | ---: | --- |
| 1 | 1.3357 | 0.1159 | 0.001000 | best |
| 2 | 1.1805 | 0.1850 | 0.001000 | best |
| 3 | 1.1137 | 0.2112 | 0.001000 | best |
| 4 | 1.0782 | 0.2397 | 0.001000 | best |
| 5 | 1.0474 | 0.2529 | 0.001000 | best |
| 6 | 1.0237 | 0.2664 | 0.001000 | best |
| 7 | 1.0054 | 0.2733 | 0.001000 | best |
| 8 | 0.9857 | 0.2772 | 0.001000 | best |
| 9 | 0.9680 | 0.2769 | 0.001000 | - |
| 10 | 0.9556 | 0.2828 | 0.001000 | best |
| 11 | 0.9496 | 0.2826 | 0.001000 | - |
| 12 | 0.9333 | 0.2759 | 0.001000 | - |
| 13 | 0.9173 | 0.2786 | 0.001000 | - |
| 14 | 0.9131 | 0.2769 | 0.001000 | lr->0.000500 |
| 15 | 0.8913 | 0.2782 | 0.000500 | - |
| 16 | 0.8861 | 0.2758 | 0.000500 | - |
| 17 | 0.8761 | 0.2694 | 0.000500 | - |
| 18 | 0.8708 | 0.2709 | 0.000500 | lr->0.000250, early_stop |

- **Checkpoint Reload Verification (`models/cancel_mlp.pt`, `22.7` KB):** Reloaded `state_dict` into a freshly constructed `CancelMLP` and verified max absolute validation logit difference = **`0.00e+00`** (`< 1e-6` assertion passed).

## 4. Test-Set Comparison vs Best Stage 2 Model

- **Stage 2 Threshold Rule (`FN = 120` INR, `FP = 15` INR):** Stage 2's `(a) LogisticRegression (default)` uses its saved OOF cost-optimal threshold (`0.10`). For `CancelMLP`, sweeping `0.05..0.95` (step `0.01`) on **validation predictions** selected threshold **`0.62`** (validation cost = `5,642.63` INR / 1,000 orders; test set untouched during tuning).

| Model | Threshold (Source) | PR-AUC | Recall | Precision | Cost (INR / 1,000 orders) |
| --- | --- | ---: | ---: | ---: | ---: |
| Stage 2 Best: `(a) LogisticRegression (default)` | `0.10` (train OOF) | 0.3308 | 0.5860 | 0.2130 | 5,392.98 |
| Stage 3 Challenger: `CancelMLP` (PyTorch) | `0.62` (val split) | 0.2925 | 0.5223 | 0.1952 | 5,882.11 |

## 5. Production Recommendation

**Serve Stage 2's `(a) LogisticRegression (default)`** rather than the PyTorch `CancelMLP`. On the held-out test set at cost-tuned thresholds, `(a) LogisticRegression (default)` (`0.10` OOF) outperforms `CancelMLP` (`0.62` validation) on all four metrics: PR-AUC is higher (`0.3308` vs `0.2925`), recall is higher (`0.5860` vs `0.5223`), precision is higher (`0.2130` vs `0.1952`), and operating cost is **`489.13` INR lower per 1,000 orders** (`5,392.98` vs `5,882.11` INR). Beyond accuracy and cost, logistic regression provides direct log-odds coefficient interpretability for operations audits and deploys as a 3.5 KB scikit-learn pipeline without PyTorch runtime overhead, whereas the 4,289-parameter black-box MLP overfits this ~9.5k-row tabular dataset and loses money.
