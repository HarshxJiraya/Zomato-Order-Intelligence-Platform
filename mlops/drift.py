"""Feature drift detection (KS test + quantile/categorical PSI) for tabular inputs."""

from pathlib import Path
import sys
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

MONITORED_NUMERIC_FEATURES = [
    ("items", True),
    ("order_value_inr", True),
    ("distance_km", True),
    ("prep_time_min", False),  # Excluded in Part B leakage register
    ("rider_load", True),
    ("promo_used", True),
]
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]


def classify_psi_flag(psi_value: float) -> str:
    """Classify PSI magnitude into no drift (<0.1), monitor (0.1..0.2), or significant drift (>0.2)."""
    if psi_value < 0.1:
        return "no drift"
    if psi_value <= 0.2:
        return "monitor"
    return "significant drift"


def compute_numeric_psi(ref_values: np.ndarray, cur_values: np.ndarray, n_quantiles: int = 10) -> tuple[float, int]:
    """Compute quantile-binned PSI dropping duplicate edges and substituting 1e-4 for empty bins."""
    raw_edges = np.quantile(ref_values, np.linspace(0.0, 1.0, n_quantiles + 1))
    unique_edges = np.unique(raw_edges)
    n_bins = max(1, len(unique_edges) - 1)

    if n_bins == 1:
        return 0.0, 1

    bins = unique_edges.astype(float).copy()
    bins[0] = -np.inf
    bins[-1] = np.inf

    ref_counts, _ = np.histogram(ref_values, bins=bins)
    cur_counts, _ = np.histogram(cur_values, bins=bins)

    ref_share = ref_counts / float(ref_counts.sum())
    cur_share = cur_counts / float(cur_counts.sum())

    expected = np.where(ref_share == 0.0, 1e-4, ref_share)
    actual = np.where(cur_share == 0.0, 1e-4, cur_share)
    psi = float(np.sum((actual - expected) * np.log(actual / expected)))
    return psi, n_bins


def compute_categorical_psi(ref_series: pd.Series, cur_series: pd.Series, categories: list[str]) -> tuple[float, int, dict[str, int], dict[str, int]]:
    """Compute categorical PSI treating missing values as an explicit 'missing' category."""
    ref_clean = ref_series.fillna("missing").astype(str)
    cur_clean = cur_series.fillna("missing").astype(str)

    ref_counts = {cat: int((ref_clean == cat).sum()) for cat in categories}
    cur_counts = {cat: int((cur_clean == cat).sum()) for cat in categories}

    ref_total = float(sum(ref_counts.values()))
    cur_total = float(sum(cur_counts.values()))

    expected = np.array([ref_counts[c] / ref_total for c in categories], dtype=float)
    actual = np.array([cur_counts[c] / cur_total for c in categories], dtype=float)

    expected = np.where(expected == 0.0, 1e-4, expected)
    actual = np.where(actual == 0.0, 1e-4, actual)
    psi = float(np.sum((actual - expected) * np.log(actual / expected)))
    return psi, len(categories), ref_counts, cur_counts


def build_shifted_test_set(test_df: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Shift distance_km by +4 and relabel non-heavy_rain rows to heavy_rain until 25% share."""
    shifted = test_df.copy()
    shifted["distance_km"] = shifted["distance_km"] + 4.0

    n_rows = len(shifted)
    target_heavy = int(round(0.25 * n_rows))
    is_heavy = shifted["weather"].fillna("missing").astype(str) == "heavy_rain"
    initial_heavy = int(is_heavy.sum())
    n_to_relabel = max(0, target_heavy - initial_heavy)

    rng = np.random.default_rng(seed)
    eligible_idx = shifted.index[~is_heavy].to_numpy()
    chosen_idx = rng.choice(eligible_idx, size=n_to_relabel, replace=False)
    shifted.loc[chosen_idx, "weather"] = "heavy_rain"

    meta = {
        "n_rows": n_rows,
        "initial_heavy_rain": initial_heavy,
        "relabelled_rows": n_to_relabel,
        "final_heavy_rain": int((shifted["weather"].fillna("missing").astype(str) == "heavy_rain").sum()),
        "final_heavy_share": float((shifted["weather"].fillna("missing").astype(str) == "heavy_rain").mean()),
    }
    return shifted, meta


def compare_datasets(ref_df: pd.DataFrame, cur_df: pd.DataFrame) -> dict[str, Any]:
    """Compute KS tests and PSI for all six numeric inputs plus four-category weather."""
    numeric_rows = []
    for col, is_model_feature in MONITORED_NUMERIC_FEATURES:
        ref_vals = ref_df[col].dropna().to_numpy(dtype=float)
        cur_vals = cur_df[col].dropna().to_numpy(dtype=float)
        ks_stat, ks_p = stats.ks_2samp(ref_vals, cur_vals)
        psi_val, n_bins = compute_numeric_psi(ref_vals, cur_vals, n_quantiles=10)
        numeric_rows.append(
            {
                "feature": col,
                "model_feature": is_model_feature,
                "note": "model feature" if is_model_feature else "not a model feature",
                "bins": n_bins,
                "ks_stat": float(ks_stat),
                "ks_pvalue": float(ks_p),
                "psi": psi_val,
                "flag": classify_psi_flag(psi_val),
            }
        )

    w_psi, w_bins, ref_w_counts, cur_w_counts = compute_categorical_psi(
        ref_df["weather"], cur_df["weather"], WEATHER_CATEGORIES
    )
    weather_row = {
        "feature": "weather",
        "model_feature": True,
        "note": "model feature (4 categories)",
        "bins": w_bins,
        "ks_stat": None,
        "ks_pvalue": None,
        "psi": w_psi,
        "flag": classify_psi_flag(w_psi),
        "ref_counts": ref_w_counts,
        "cur_counts": cur_w_counts,
    }
    return {
        "numeric": numeric_rows,
        "weather": weather_row,
    }


def format_drift_table(results: dict[str, Any]) -> str:
    """Render numeric + weather drift metrics as a readable CLI table."""
    header = (
        f"{'Feature':<16} {'Role':<20} {'Bins':>4} {'KS Stat':>10} "
        f"{'KS p-val':>12} {'PSI':>10} {'Status':<18}"
    )
    lines = [header, "-" * len(header)]
    for row in results["numeric"]:
        lines.append(
            f"{row['feature']:<16} {row['note']:<20} {row['bins']:>4d} "
            f"{row['ks_stat']:>10.4f} {row['ks_pvalue']:>12.4e} {row['psi']:>10.4f} {row['flag']:<18}"
        )
    w = results["weather"]
    lines.append(
        f"{w['feature']:<16} {w['note']:<20} {w['bins']:>4d} "
        f"{'N/A':>10} {'N/A':>12} {w['psi']:>10.4f} {w['flag']:<18}"
    )
    return "\n".join(lines)


def main() -> None:
    """Run drift analysis comparing data/train.csv vs (a) data/test.csv and (b) shifted test set."""
    train_df = pd.read_csv(PROJECT_ROOT / "data" / "train.csv")
    test_df = pd.read_csv(PROJECT_ROOT / "data" / "test.csv")
    shifted_df, shift_meta = build_shifted_test_set(test_df, seed=42)

    res_test = compare_datasets(train_df, test_df)
    res_shifted = compare_datasets(train_df, shifted_df)

    print(
        f"Reference rows: {len(train_df)} (missing weather={res_test['weather']['ref_counts']['missing']}) | "
        f"Test rows: {len(test_df)} (missing weather={res_test['weather']['cur_counts']['missing']})"
    )
    print("\n=== (a) Reference (data/train.csv) vs Unshifted Test (data/test.csv) ===")
    print(format_drift_table(res_test))
    print("Weather counts (train):", res_test["weather"]["ref_counts"])
    print("Weather counts (test): ", res_test["weather"]["cur_counts"])

    print(
        f"\n=== (b) Reference (data/train.csv) vs Shifted Test "
        f"(distance_km+4, heavy_rain {shift_meta['initial_heavy_rain']}->{shift_meta['final_heavy_rain']}/"
        f"{shift_meta['n_rows']} = {shift_meta['final_heavy_share']:.2%}, "
        f"relabelled={shift_meta['relabelled_rows']}) ==="
    )
    print(format_drift_table(res_shifted))
    print("Weather counts (shifted):", res_shifted["weather"]["cur_counts"])


if __name__ == "__main__":
    main()
