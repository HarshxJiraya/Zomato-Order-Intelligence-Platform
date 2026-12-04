"""Part A end-to-end data cleaning, splitting, auditing, NumPy verification, and statistical testing."""

from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.cleaning import (
    clean_orders,
    flag_outliers,
    impute_train_test,
    load_raw_orders,
    validate_cleaned_orders,
)


def resolve_data_file(filename):
    """Return path in data/raw if present, otherwise fall back to data/."""
    raw_path = PROJECT_ROOT / "data" / "raw" / filename
    return raw_path if raw_path.exists() else PROJECT_ROOT / "data" / filename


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


def compute_data_quality_metrics(raw_df, cleaned_df):
    """Compute exact row counts for accuracy, completeness, consistency, and timeliness defects."""
    dedup_df = raw_df.drop_duplicates(keep="first")

    items_zero = int((dedup_df["items"] == 0).sum())
    neg_dist = int((dedup_df["distance_km"] < 0).sum())
    accuracy_rows = int(((dedup_df["items"] == 0) | (dedup_df["distance_km"] < 0)).sum())

    weather_na_text = int((dedup_df["weather"].astype(str).str.strip() == "NA").sum())
    tracked_cols = ["distance_km", "prep_time_min", "rider_load", "weather"]
    true_na_rows = int(dedup_df[tracked_cols].isna().any(axis=1).sum())
    completeness_rows = int(
        (dedup_df[tracked_cols].isna().any(axis=1) | (dedup_df["weather"].astype(str).str.strip() == "NA")).sum()
    )

    slash_dates = int(dedup_df["order_ts"].astype(str).str.contains("/", regex=False).sum())
    canonical_cities = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}
    city_variants = int((~dedup_df["city"].isin(canonical_cities)).sum())
    inr_text = int(dedup_df["order_value_inr"].astype(str).str.contains("INR", regex=False).sum())
    consistency_rows = int(
        (
            dedup_df["order_ts"].astype(str).str.contains("/", regex=False)
            | (~dedup_df["city"].isin(canonical_cities))
            | dedup_df["order_value_inr"].astype(str).str.contains("INR", regex=False)
        ).sum()
    )

    out_of_window = int(
        (
            (cleaned_df["order_ts"] < pd.Timestamp("2026-01-01 00:00"))
            | (cleaned_df["order_ts"] > pd.Timestamp("2026-04-30 23:59"))
        ).sum()
    )

    return [
        (
            "Accuracy",
            f"Impossible `items == 0` ({items_zero} rows) and negative `distance_km < 0` ({neg_dist} rows) in deduplicated data",
            f"{accuracy_rows:,} rows (deduplicated)",
            "Cleaning step 4 (remove impossible values)",
        ),
        (
            "Completeness",
            f"Missing numeric/weather cells ({true_na_rows:,} rows) plus string `'NA'` in `weather` ({weather_na_text:,} rows)",
            f"{completeness_rows:,} rows (deduplicated)",
            "Cleaning step 2 (`'NA'` -> `NaN`) & Task 4b (train-only imputation)",
        ),
        (
            "Consistency",
            f"Mixed date formats (`%d/%m/%Y %H:%M`: {slash_dates:,} rows), city casing/spaces/`Bangalore` ({city_variants:,} rows), `'INR ...'` text ({inr_text:,} rows)",
            f"{consistency_rows:,} unique rows (deduplicated)",
            "Cleaning step 2 (standardise strings) & Cleaning step 3 (correct types)",
        ),
        (
            "Timeliness",
            "Timestamps outside `[2026-01-01 00:00, 2026-04-30 23:59]` or in the future",
            f"None found ({out_of_window} rows)",
            "Verified in Task 3 assertions (no rows removed)",
        ),
    ]


def build_report_sections(raw_df, cleaned_df, train_imp, merged, city_weather_pd, city_pct_pd, max_diff_pct, max_diff_mat):
    """Build Markdown sections for merges, NumPy parity, exploratory analysis, and hypothesis tests."""
    sections = []

    sections.append("## Task 5 & 6: Training Merge, Aggregations, and NumPy Verification\n")
    sections.append(
        "All merges were performed on `data/train_imputed.csv` (training rows only: "
        f"{len(train_imp):,} rows) with `indicator='_merge_restaurant'` and `indicator='_merge_customer'`, "
        "yielding zero `left_only` rows in both indicators.\n"
    )

    cw_rows = [
        (
            row["city"],
            row["weather"],
            f"{row['mean_delivery_time_min']:.4f}",
            f"{int(row['order_count']):,}",
            f"{row['cancellation_rate'] * 100:.2f}%",
        )
        for _, row in city_weather_pd.iterrows()
    ]
    sections.append("### Mean Delivery Time, Order Count, and Cancellation Rate by City and Weather\n")
    sections.append(
        format_markdown_table(
            ["City", "Weather", "Mean Delivery Time (min)", "Order Count", "Cancellation Rate"],
            cw_rows,
            ["---", "---", "---:", "---:", "---:"],
        )
        + "\n"
    )

    pct_rows = [(city, f"{pct:.4f}%") for city, pct in city_pct_pd.items()]
    sections.append("### Percentage of Orders with `delivery_time_min > 60` by City\n")
    sections.append(
        format_markdown_table(
            ["City", "Orders > 60 min (%)"],
            pct_rows,
            ["---", "---:"],
        )
        + "\n"
    )

    sections.append(
        f"**NumPy vs Pandas Max Absolute Difference:** per-city >60 min percentage = `{max_diff_pct:.2e}`, "
        f"5x3 city-by-weather mean delivery matrix = `{max_diff_mat:.2e}` (both strictly below `1e-6`).\n"
    )

    sections.append("## Task 7: Exploratory Analysis (Training Set Only)\n")
    skew_rows = []
    for col in ["delivery_time_min", "order_value_inr"]:
        raw_skew = float(train_imp[col].skew())
        log_skew = float(np.log1p(train_imp[col]).skew())
        skew_rows.append((f"`{col}`", f"{raw_skew:.4f}", f"{log_skew:.4f}"))

    sections.append("### Skewness Before and After `log1p` Transform\n")
    sections.append(
        format_markdown_table(
            ["Feature", "Skewness (Raw)", "Skewness (`log1p`)"],
            skew_rows,
            ["---", "---:", "---:"],
        )
        + "\n"
    )

    numeric_cols = [
        col
        for col in train_imp.select_dtypes(include=[np.number]).columns
        if col not in {"order_id", "customer_id", "restaurant_id", "delivery_time_min"}
    ]
    corrs = train_imp[numeric_cols].corrwith(train_imp["delivery_time_min"]).dropna()
    top3 = corrs.reindex(corrs.abs().sort_values(ascending=False).index[:3])
    corr_rows = [(f"`{feat}`", f"{val:.4f}") for feat, val in top3.items()]

    sections.append("### Top 3 Numeric Features Most Correlated with `delivery_time_min`\n")
    sections.append(
        format_markdown_table(
            ["Feature", "Pearson Correlation (`r`)"],
            corr_rows,
            ["---", "---:"],
        )
        + "\n"
    )

    dq_rows = compute_data_quality_metrics(raw_df, cleaned_df)
    sections.append("### Data-Quality Dimensions Summary\n")
    sections.append(
        format_markdown_table(
            ["Dimension", "Concrete Defect Found", "Affected Rows", "Cleaning Step That Fixed It"],
            dq_rows,
        )
        + "\n"
    )

    sections.append("## Task 8: Statistical Hypothesis Tests (Imputed Training Set)\n")
    alpha = 0.05

    clear_dt = train_imp.loc[train_imp["weather"] == "clear", "delivery_time_min"]
    rain_dt = train_imp.loc[train_imp["weather"] == "rain", "delivery_time_min"]
    clear_sample = clear_dt.sample(n=500, random_state=42)
    rain_sample = rain_dt.sample(n=500, random_state=42)
    sw_clear_stat, sw_clear_p = stats.shapiro(clear_sample)
    sw_rain_stat, sw_rain_p = stats.shapiro(rain_sample)

    both_normal = (sw_clear_p >= alpha) and (sw_rain_p >= alpha)
    if both_normal:
        t1_name = "Independent Two-Sample t-test"
        t1_stat, t1_p = stats.ttest_ind(clear_dt, rain_dt, equal_var=False)
        t1_just = "Both 500-row Shapiro-Wilk tests did not reject normality (p >= 0.05), supporting a parametric t-test."
    else:
        t1_name = "Mann-Whitney U test"
        t1_stat, t1_p = stats.mannwhitneyu(clear_dt, rain_dt, alternative="two-sided")
        t1_just = (
            f"Shapiro-Wilk rejected normality for at least one sample (clear p={sw_clear_p:.4e}, "
            f"rain p={sw_rain_p:.4e} < 0.05), so the non-parametric Mann-Whitney U test is used."
        )

    t1_decision = (
        f"Reject H0 (p = {t1_p:.4e} < 0.05): rain weather is associated with significantly longer delivery times "
        f"(rain mean {rain_dt.mean():.2f} min vs clear mean {clear_dt.mean():.2f} min), so ETAs and rider dispatch buffers should expand during rain."
        if t1_p < alpha
        else f"Fail to reject H0 (p = {t1_p:.4f} >= 0.05): there is insufficient evidence of a delivery-time difference between clear and rain weather."
    )

    sections.append("### Test 1: Delivery Time in `clear` vs `rain` Weather\n")
    sections.append(
        f"- **Shapiro-Wilk (n=500, seed=42):** `clear` W = {sw_clear_stat:.4f} (p = {sw_clear_p:.4e}); "
        f"`rain` W = {sw_rain_stat:.4f} (p = {sw_rain_p:.4e}).\n"
        f"- **Test Chosen:** {t1_name}. {t1_just}\n"
        f"- **H0:** Delivery time distributions in `clear` and `rain` weather are equal.\n"
        f"- **H1:** Delivery time distributions in `clear` and `rain` weather differ.\n"
        f"- **Test Statistic:** {t1_stat:,.2f}\n"
        f"- **p-value:** {t1_p:.4e}\n"
        f"- **Significance Level:** {alpha}\n"
        f"- **Decision:** {t1_decision}\n"
    )

    city_names = sorted(train_imp["city"].unique())
    city_groups = [train_imp.loc[train_imp["city"] == c, "delivery_time_min"].to_numpy() for c in city_names]
    if both_normal:
        t2_name = "One-way ANOVA"
        t2_stat, t2_p = stats.f_oneway(*city_groups)
    else:
        t2_name = "Kruskal-Wallis H test"
        t2_stat, t2_p = stats.kruskal(*city_groups)

    if t2_p < alpha:
        t2_decision = (
            f"Reject H0 (p = {t2_p:.4e} < 0.05): delivery times differ significantly across cities, "
            "meaning ETA calibration and rider capacity planning should be localised by city rather than using one national baseline."
        )
    else:
        t2_decision = (
            f"Fail to reject H0 (p = {t2_p:.4f} >= 0.05): delivery times do not differ significantly across the five cities, "
            "indicating that a unified national ETA baseline is consistent across markets and city-level SLA adjustments are unnecessary."
        )

    sections.append("### Test 2: Delivery Time Across the Five Cities\n")
    sections.append(
        f"- **Test Chosen:** {t2_name} (selected based on the Step 1 Shapiro-Wilk normality check).\n"
        f"- **H0:** All five cities have identical delivery time distributions (or means).\n"
        f"- **H1:** At least one city differs in delivery time distribution (or mean).\n"
        f"- **Test Statistic:** {t2_stat:.4f}\n"
        f"- **p-value:** {t2_p:.4f}\n"
        f"- **Significance Level:** {alpha}\n"
        f"- **Decision:** {t2_decision}\n"
    )

    observed = pd.crosstab(train_imp["payment_mode"], train_imp["cancelled"])
    chi2_stat, chi2_p, chi2_dof, expected_arr = stats.chi2_contingency(observed)
    expected_df = pd.DataFrame(expected_arr, index=observed.index, columns=observed.columns)

    obs_rows = [(idx, f"{int(row[0]):,}", f"{int(row[1]):,}") for idx, row in observed.iterrows()]
    exp_rows = [(idx, f"{row[0]:.2f}", f"{row[1]:.2f}") for idx, row in expected_df.iterrows()]

    t3_decision = (
        f"Reject H0 (p = {chi2_p:.4e} < 0.05): payment mode and cancellation rate are statistically associated, "
        "highlighting higher-risk payment cohorts (such as COD) that merit targeted pre-confirmation or deposit nudges."
        if chi2_p < alpha
        else f"Fail to reject H0 (p = {chi2_p:.4f} >= 0.05): there is no significant association between payment mode and order cancellation."
    )

    sections.append("### Test 3: Independence of `payment_mode` and `cancelled`\n")
    sections.append(
        f"- **H0:** `payment_mode` and `cancelled` are statistically independent.\n"
        f"- **H1:** `payment_mode` and `cancelled` are not independent.\n"
        f"- **Test Statistic (Chi-square, dof={chi2_dof}):** {chi2_stat:.4f}\n"
        f"- **p-value:** {chi2_p:.4e}\n"
        f"- **Significance Level:** {alpha}\n"
        f"- **Decision:** {t3_decision}\n"
        "- **Causality Note:** A significant association does not prove that payment mode causes cancellation because unadjusted observational data can reflect confounding factors—such as order value, delivery distance, weather, or customer segment—that influence both payment choice and cancellation risk.\n"
    )
    sections.append("**Observed Frequency Table (`payment_mode` x `cancelled`):**\n")
    sections.append(
        format_markdown_table(["Payment Mode", "Not Cancelled (0)", "Cancelled (1)"], obs_rows, ["---", "---:", "---:"])
        + "\n"
    )
    sections.append("**Expected Frequency Table (`payment_mode` x `cancelled`):**\n")
    sections.append(
        format_markdown_table(["Payment Mode", "Not Cancelled (0)", "Cancelled (1)"], exp_rows, ["---", "---:", "---:"])
        + "\n"
    )

    dt_series = train_imp["delivery_time_min"]
    n_obs = len(dt_series)
    x_bar = float(dt_series.mean())
    s_std = float(dt_series.std(ddof=1))
    se = s_std / np.sqrt(n_obs)
    ci_low = x_bar - 1.96 * se
    ci_high = x_bar + 1.96 * se

    sections.append("### Test 4: 95% Confidence Interval of Mean `delivery_time_min` & Error Definitions\n")
    sections.append(
        f"- **Sample Mean (`x-bar`):** {x_bar:.4f} min (`n = {n_obs:,}`, `s = {s_std:.4f}` min)\n"
        f"- **95% Confidence Interval (`x-bar +/- 1.96 * s / sqrt(n)`):** `[{ci_low:.4f}, {ci_high:.4f}]` minutes\n"
        "- **CI Interpretation:** If we repeatedly drew independent training samples of this size and computed this interval each time, 95% of those constructed intervals would capture the true population mean delivery time.\n"
        "- **Type I vs Type II Error (Test 1):** A Type I error would mean concluding that `clear` and `rain` delivery times differ when they are actually equal in the population (causing unnecessary rain surge buffers), whereas a Type II error would mean failing to detect a true rain delay difference when one exists (leaving customers with inaccurate ETAs during rain).\n"
    )

    return "\n".join(sections)


def main():
    """Execute the full Part A pipeline from raw load through audit report generation."""
    audit_path = PROJECT_ROOT / "reports" / "partA_data_audit.md"
    raw_df = load_raw_orders(resolve_data_file("orders.csv"))
    cleaned_df = clean_orders(raw_df, audit_path=str(audit_path))
    validate_cleaned_orders(cleaned_df)
    print(f"Cleaned row count: {len(cleaned_df)}")

    train_df, test_df = train_test_split(
        cleaned_df,
        test_size=0.2,
        random_state=42,
        stratify=cleaned_df["cancelled"],
    )
    train_df = train_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    train_df, test_df = flag_outliers(train_df, test_df, audit_path=str(audit_path))
    print(
        f"Outlier flags (is_value_outlier == 1): "
        f"train={int(train_df['is_value_outlier'].sum())} / {len(train_df)}, "
        f"test={int(test_df['is_value_outlier'].sum())} / {len(test_df)}"
    )

    data_dir = PROJECT_ROOT / "data"
    train_df.to_csv(data_dir / "train.csv", index=False)
    test_df.to_csv(data_dir / "test.csv", index=False)

    train_imp, test_imp = impute_train_test(train_df, test_df, audit_path=str(audit_path))
    train_imp.to_csv(data_dir / "train_imputed.csv", index=False)
    test_imp.to_csv(data_dir / "test_imputed.csv", index=False)

    train_imp_loaded = pd.read_csv(data_dir / "train_imputed.csv")
    restaurants = pd.read_csv(resolve_data_file("restaurants.csv"))
    customers = pd.read_csv(resolve_data_file("customers.csv"))

    merged = train_imp_loaded.merge(
        restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant"
    )
    merged = merged.merge(
        customers.drop(columns=["city"]), on="customer_id", how="left", indicator="_merge_customer"
    )
    assert not (merged["_merge_restaurant"] == "left_only").any(), "Unmatched restaurant_id rows found"
    assert not (merged["_merge_customer"] == "left_only").any(), "Unmatched customer_id rows found"

    city_weather_pd = merged.groupby(["city", "weather"], as_index=False).agg(
        mean_delivery_time_min=("delivery_time_min", "mean"),
        order_count=("order_id", "count"),
        cancellation_rate=("cancelled", "mean"),
    )
    city_pct_pd = (
        merged.assign(above_60=(merged["delivery_time_min"] > 60).astype(float) * 100.0)
        .groupby("city")["above_60"]
        .mean()
        .sort_index()
    )

    dt_arr = merged["delivery_time_min"].to_numpy(dtype=float)
    city_arr = merged["city"].to_numpy()
    weather_arr = merged["weather"].to_numpy()

    cities = np.array(sorted(merged["city"].unique()))
    weathers = np.array(sorted(merged["weather"].unique()))

    city_mask = city_arr[:, None] == cities[None, :]
    pct_above60_np = ((dt_arr[:, None] > 60) & city_mask).sum(axis=0) / city_mask.sum(axis=0) * 100.0

    cw_mask = (
        (city_arr[:, None, None] == cities[None, :, None])
        & (weather_arr[:, None, None] == weathers[None, None, :])
    )
    mean_matrix_np = (dt_arr[:, None, None] * cw_mask).sum(axis=0) / cw_mask.sum(axis=0)

    pct_above60_pd_arr = city_pct_pd.reindex(cities).to_numpy(dtype=float)
    mean_matrix_pd_arr = (
        city_weather_pd.pivot(index="city", columns="weather", values="mean_delivery_time_min")
        .reindex(index=cities, columns=weathers)
        .to_numpy(dtype=float)
    )

    max_diff_pct = float(np.max(np.abs(pct_above60_np - pct_above60_pd_arr)))
    max_diff_mat = float(np.max(np.abs(mean_matrix_np - mean_matrix_pd_arr)))
    assert max_diff_pct < 1e-6, f"Per-city >60% mismatch: {max_diff_pct}"
    assert max_diff_mat < 1e-6, f"5x3 city-weather mean mismatch: {max_diff_mat}"

    print(f"NumPy vs pandas max abs diff (per-city >60 min %): {max_diff_pct:.2e}")
    print(f"NumPy vs pandas max abs diff (5x3 city-weather mean): {max_diff_mat:.2e}")

    report_tail = build_report_sections(
        raw_df=raw_df,
        cleaned_df=cleaned_df,
        train_imp=train_imp_loaded,
        merged=merged,
        city_weather_pd=city_weather_pd,
        city_pct_pd=city_pct_pd,
        max_diff_pct=max_diff_pct,
        max_diff_mat=max_diff_mat,
    )
    existing_audit = audit_path.read_text(encoding="utf-8")
    audit_path.write_text(existing_audit.rstrip() + "\n\n" + report_tail, encoding="utf-8")
    print(f"Audit report written to {audit_path}")


if __name__ == "__main__":
    main()
