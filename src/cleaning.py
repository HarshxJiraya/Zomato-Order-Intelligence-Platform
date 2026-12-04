"""Data loading, deterministic cleaning, outlier flagging, and training-only imputation."""

from pathlib import Path
import numpy as np
import pandas as pd

MISSING_TRACKED_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
EXPECTED_CITIES = {"Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"}


def count_tracked_missing(df):
    """Return total missing cell count across the four tracked columns."""
    return int(df[MISSING_TRACKED_COLS].isna().sum().sum())


def load_raw_orders(path=None):
    """Load raw orders CSV keeping literal 'NA' strings intact for explicit cleaning."""
    if path is None:
        raw_candidate = Path("data/raw/orders.csv")
        path = raw_candidate if raw_candidate.exists() else Path("data/orders.csv")
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def write_audit_table(rows, audit_path="reports/partA_data_audit.md"):
    """Write or initialize the Part A audit report with the step-by-step audit table."""
    target = Path(audit_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Part A: Data Cleaning & Statistical Audit Report",
        "",
        "## Cleaning, Outlier, and Imputation Log",
        "",
        "| Stage / Step | Row Count | Missing Cells (distance_km, prep_time_min, rider_load, weather) | Details |",
        "| --- | ---: | ---: | --- |",
    ]
    for stage, row_count, missing_count, details in rows:
        lines.append(f"| {stage} | {row_count:,} | {missing_count:,} | {details} |")
    lines.append("")
    target.write_text("\n".join(lines), encoding="utf-8")


def append_audit_table_row(stage, row_count, missing_count, details, audit_path="reports/partA_data_audit.md"):
    """Append a single row to the cleaning/outlier/imputation Markdown table."""
    target = Path(audit_path)
    if not target.exists():
        write_audit_table([(stage, row_count, missing_count, details)], audit_path=audit_path)
        return
    content = target.read_text(encoding="utf-8")
    new_row = f"| {stage} | {row_count:,} | {missing_count:,} | {details} |"
    lines = content.splitlines()
    table_end = None
    in_table = False
    for idx, line in enumerate(lines):
        if line.startswith("| Stage / Step |"):
            in_table = True
        elif in_table and line.startswith("|"):
            table_end = idx
        elif in_table and not line.startswith("|"):
            break
    if table_end is None:
        lines.append(new_row)
    else:
        lines.insert(table_end + 1, new_row)
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _parse_mixed_order_ts(series):
    """Parse year-first and day-first timestamps separately with explicit format strings."""
    text = series.astype(str).str.strip()
    slash_mask = text.str.contains("/", regex=False)
    parsed = pd.Series(pd.NaT, index=series.index, dtype="datetime64[ns]")
    if (~slash_mask).any():
        parsed.loc[~slash_mask] = pd.to_datetime(
            text.loc[~slash_mask], format="%Y-%m-%d %H:%M", errors="raise"
        )
    if slash_mask.any():
        parsed.loc[slash_mask] = pd.to_datetime(
            text.loc[slash_mask], format="%d/%m/%Y %H:%M", errors="raise"
        )
    return parsed


def clean_orders(df, audit_path="reports/partA_data_audit.md"):
    """Apply the four ordered cleaning steps and log row and missing counts."""
    cleaned = df.copy()
    audit_rows = [
        ("Raw input", len(cleaned), count_tracked_missing(cleaned), "Loaded with keep_default_na=False, na_values=['']")
    ]

    cleaned = cleaned.drop_duplicates(keep="first").reset_index(drop=True)
    audit_rows.append(
        ("Cleaning step 1: Deduplicate", len(cleaned), count_tracked_missing(cleaned), "Removed exact duplicate rows keeping first")
    )

    cleaned["city"] = cleaned["city"].astype(str).str.strip().str.title().replace({"Bangalore": "Bengaluru"})
    weather_series = cleaned["weather"].astype("object")
    non_null_weather = weather_series.notna()
    cleaned.loc[non_null_weather, "weather"] = weather_series.loc[non_null_weather].astype(str).str.strip()
    cleaned["weather"] = cleaned["weather"].replace("NA", np.nan)
    cleaned["payment_mode"] = cleaned["payment_mode"].astype(str).str.strip()
    cleaned["order_ts"] = cleaned["order_ts"].astype(str).str.strip()
    audit_rows.append(
        ("Cleaning step 2: Standardise strings", len(cleaned), count_tracked_missing(cleaned), "Trimmed strings, normalised city names, converted weather 'NA' to NaN")
    )

    cleaned["order_value_inr"] = (
        cleaned["order_value_inr"]
        .astype(str)
        .str.replace("INR", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
        .astype(float)
    )
    cleaned["order_ts"] = _parse_mixed_order_ts(cleaned["order_ts"])
    audit_rows.append(
        ("Cleaning step 3: Correct types", len(cleaned), count_tracked_missing(cleaned), "Converted order_value_inr to float and parsed both timestamp formats explicitly")
    )

    impossible_mask = (cleaned["items"] == 0) | (cleaned["distance_km"] < 0)
    cleaned = cleaned.loc[~impossible_mask].reset_index(drop=True)
    audit_rows.append(
        ("Cleaning step 4: Remove impossible values", len(cleaned), count_tracked_missing(cleaned), "Dropped rows with items == 0 or distance_km < 0")
    )

    if audit_path is not None:
        write_audit_table(audit_rows, audit_path=audit_path)

    return cleaned


def validate_cleaned_orders(df):
    """Run strict assertions verifying cleaned orders invariants."""
    assert int(df.duplicated().sum()) == 0, "Duplicate rows found after cleaning"
    assert set(df["city"].unique()) == EXPECTED_CITIES, f"Unexpected cities: {set(df['city'].unique())}"
    assert (df["items"] >= 1).all(), "Found items < 1 after cleaning"
    assert (df["distance_km"].dropna() > 0).all(), "Found non-positive distance_km after cleaning"
    assert pd.api.types.is_datetime64_any_dtype(df["order_ts"]), "order_ts is not datetime dtype"
    assert df["order_ts"].notna().all(), "Found unparsed NaT values in order_ts"
    assert (df["order_ts"] >= pd.Timestamp("2026-01-01 00:00")).all(), "Found order_ts before 2026-01-01 00:00"
    assert (df["order_ts"] <= pd.Timestamp("2026-04-30 23:59")).all(), "Found order_ts after 2026-04-30 23:59"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr is not numeric"
    assert df["order_value_inr"].notna().all(), "Found missing order_value_inr values"


def flag_outliers(train, test, audit_path="reports/partA_data_audit.md"):
    """Flag order_value_inr IQR outliers using fences computed strictly on train."""
    train_out = train.copy()
    test_out = test.copy()

    q1 = train_out["order_value_inr"].quantile(0.25)
    q3 = train_out["order_value_inr"].quantile(0.75)
    iqr = q3 - q1
    lower_fence = q1 - 1.5 * iqr
    upper_fence = q3 + 1.5 * iqr

    train_out["is_value_outlier"] = (
        (train_out["order_value_inr"] < lower_fence) | (train_out["order_value_inr"] > upper_fence)
    ).astype(int)
    test_out["is_value_outlier"] = (
        (test_out["order_value_inr"] < lower_fence) | (test_out["order_value_inr"] > upper_fence)
    ).astype(int)

    train_flags = int(train_out["is_value_outlier"].sum())
    test_flags = int(test_out["is_value_outlier"].sum())

    if audit_path is not None:
        details = (
            f"IQR fences [{lower_fence:.2f}, {upper_fence:.2f}] from train; "
            f"flagged train={train_flags}, test={test_flags} (rows retained)"
        )
        append_audit_table_row(
            "Task 4a: Flag order_value_inr outliers",
            len(train_out) + len(test_out),
            count_tracked_missing(train_out) + count_tracked_missing(test_out),
            details,
            audit_path=audit_path,
        )

    return train_out, test_out


def impute_train_test(train, test, audit_path="reports/partA_data_audit.md"):
    """Impute numeric medians and weather mode computed strictly from train onto both splits."""
    train_imp = train.copy()
    test_imp = test.copy()

    numeric_cols = train_imp.select_dtypes(include=[np.number]).columns.tolist()
    medians = {col: train_imp[col].median() for col in numeric_cols}
    weather_mode = train_imp["weather"].mode().iloc[0]

    for col, val in medians.items():
        train_imp[col] = train_imp[col].fillna(val)
        test_imp[col] = test_imp[col].fillna(val)

    train_imp["weather"] = train_imp["weather"].fillna(weather_mode)
    test_imp["weather"] = test_imp["weather"].fillna(weather_mode)

    assert int(train_imp.isna().sum().sum()) == 0, "Train still contains missing values after imputation"
    assert int(test_imp.isna().sum().sum()) == 0, "Test still contains missing values after imputation"

    if audit_path is not None:
        details = (
            f"Train-only medians (distance_km={medians['distance_km']:.2f}, "
            f"prep_time_min={medians['prep_time_min']:.2f}, rider_load={medians['rider_load']:.2f}) "
            f"and mode (weather='{weather_mode}'); train=0 missing, test=0 missing"
        )
        append_audit_table_row(
            "Task 4b: Train-only imputation",
            len(train_imp) + len(test_imp),
            count_tracked_missing(train_imp) + count_tracked_missing(test_imp),
            details,
            audit_path=audit_path,
        )

    return train_imp, test_imp
