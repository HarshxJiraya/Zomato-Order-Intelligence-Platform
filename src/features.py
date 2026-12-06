"""Shared feature engineering, preprocessing pipelines, and ETA validation split utilities."""

from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DISTANCE_BAND_BINS = [0.0, 2.5, 5.0, np.inf]
DISTANCE_BAND_LABELS = ["short", "medium", "long"]

NUMERIC_FEATURES = [
    "items",
    "order_value_inr",
    "distance_km",
    "rider_load",
    "promo_used",
    "rating",
    "avg_prep_min",
    "price_tier",
    "hour",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "restaurant_order_freq",
    "dist_x_rain",
]

CATEGORICAL_FEATURES = [
    "city",
    "weather",
    "payment_mode",
    "cuisine",
    "distance_band",
]

FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def resolve_data_file(filename):
    """Return path in data/raw if present, otherwise fall back to data/."""
    raw_path = PROJECT_ROOT / "data" / "raw" / filename
    return raw_path if raw_path.exists() else PROJECT_ROOT / "data" / filename


def make_eta_val_split(train_df, test_size=0.2, random_state=42):
    """Return the canonical 80/20 ETA validation split of the Part A training set."""
    train_sub, val_sub = train_test_split(
        train_df,
        test_size=test_size,
        random_state=random_state,
    )
    return train_sub.reset_index(drop=True), val_sub.reset_index(drop=True)


def build_features(df, freq_counts):
    """Engineer pre-order ETA features using training-only restaurant frequency counts."""
    out = df.copy().reset_index(drop=True)

    restaurants_path = resolve_data_file("restaurants.csv")
    restaurants = pd.read_csv(restaurants_path)[
        ["restaurant_id", "cuisine", "rating", "avg_prep_min", "price_tier"]
    ]
    overlap_cols = [c for c in ["cuisine", "rating", "avg_prep_min", "price_tier"] if c in out.columns]
    if overlap_cols:
        out = out.drop(columns=overlap_cols)
    out = out.merge(restaurants, on="restaurant_id", how="left")

    order_dt = pd.to_datetime(out["order_ts"], errors="raise")
    out["hour"] = order_dt.dt.hour.astype(float)
    out["is_peak_hour"] = ((out["hour"] >= 19) & (out["hour"] <= 21)).astype(float)
    out["hour_sin"] = np.sin(2.0 * np.pi * out["hour"] / 24.0)
    out["hour_cos"] = np.cos(2.0 * np.pi * out["hour"] / 24.0)

    counts = freq_counts or {}
    out["restaurant_order_freq"] = out["restaurant_id"].map(counts).fillna(0.0).astype(float)

    rain_indicator = np.where(
        out["weather"].isna(),
        np.nan,
        out["weather"].astype(str).isin(["rain", "heavy_rain"]).astype(float),#chaining
    )
    out["dist_x_rain"] = out["distance_km"].astype(float) * rain_indicator

    band = pd.cut(
        out["distance_km"].astype(float),
        bins=DISTANCE_BAND_BINS,
        labels=DISTANCE_BAND_LABELS,
    )
    out["distance_band"] = band.astype(object).where(band.notna(), np.nan)

    return out[FEATURE_COLUMNS].copy()


def build_eta_preprocessor(drop_first=False):
    """Build ColumnTransformer for numeric imputation/scaling and categorical imputation/OHE."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = Pipeline(
        steps=[ 
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    drop="first" if drop_first else None,
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def build_eta_pipeline(estimator, freq_counts, drop_first=False):
    """Assemble full ETA pipeline starting with FunctionTransformer(build_features)."""
    return Pipeline(
        steps=[
            (
                "features",
                FunctionTransformer(
                    build_features,
                    kw_args={"freq_counts": freq_counts},
                    validate=False,
                ),
            ),
            ("preprocess", build_eta_preprocessor(drop_first=drop_first)),
            ("model", estimator),
        ]
    )
