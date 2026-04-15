"""
data_loader.py — Load, clean and feature-engineer retail sales data
Retail Demand Forecasting | Dhruv Dedhia
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Tuple

RAW_DIR = Path(__file__).resolve().parent.parent / "data"


# ─── Load ─────────────────────────────────────────────────────────────────────

def load_rossmann(path: str = None) -> pd.DataFrame:
    """
    Load the Rossmann Store Sales dataset.
    Download from: https://www.kaggle.com/competitions/rossmann-store-sales/data
    Expected files: train.csv, store.csv
    """
    if path is None:
        path = RAW_DIR / "rossmann"

    path = Path(path)
    train = pd.read_csv(path / "train.csv", low_memory=False,
                        parse_dates=["Date"])
    store = pd.read_csv(path / "store.csv")
    df    = train.merge(store, on="Store", how="left")
    print(f"[loader] Rossmann: {len(df):,} rows loaded.")
    return df


def load_sample_data() -> pd.DataFrame:
    """
    Generate a realistic synthetic retail dataset when Kaggle data
    is not yet downloaded. Mirrors Rossmann structure closely.
    """
    np.random.seed(42)
    dates  = pd.date_range("2020-01-01", "2023-12-31", freq="D")
    stores = range(1, 6)          # 5 stores
    rows   = []

    store_profiles = {
        1: dict(base=4500, trend=0.8,  promo_lift=0.20, seasonality=0.15),
        2: dict(base=7200, trend=1.2,  promo_lift=0.25, seasonality=0.22),
        3: dict(base=3100, trend=0.4,  promo_lift=0.15, seasonality=0.10),
        4: dict(base=9800, trend=1.8,  promo_lift=0.30, seasonality=0.25),
        5: dict(base=5500, trend=0.9,  promo_lift=0.18, seasonality=0.18),
    }

    for store in stores:
        p = store_profiles[store]
        for i, date in enumerate(dates):
            if date.weekday() == 6:          # closed Sundays
                continue
            trend       = p["trend"] * i / 365
            seasonality = p["seasonality"] * np.sin(2 * np.pi * date.dayofyear / 365)
            promo       = 1 if np.random.random() < 0.35 else 0
            holiday     = 1 if date.month == 12 and date.day >= 20 else 0
            sales = (
                p["base"]
                + trend * 500
                + seasonality * p["base"] * 0.5
                + promo   * p["base"] * p["promo_lift"]
                + holiday * p["base"] * 0.40
                + np.random.normal(0, p["base"] * 0.08)
            )
            rows.append({
                "Date":        date,
                "Store":       store,
                "Sales":       max(0, round(sales)),
                "Customers":   max(0, round(sales / 22 + np.random.normal(0, 10))),
                "Promo":       promo,
                "StateHoliday": "a" if holiday else "0",
                "SchoolHoliday": int(date.month in [6, 7, 8]),
                "StoreType":   ["a","b","c","d"][store % 4],
                "Assortment":  ["a","b","c"][store % 3],
                "Open":        1,
            })

    df = pd.DataFrame(rows)
    print(f"[loader] Synthetic data: {len(df):,} rows across {len(stores)} stores.")
    return df


# ─── Clean ────────────────────────────────────────────────────────────────────

def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Keep only open days with positive sales
    if "Open" in df.columns:
        df = df[df["Open"] == 1]
    df = df[df["Sales"] > 0]

    # Parse dates
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Store", "Date"]).reset_index(drop=True)

    # Fill common NAs from store merge
    for col in ["CompetitionDistance", "Promo2SinceWeek", "Promo2SinceYear"]:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())

    print(f"[clean] {len(df):,} rows after removing closed/zero-sales days.")
    return df


# ─── Feature engineering ──────────────────────────────────────────────────────

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])

    # Calendar features
    df["Year"]        = df["Date"].dt.year
    df["Month"]       = df["Date"].dt.month
    df["Week"]        = df["Date"].dt.isocalendar().week.astype(int)
    df["DayOfWeek"]   = df["Date"].dt.dayofweek        # 0=Mon
    df["DayOfMonth"]  = df["Date"].dt.day
    df["Quarter"]     = df["Date"].dt.quarter
    df["IsWeekend"]   = (df["DayOfWeek"] >= 5).astype(int)
    df["IsMonthStart"]= df["Date"].dt.is_month_start.astype(int)
    df["IsMonthEnd"]  = df["Date"].dt.is_month_end.astype(int)

    # Fourier terms for yearly seasonality
    df["sin_week"] = np.sin(2 * np.pi * df["Week"] / 52)
    df["cos_week"] = np.cos(2 * np.pi * df["Week"] / 52)
    df["sin_month"]= np.sin(2 * np.pi * df["Month"] / 12)
    df["cos_month"]= np.cos(2 * np.pi * df["Month"] / 12)

    # Lag & rolling features per store
    df = df.sort_values(["Store", "Date"])
    for lag in [7, 14, 28]:
        df[f"Sales_lag{lag}"] = (
            df.groupby("Store")["Sales"]
            .shift(lag)
        )
    for window in [7, 14, 28]:
        df[f"Sales_roll{window}_mean"] = (
            df.groupby("Store")["Sales"]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=1).mean())
        )
        df[f"Sales_roll{window}_std"] = (
            df.groupby("Store")["Sales"]
            .transform(lambda x: x.shift(1).rolling(window, min_periods=1).std())
        )

    df = df.dropna(subset=["Sales_lag28"]).reset_index(drop=True)
    print(f"[features] Feature matrix: {df.shape[1]} columns, {len(df):,} rows.")
    return df


def prepare(use_sample: bool = True,
            rossmann_path: str = None) -> pd.DataFrame:
    """Full prep pipeline — call this from notebooks and models."""
    df = load_sample_data() if use_sample else load_rossmann(rossmann_path)
    df = clean(df)
    df = add_features(df)
    return df
