"""
forecasting.py — ARIMA, Prophet & XGBoost forecasting models
Retail Demand Forecasting | Dhruv Dedhia
"""

import pandas as pd
import numpy as np
import warnings
import joblib
from pathlib import Path
from typing import Tuple, Dict

warnings.filterwarnings("ignore")

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


# ─── Metrics ──────────────────────────────────────────────────────────────────

def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.array(y_true) - np.array(y_pred)) ** 2)))

def mae(y_true, y_pred) -> float:
    return float(np.mean(np.abs(np.array(y_true) - np.array(y_pred))))

def mape(y_true, y_pred) -> float:
    y_true, y_pred = np.array(y_true), np.array(y_pred)
    mask = y_true != 0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100)

def evaluate(y_true, y_pred, model_name: str = "") -> Dict:
    metrics = {
        "model": model_name,
        "RMSE":  round(rmse(y_true, y_pred), 2),
        "MAE":   round(mae(y_true, y_pred),  2),
        "MAPE":  round(mape(y_true, y_pred), 2),
    }
    print(f"[{model_name}]  RMSE={metrics['RMSE']:,.0f}  "
          f"MAE={metrics['MAE']:,.0f}  MAPE={metrics['MAPE']:.1f}%")
    return metrics


# ─── Train/test split ─────────────────────────────────────────────────────────

def time_split(df: pd.DataFrame,
               test_weeks: int = 8) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split by time — last N weeks as test set."""
    cutoff = df["Date"].max() - pd.Timedelta(weeks=test_weeks)
    train  = df[df["Date"] <= cutoff].copy()
    test   = df[df["Date"] >  cutoff].copy()
    print(f"[split] Train: {len(train):,} rows  |  Test: {len(test):,} rows  |  Cutoff: {cutoff.date()}")
    return train, test


# ─── 1. ARIMA ─────────────────────────────────────────────────────────────────

def run_arima(store_df: pd.DataFrame,
              forecast_days: int = 56) -> Tuple[pd.Series, Dict]:
    """
    Fit ARIMA on a single store's daily sales series.
    Returns (forecast_series, metrics_dict)
    """
    try:
        from statsmodels.tsa.arima.model import ARIMA
        from statsmodels.tsa.stattools import adfuller
    except ImportError:
        raise ImportError("Run: pip install statsmodels")

    series = (store_df.set_index("Date")["Sales"]
                      .asfreq("D")
                      .fillna(method="ffill"))

    # ADF test — check if differencing needed
    adf_p = adfuller(series.dropna())[1]
    d = 1 if adf_p > 0.05 else 0

    train_s = series.iloc[:-forecast_days]
    test_s  = series.iloc[-forecast_days:]

    model  = ARIMA(train_s, order=(2, d, 2),
                   seasonal_order=(1, 1, 1, 7))
    result = model.fit()

    forecast = result.forecast(steps=forecast_days)
    forecast = pd.Series(forecast.values,
                         index=test_s.index,
                         name="ARIMA_forecast")

    metrics = evaluate(test_s.values, forecast.values, "ARIMA")
    return forecast, metrics


# ─── 2. Prophet ───────────────────────────────────────────────────────────────

def run_prophet(store_df: pd.DataFrame,
                forecast_days: int = 56,
                store_id: int = 1) -> Tuple[pd.DataFrame, Dict]:
    """
    Fit Facebook Prophet on a single store.
    Returns (forecast_df with yhat/yhat_lower/yhat_upper, metrics_dict)
    """
    try:
        from prophet import Prophet
    except ImportError:
        raise ImportError("Run: pip install prophet")

    # Prophet expects ds / y columns
    prophet_df = (store_df[["Date", "Sales"]]
                  .rename(columns={"Date": "ds", "Sales": "y"})
                  .sort_values("ds"))

    # Add regressors
    if "Promo" in store_df.columns:
        prophet_df["promo"] = store_df["Promo"].values

    cutoff    = prophet_df["ds"].max() - pd.Timedelta(days=forecast_days)
    train_pdf = prophet_df[prophet_df["ds"] <= cutoff]
    test_pdf  = prophet_df[prophet_df["ds"] >  cutoff]

    m = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode="multiplicative",
        changepoint_prior_scale=0.05,
    )
    if "promo" in prophet_df.columns:
        m.add_regressor("promo")

    m.fit(train_pdf)

    future   = m.make_future_dataframe(periods=forecast_days)
    if "promo" in prophet_df.columns:
        future = future.merge(
            prophet_df[["ds", "promo"]], on="ds", how="left"
        ).fillna(0)

    forecast = m.predict(future)
    forecast_test = forecast[forecast["ds"].isin(test_pdf["ds"])]

    metrics = evaluate(test_pdf["y"].values,
                       forecast_test["yhat"].values, "Prophet")

    # Save model
    save_path = MODELS_DIR / f"prophet_store{store_id}.pkl"
    joblib.dump(m, save_path)

    return forecast, metrics


# ─── 3. XGBoost (ML baseline) ─────────────────────────────────────────────────

def run_xgboost(df: pd.DataFrame,
                store_id: int = 1) -> Tuple[np.ndarray, Dict]:
    """
    Train an XGBoost regressor using engineered features.
    Works across ALL stores simultaneously (multi-store model).
    """
    try:
        from xgboost import XGBRegressor
    except ImportError:
        raise ImportError("Run: pip install xgboost")

    FEATURES = [
        "Store", "DayOfWeek", "Month", "Week", "Quarter",
        "IsWeekend", "IsMonthStart", "IsMonthEnd",
        "Promo", "sin_week", "cos_week", "sin_month", "cos_month",
        "Sales_lag7", "Sales_lag14", "Sales_lag28",
        "Sales_roll7_mean", "Sales_roll14_mean", "Sales_roll28_mean",
        "Sales_roll7_std",  "Sales_roll14_std",
    ]
    avail = [f for f in FEATURES if f in df.columns]

    train, test = time_split(df, test_weeks=8)

    X_train = train[avail]
    y_train = train["Sales"]
    X_test  = test[avail]
    y_test  = test["Sales"]

    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=-1,
        verbosity=0,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    preds   = model.predict(X_test)
    metrics = evaluate(y_test.values, preds, "XGBoost")

    # Feature importance
    fi = pd.DataFrame({
        "feature":    avail,
        "importance": model.feature_importances_,
    }).sort_values("importance", ascending=False)

    save_path = MODELS_DIR / "xgboost_model.pkl"
    joblib.dump(model, save_path)
    print(f"[XGBoost] Model saved → {save_path}")

    return preds, metrics, fi


# ─── 4. Model comparison ──────────────────────────────────────────────────────

def compare_models(results: list[Dict]) -> pd.DataFrame:
    """Pretty-print comparison table of all model metrics."""
    df = pd.DataFrame(results)
    df = df.set_index("model")
    print("\n══════ MODEL COMPARISON ══════")
    print(df.to_string())
    print("══════════════════════════════\n")
    return df
