"""
Long-Term Airline Demand Forecasting
Portfolio Demonstration Script

Author: Sangeeta Kadel
Graduate Capstone - Advanced Data Analytics
University of North Texas

ABOUT THIS PUBLIC VERSION
-------------------------
The original capstone used a confidential airline dataset.
This portfolio script demonstrates the analytical workflow using
synthetic monthly demand data. No confidential passenger records,
route-level values, or proprietary outputs are included.

Workflow demonstrated:
1. Generate / validate monthly demand
2. Chronological train-test split
3. Seasonal-naive benchmark
4. Time-series feature engineering
5. XGBoost forecasting
6. Random Forest forecasting
7. SARIMA forecasting
8. Recursive multi-step prediction
9. MAE, RMSE, WAPE and Bias evaluation
10. Model comparison

The code is designed to show the methodology used in the project
while respecting data-sharing restrictions.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

warnings.filterwarnings("ignore", category=UserWarning)


# ============================================================
# 1. MODEL CONFIGURATION
# ============================================================

@dataclass(frozen=True)
class XGBConfig:
    n_estimators: int = 300
    max_depth: int = 2
    learning_rate: float = 0.03
    subsample: float = 0.90
    colsample_bytree: float = 0.90
    objective: str = "reg:squarederror"
    random_state: int = 42
    n_jobs: int = 2


@dataclass(frozen=True)
class RFConfig:
    n_estimators: int = 200
    max_depth: int = 8
    min_samples_leaf: int = 2
    random_state: int = 42
    n_jobs: int = -1


XGB_FEATURES = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_12",
    "rolling_3",
    "rolling_12",
    "month",
    "year",
    "month_sin",
    "month_cos",
]

RF_FEATURES = [
    "lag_1",
    "lag_2",
    "lag_3",
    "lag_6",
    "lag_12",
    "month_sin",
    "month_cos",
]


# ============================================================
# 2. SYNTHETIC DATA FOR PORTFOLIO DEMONSTRATION
# ============================================================

def generate_synthetic_demand(
    start: str = "2019-01-01",
    end: str = "2026-07-01",
    seed: int = 42,
) -> pd.Series:
    """
    Create a synthetic monthly passenger-demand-like series.

    This is used only to demonstrate the forecasting workflow.
    It does not reproduce or approximate confidential airline data.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start, end=end, freq="MS")
    n = len(dates)

    trend = np.linspace(100_000, 125_000, n)
    seasonality = 13_000 * np.sin(
        2 * np.pi * (dates.month.to_numpy() - 3) / 12
    )
    noise = rng.normal(0, 4_000, n)

    demand = trend + seasonality + noise

    # Generic temporary disruption to demonstrate structural-change analysis.
    disruption_mask = (
        (dates >= pd.Timestamp("2020-03-01"))
        & (dates <= pd.Timestamp("2021-06-01"))
    )

    if disruption_mask.any():
        factors = np.linspace(0.40, 0.78, disruption_mask.sum())
        demand[disruption_mask] *= factors

    demand = np.maximum(demand, 1.0)

    return pd.Series(
        demand,
        index=dates,
        name="demand",
        dtype=float,
    )


# ============================================================
# 3. DATA VALIDATION
# ============================================================

def validate_monthly_series(series: pd.Series) -> pd.Series:
    """
    Confirm the series is positive, chronological, unique,
    and contains a continuous monthly sequence.
    """
    if not isinstance(series.index, pd.DatetimeIndex):
        raise TypeError("The demand series must use a DatetimeIndex.")

    series = series.sort_index().copy()

    if series.index.has_duplicates:
        raise ValueError("Duplicate monthly timestamps were found.")

    if series.isna().any():
        raise ValueError("Missing demand values were found.")

    if (series <= 0).any():
        raise ValueError("Demand values must be positive.")

    expected_index = pd.date_range(
        series.index.min(),
        series.index.max(),
        freq="MS",
    )

    missing_months = expected_index.difference(series.index)

    if len(missing_months) > 0:
        missing_text = ", ".join(
            missing_months.strftime("%Y-%m").tolist()
        )
        raise ValueError(
            f"Monthly sequence is incomplete. Missing: {missing_text}"
        )

    return series


# ============================================================
# 4. CHRONOLOGICAL SPLIT
# ============================================================

def chronological_split(
    series: pd.Series,
    test_months: int = 24,
) -> tuple[pd.Series, pd.Series]:
    """
    Hold out the final months for out-of-sample evaluation.
    """
    if len(series) <= test_months + 12:
        raise ValueError(
            "Not enough observations for training and testing."
        )

    train = series.iloc[:-test_months].copy()
    test = series.iloc[-test_months:].copy()

    return train, test


# ============================================================
# 5. FORECAST EVALUATION
# ============================================================

def calculate_metrics(
    actual: pd.Series | np.ndarray,
    forecast: pd.Series | np.ndarray,
) -> dict[str, float]:
    """
    Compute forecasting metrics used for model comparison.
    """
    y_true = np.asarray(actual, dtype=float)
    y_pred = np.asarray(forecast, dtype=float)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    denominator = np.abs(y_true).sum()
    wape = (
        np.nan
        if denominator == 0
        else 100 * np.abs(y_true - y_pred).sum() / denominator
    )

    bias = np.mean(y_pred - y_true)

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "WAPE": float(wape),
        "Bias": float(bias),
    }


# ============================================================
# 6. SEASONAL NAIVE BASELINE
# ============================================================

def seasonal_naive(
    history: pd.Series,
    future_dates: pd.DatetimeIndex,
    seasonal_period: int = 12,
) -> pd.Series:
    """
    Forecast each month using the corresponding month
    from the previous seasonal cycle.
    """
    values = list(np.asarray(history, dtype=float))
    predictions: list[float] = []

    for _ in future_dates:
        if len(values) < seasonal_period:
            raise ValueError(
                "At least 12 months of history are required."
            )

        prediction = max(
            float(values[-seasonal_period]),
            0.0,
        )

        predictions.append(prediction)
        values.append(prediction)

    return pd.Series(
        predictions,
        index=future_dates,
        name="Seasonal Naive",
    )


# ============================================================
# 7. XGBOOST FEATURE ENGINEERING
# ============================================================

def create_xgb_features(series: pd.Series) -> pd.DataFrame:
    """
    Create lag, rolling-window and calendar features.

    All lagged/rolling predictors use historical observations only.
    """
    data = pd.DataFrame({"demand": series.copy()})

    data["lag_1"] = data["demand"].shift(1)
    data["lag_2"] = data["demand"].shift(2)
    data["lag_3"] = data["demand"].shift(3)
    data["lag_12"] = data["demand"].shift(12)

    data["rolling_3"] = (
        data["demand"]
        .shift(1)
        .rolling(window=3)
        .mean()
    )

    data["rolling_12"] = (
        data["demand"]
        .shift(1)
        .rolling(window=12)
        .mean()
    )

    data["month"] = data.index.month
    data["year"] = data.index.year

    data["month_sin"] = np.sin(
        2 * np.pi * data["month"] / 12
    )

    data["month_cos"] = np.cos(
        2 * np.pi * data["month"] / 12
    )

    return data.dropna()


# ============================================================
# 8. XGBOOST MODEL
# ============================================================

def fit_xgboost(
    history: pd.Series,
    config: XGBConfig | None = None,
) -> XGBRegressor:
    config = config or XGBConfig()

    features = create_xgb_features(history)

    model = XGBRegressor(**config.__dict__)

    model.fit(
        features[XGB_FEATURES],
        features["demand"],
    )

    return model


def recursive_xgboost_forecast(
    model: XGBRegressor,
    history: pd.Series,
    future_dates: pd.DatetimeIndex,
) -> pd.Series:
    """
    Multi-step forecast using previous predictions
    as future lag inputs.
    """
    values = list(np.asarray(history, dtype=float))
    predictions: list[float] = []

    if len(values) < 12:
        raise ValueError(
            "At least 12 months of historical demand are required."
        )

    for date in future_dates:
        month = date.month

        row = pd.DataFrame(
            [{
                "lag_1": values[-1],
                "lag_2": values[-2],
                "lag_3": values[-3],
                "lag_12": values[-12],
                "rolling_3": np.mean(values[-3:]),
                "rolling_12": np.mean(values[-12:]),
                "month": month,
                "year": date.year,
                "month_sin": np.sin(
                    2 * np.pi * month / 12
                ),
                "month_cos": np.cos(
                    2 * np.pi * month / 12
                ),
            }]
        )[XGB_FEATURES]

        prediction = max(
            float(model.predict(row)[0]),
            0.0,
        )

        predictions.append(prediction)
        values.append(prediction)

    return pd.Series(
        predictions,
        index=future_dates,
        name="XGBoost",
    )


# ============================================================
# 9. RANDOM FOREST FEATURE ENGINEERING
# ============================================================

def create_rf_features(series: pd.Series) -> pd.DataFrame:
    data = pd.DataFrame({"demand": series.copy()})

    data["lag_1"] = data["demand"].shift(1)
    data["lag_2"] = data["demand"].shift(2)
    data["lag_3"] = data["demand"].shift(3)
    data["lag_6"] = data["demand"].shift(6)
    data["lag_12"] = data["demand"].shift(12)

    data["month_sin"] = np.sin(
        2 * np.pi * data.index.month / 12
    )

    data["month_cos"] = np.cos(
        2 * np.pi * data.index.month / 12
    )

    return data.dropna()


# ============================================================
# 10. RANDOM FOREST MODEL
# ============================================================

def fit_random_forest(
    history: pd.Series,
    config: RFConfig | None = None,
) -> RandomForestRegressor:
    config = config or RFConfig()

    features = create_rf_features(history)

    model = RandomForestRegressor(
        **config.__dict__
    )

    model.fit(
        features[RF_FEATURES],
        features["demand"],
    )

    return model


def recursive_random_forest_forecast(
    model: RandomForestRegressor,
    history: pd.Series,
    future_dates: pd.DatetimeIndex,
) -> pd.Series:
    values = list(np.asarray(history, dtype=float))
    predictions: list[float] = []

    for date in future_dates:
        month = date.month

        row = pd.DataFrame(
            [{
                "lag_1": values[-1],
                "lag_2": values[-2],
                "lag_3": values[-3],
                "lag_6": values[-6],
                "lag_12": values[-12],
                "month_sin": np.sin(
                    2 * np.pi * month / 12
                ),
                "month_cos": np.cos(
                    2 * np.pi * month / 12
                ),
            }]
        )[RF_FEATURES]

        prediction = max(
            float(model.predict(row)[0]),
            0.0,
        )

        predictions.append(prediction)
        values.append(prediction)

    return pd.Series(
        predictions,
        index=future_dates,
        name="Random Forest",
    )


# ============================================================
# 11. SARIMA MODEL
# ============================================================

def sarima_forecast(
    history: pd.Series,
    future_dates: pd.DatetimeIndex,
) -> pd.Series:
    """
    Seasonal statistical model for monthly forecasting.

    The portfolio version uses a documented seasonal specification.
    """
    fitted_model = SARIMAX(
        history,
        order=(0, 1, 0),
        seasonal_order=(1, 1, 0, 12),
        trend="n",
        enforce_stationarity=False,
        enforce_invertibility=False,
    ).fit(
        disp=False,
        maxiter=150,
    )

    prediction = np.maximum(
        np.asarray(
            fitted_model.forecast(
                steps=len(future_dates)
            ),
            dtype=float,
        ),
        0.0,
    )

    return pd.Series(
        prediction,
        index=future_dates,
        name="SARIMA",
    )


# ============================================================
# 12. MODEL COMPARISON
# ============================================================

def compare_models(
    train: pd.Series,
    test: pd.Series,
) -> pd.DataFrame:
    """
    Train and evaluate several forecasting approaches
    on the same holdout period.
    """
    forecasts: dict[str, pd.Series] = {}

    # Baseline
    forecasts["Seasonal Naive"] = seasonal_naive(
        train,
        test.index,
    )

    # SARIMA
    forecasts["SARIMA"] = sarima_forecast(
        train,
        test.index,
    )

    # XGBoost
    xgb_model = fit_xgboost(train)

    forecasts["XGBoost"] = (
        recursive_xgboost_forecast(
            xgb_model,
            train,
            test.index,
        )
    )

    # Random Forest
    rf_model = fit_random_forest(train)

    forecasts["Random Forest"] = (
        recursive_random_forest_forecast(
            rf_model,
            train,
            test.index,
        )
    )

    results = []

    for model_name, forecast in forecasts.items():
        results.append(
            {
                "Model": model_name,
                **calculate_metrics(
                    test,
                    forecast,
                ),
            }
        )

    return (
        pd.DataFrame(results)
        .sort_values("WAPE")
        .reset_index(drop=True)
    )


# ============================================================
# 13. MAIN PORTFOLIO DEMONSTRATION
# ============================================================

def main() -> None:
    print("=" * 72)
    print("LONG-TERM AIRLINE DEMAND FORECASTING")
    print("Portfolio Demonstration")
    print("=" * 72)

    # Generate portfolio-safe monthly data.
    demand = generate_synthetic_demand()

    # Validate monthly sequence and data quality.
    demand = validate_monthly_series(demand)

    print(
        f"\nMonthly observations: {len(demand)}"
    )

    print(
        f"Date range: "
        f"{demand.index.min():%Y-%m} "
        f"to {demand.index.max():%Y-%m}"
    )

    # Chronological 24-month holdout.
    train, test = chronological_split(
        demand,
        test_months=24,
    )

    print(
        f"\nTraining observations: {len(train)}"
    )

    print(
        f"Test observations: {len(test)}"
    )

    # Compare forecasting models.
    results = compare_models(
        train,
        test,
    )

    print("\nMODEL COMPARISON")
    print("-" * 72)

    print(
        results.round(3).to_string(
            index=False
        )
    )

    best_model = results.iloc[0]["Model"]

    print(
        f"\nBest synthetic-demo model by WAPE: "
        f"{best_model}"
    )

    print("\nPortfolio note:")
    print(
        "The original capstone dataset is confidential "
        "and is not included in this repository."
    )


if __name__ == "__main__":
    main()
