
import pandas as pd
import numpy as np
import pickle
from pathlib import Path

from xgboost import XGBRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ----------------------------- CONFIG ---------------------------------------

CSV_PATH = "../outputs/air_quality_2025_with_temp.csv"

PARAMETERS = ["no2", "pm25"]
LAGS = [1, 2, 3, 6, 12, 24]

SAVE_DIR = Path("../saved_models")
SAVE_DIR.mkdir(parents=True, exist_ok=True)


# ----------------------------- LOAD DATA ------------------------------------

df = pd.read_csv(CSV_PATH)

df.columns = df.columns.str.strip().str.lower()
df["parameter"] = df["parameter"].str.lower()
df["datetime"] = pd.to_datetime(df["datetime"], utc=True)

df = df.sort_values(["parameter", "datetime"])


# ----------------------------- TRAIN MODELS ---------------------------------

for param in PARAMETERS:

    print("\n" + "=" * 60)
    print(f"TRAINING XGBOOST MODEL FOR {param.upper()}")
    print("=" * 60)

    data = df[df["parameter"] == param].copy()
    data = data.sort_values("datetime")

    # Time features
    data["hour"] = data["datetime"].dt.hour
    data["dayofweek"] = data["datetime"].dt.day_of_week
    data["month"] = data["datetime"].dt.month

    # Lag features
    for lag in LAGS:
        data[f"value_lag_{lag}"] = data["value"].shift(lag)

    data = data.dropna()

    # Features and target
    feature_cols = [
        "temp",
        "hour",
        "dayofweek",
        "month"
    ] + [f"value_lag_{lag}" for lag in LAGS]

    X = data[feature_cols]
    y = data["value"]

    # Chronological 80/20 split
    split_idx = int(len(data) * 0.8)

    X_train = X.iloc[:split_idx]
    X_test = X.iloc[split_idx:]

    y_train = y.iloc[:split_idx]
    y_test = y.iloc[split_idx:]

    # Initialize model
    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )

    # Train model
    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    # Evaluation metrics
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)

    print(f"MAE              : {mae:.4f}")
    print(f"RMSE             : {rmse:.4f}")
    print(f"R²               : {r2:.4f}")

    # Save model and results
    model_data = {
        "model": model,
        "model_name": "XGBoost",
        "parameter": param,
        "lags": LAGS,
        "feature_cols": feature_cols,

        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "y_pred": y_pred,

        "train_datetime": (
            data["datetime"]
            .iloc[:split_idx]
            .reset_index(drop=True)
        ),

        "test_datetime": (
            data["datetime"]
            .iloc[split_idx:]
            .reset_index(drop=True)
        ),

        "metrics": {
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        }
    }

    model_path = SAVE_DIR / f"XGBoost_{param}.pkl"

    with open(model_path, "wb") as f:
        pickle.dump(model_data, f)

    print(f"Model and results saved: {model_path}")


print("\n" + "=" * 60)
print("ALL XGBOOST MODELS TRAINED SUCCESSFULLY")
print("=" * 60)