import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error
import pickle
import os
CSV_PATH = "../outputs/air_quality_2025_with_temp.csv"
SAVE_DIR = "../saved_models"
PARAMETERS = ["no2", "pm25"]
TRAIN_SIZE = 0.8
os.makedirs(SAVE_DIR, exist_ok=True)

df = pd.read_csv(CSV_PATH)
# normalize
df.columns = df.columns.str.strip().str.lower()
df["parameter"] = df["parameter"].str.lower()


def persistence_forecast(series, train_size=0.8):
    series = np.array(series)

    split_idx = int(len(series) * train_size)

    train = series[:split_idx]
    test = series[split_idx:]

    history = list(train)
    predictions = []

    for t in range(len(test)):
        yhat = history[-1]
        predictions.append(yhat)
        history.append(test[t])

    predictions = np.array(predictions)

    mae = mean_absolute_error(test, predictions)
    rmse = np.sqrt(mean_squared_error(test, predictions))

    return split_idx, train, test, predictions, mae, rmse
def save_model(model_data, filename):
    path = os.path.join(SAVE_DIR, filename + ".pkl")

    with open(path, "wb") as f:
        pickle.dump(model_data, f)

    print(f"Saved to: {path}")


summary_results = {}

plt.figure(figsize=(16, 10))

for i, param in enumerate(PARAMETERS, 1):

    df_param = df[df["parameter"] == param].copy()

    if "datetime" in df_param.columns:
        df_param["datetime"] = pd.to_datetime(df_param["datetime"])
        df_param = df_param.sort_values("datetime")

    df_param = df_param.dropna(subset=["value"])

    if len(df_param) == 0:
        print(f"No data for {param}")
        continue

    series = df_param["value"].values
    datetime_values = df_param["datetime"].values if "datetime" in df_param.columns else None

    split_idx, train, test, pred, mae, rmse = persistence_forecast(series, TRAIN_SIZE)

    if datetime_values is not None:
        train_dates = datetime_values[:split_idx]
        test_dates = datetime_values[split_idx:]
    else:
        train_dates = None
        test_dates = None

    summary_results[param] = {
        "MAE": mae,
        "RMSE": rmse
    }

    model_data = {
        "model_name": "Persistence Forecast",
        "parameter": param,
        "train_size": TRAIN_SIZE,
        "split_idx": split_idx,
        "series": series,
        "train": train,
        "test": test,
        "predictions": pred,
        "train_dates": train_dates,
        "test_dates": test_dates,
        "metrics": {
            "MAE": mae,
            "RMSE": rmse
        }
    }

    save_model(model_data, f"Persistence_{param.upper()}")

    plt.subplot(2, 1, i)

    if datetime_values is not None:
        plt.plot(datetime_values, series, label="Actual")
        plt.axvline(datetime_values[split_idx], linestyle="--", color="black")
        plt.plot(test_dates, pred, label="Persistence")
    else:
        plt.plot(series, label="Actual")
        plt.axvline(split_idx, linestyle="--", color="black")
        plt.plot(range(split_idx, len(series)), pred, label="Persistence")

    plt.title(f"{param.upper()} | MAE={mae:.3f}, RMSE={rmse:.3f}")
    plt.legend()

plt.tight_layout()
plt.show()
print("\n=== SUMMARY ===")
for param, metrics in summary_results.items():
    print(
        f"{param.upper()} -> "
        f"MAE: {metrics['MAE']:.4f}, "
        f"RMSE: {metrics['RMSE']:.4f}"
    )