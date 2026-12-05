from pathlib import Path
import pickle
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pmdarima import auto_arima
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SCRIPT_DIR.parent

DATA_PATH = PROJECT_DIR / "outputs" / "air_quality_2025_with_temp.csv"
SAVE_DIR = PROJECT_DIR / "saved_models"

PARAMETERS = ["no2", "pm25"]

FREQUENCY = "3h"
SEASONAL_PERIOD = 8

TRAIN_SIZE = 0.8
N_SPLITS = 5
CV_TEST_SIZE = 56

MAX_ITER = 200

# Set a sensor ID if multiple sensors measure the same pollutant.
# Leave None if there is only one sensor per pollutant.
SENSOR_ID = None

EXTRA_FEATURES = True

SAVE_DIR.mkdir(parents=True, exist_ok=True)

def load_series(parameter, freq, sensor_id=None):

    print(f"\nLoading data for {parameter.upper()}...")

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    df.columns = df.columns.str.strip().str.lower()

    required_columns = {
        "parameter",
        "datetime",
        "value",
        "temp"
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns in dataset: {missing_columns}"
        )

    df["parameter"] = df["parameter"].astype(str).str.lower()

    df = df[
        df["parameter"] == parameter.lower()
    ].copy()

    if sensor_id is not None:

        if "sensor_id" not in df.columns:
            raise ValueError(
                "Column 'sensor_id' does not exist in the dataset."
            )

        df = df[
            df["sensor_id"].astype(str) == str(sensor_id)
        ].copy()

    if df.empty:
        raise ValueError(
            f"No data found for parameter: {parameter}"
        )

    df["datetime"] = pd.to_datetime(
        df["datetime"],
        utc=True,
        errors="coerce"
    )

    df = df.dropna(subset=["datetime"])

    df = df.sort_values("datetime")
    df = df.set_index("datetime")

    if df.index.has_duplicates:
        raise ValueError(
            f"Duplicate timestamps found for {parameter}. "
            "Check sensor_id or remove duplicate measurements."
        )

    df["value"] = pd.to_numeric(
        df["value"],
        errors="coerce"
    )

    df["temp"] = pd.to_numeric(
        df["temp"],
        errors="coerce"
    )

    df = df.asfreq(freq)

    df["value"] = df["value"].interpolate(
        method="time"
    )

    df["temp"] = df["temp"].interpolate(
        method="time"
    )

    df[["value", "temp"]] = (
        df[["value", "temp"]]
        .ffill()
        .bfill()
    )

    if df[["value", "temp"]].isna().any().any():
        raise ValueError(
            f"Missing values remain after preprocessing for {parameter}."
        )

    if len(df) < 100:
        raise ValueError(
            f"Not enough observations for {parameter}: {len(df)}"
        )

    hour = df.index.hour
    dayofweek = df.index.day_of_week

    df["hour_sin"] = np.sin(
        2 * np.pi * hour / 24
    )

    df["hour_cos"] = np.cos(
        2 * np.pi * hour / 24
    )

    df["dow_sin"] = np.sin(
        2 * np.pi * dayofweek / 7
    )

    df["dow_cos"] = np.cos(
        2 * np.pi * dayofweek / 7
    )

    print(f"Loaded observations: {len(df)}")

    return df

def train_sarimax(df, m, use_extra_features=True):

    y = df["value"]

    if use_extra_features:

        X = df[
            [
                "temp",
                "hour_sin",
                "hour_cos",
                "dow_sin",
                "dow_cos"
            ]
        ]

    else:

        X = df[["temp"]]

    split = int(len(df) * TRAIN_SIZE)

    y_selection = y.iloc[:split]
    X_selection = X.iloc[:split]

    minimum_size = N_SPLITS * CV_TEST_SIZE + 1

    if len(y_selection) < minimum_size:
        raise ValueError(
            f"Not enough training observations for "
            f"{N_SPLITS}-fold cross-validation. "
            f"Required at least {minimum_size}, "
            f"got {len(y_selection)}."
        )

    print("\nSearching for the best SARIMAX parameters...")

    auto_model = auto_arima(
        y_selection,
        X=X_selection,

        seasonal=True,
        m=m,

        start_p=0,
        start_q=0,

        max_p=3,
        max_q=3,

        start_P=0,
        start_Q=0,

        max_P=2,
        max_Q=2,

        d=None,
        D=1,

        stepwise=True,

        suppress_warnings=True,
        error_action="ignore",

        trace=True
    )

    order = auto_model.order
    seasonal_order = auto_model.seasonal_order

    print("\nBEST MODEL FOUND")
    print("Order:", order)
    print("Seasonal order:", seasonal_order)

    print("\nStarting time series cross-validation...")

    y_cv = y.iloc[:split]
    X_cv = X.iloc[:split]

    tscv = TimeSeriesSplit(
        n_splits=N_SPLITS,
        test_size=CV_TEST_SIZE
    )

    maes = []
    rmses = []

    for fold, (train_idx, test_idx) in enumerate(
        tscv.split(y_cv), 1
    ):

        print(f"\nTraining fold {fold}/{N_SPLITS}...")

        y_train = y_cv.iloc[train_idx]
        y_test = y_cv.iloc[test_idx]

        X_train = X_cv.iloc[train_idx]
        X_test = X_cv.iloc[test_idx]

        model = SARIMAX(
            endog=y_train,
            exog=X_train,

            order=order,
            seasonal_order=seasonal_order,

            enforce_stationarity=False,
            enforce_invertibility=False
        )

        results = model.fit(
            disp=False,
            maxiter=MAX_ITER,
            method="lbfgs"
        )

        forecast = results.forecast(
            steps=len(y_test),
            exog=X_test
        )

        mae = mean_absolute_error(
            y_test,
            forecast
        )

        rmse = np.sqrt(
            mean_squared_error(
                y_test,
                forecast
            )
        )

        maes.append(mae)
        rmses.append(rmse)

        print(
            f"[Fold {fold}] "
            f"MAE = {mae:.3f}, "
            f"RMSE = {rmse:.3f}"
        )

    cv_mae = np.mean(maes)
    cv_rmse = np.mean(rmses)

    print("\nFINAL CROSS-VALIDATION RESULTS")

    print(f"MAE mean:  {cv_mae:.3f}")
    print(f"RMSE mean: {cv_rmse:.3f}")

    return order, seasonal_order, cv_mae, cv_rmse

def plot_results(y_train, y_test, forecast, title):

    plt.figure(figsize=(15, 6))

    plt.plot(
        y_train.index,
        y_train,
        label="Train",
        alpha=0.7
    )

    plt.plot(
        y_test.index,
        y_test,
        label="Actual",
        color="green"
    )

    plt.plot(
        y_test.index,
        forecast,
        label="Forecast",
        color="red"
    )

    plt.title(title)

    plt.xlabel("Datetime")
    plt.ylabel("Concentration (µg/m³)")

    plt.legend()
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.show()

def save_model(model_data, filename):

    path = SAVE_DIR / f"{filename}.pkl"

    with open(path, "wb") as file:
        pickle.dump(model_data, file)

    print(f"\nModel saved successfully:")
    print(path)

def run(parameter, freq, m, name, sensor_id=None):

    print("\n" + "=" * 65)
    print(f"TRAINING SARIMAX FOR {name}")
    print("=" * 65)

    df = load_series(
        parameter=parameter,
        freq=freq,
        sensor_id=sensor_id
    )

    print("\nDATA INFORMATION")

    print("Parameter:", parameter.upper())
    print("Observations:", len(df))
    print("Start:", df.index.min())
    print("End:", df.index.max())
    print("Frequency:", freq)
    print("Seasonality:", m)

    order, seasonal, cv_mae, cv_rmse = train_sarimax(
        df,
        m=m,
        use_extra_features=EXTRA_FEATURES
    )

    # Target variable
    y = df["value"]

    # Exogenous variables
    if EXTRA_FEATURES:

        X = df[
            [
                "temp",
                "hour_sin",
                "hour_cos",
                "dow_sin",
                "dow_cos"
            ]
        ]

    else:

        X = df[["temp"]]

    split = int(len(df) * TRAIN_SIZE)

    y_train = y.iloc[:split]
    y_test = y.iloc[split:]

    X_train = X.iloc[:split]
    X_test = X.iloc[split:]

    print("\nFINAL MODEL TRAINING")

    print("Training observations:", len(y_train))
    print("Testing observations:", len(y_test))

    final_model = SARIMAX(
        endog=y_train,
        exog=X_train,

        order=order,
        seasonal_order=seasonal,

        enforce_stationarity=False,
        enforce_invertibility=False
    ).fit(
        disp=False,
        maxiter=MAX_ITER,
        method="lbfgs"
    )

    print("\nGenerating forecast...")

    forecast = final_model.forecast(
        steps=len(y_test),
        exog=X_test
    )

    mae = mean_absolute_error(
        y_test,
        forecast
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            forecast
        )
    )

    print(f"\n{name} FINAL TEST RESULTS")

    print(f"MAE:  {mae:.3f}")
    print(f"RMSE: {rmse:.3f}")

    print("\nCROSS-VALIDATION RESULTS")

    print(f"CV MAE:  {cv_mae:.3f}")
    print(f"CV RMSE: {cv_rmse:.3f}")

    plot_results(
        y_train,
        y_test,
        forecast,
        f"SARIMAX {name} 3-Hourly Forecast"
    )

    model_data = {

        "model": final_model,

        "parameter": parameter,
        "sensor_id": sensor_id,

        "frequency": freq,
        "seasonality_m": m,

        "order": order,
        "seasonal_order": seasonal,

        "y_train": y_train,
        "y_test": y_test,
        "y_pred": forecast,

        "train_datetime": y_train.index,
        "test_datetime": y_test.index,

        "X_train": X_train,
        "X_test": X_test,

        "metrics": {

            "MAE": mae,
            "RMSE": rmse,

            "CV_MAE": cv_mae,
            "CV_RMSE": cv_rmse
        }
    }

    save_model(
        model_data,
        f"SARIMAX_{name}"
    )

    print("\n" + "=" * 65)
    print(f"SARIMAX {name} TRAINING COMPLETED")
    print("=" * 65)

def main():

    print("\n")
    print("#" * 65)
    print("SARIMAX MODEL TRAINING PIPELINE")
    print("#" * 65)

    print("\nDataset:", DATA_PATH)
    print("Save directory:", SAVE_DIR)

    print("\nParameters:", PARAMETERS)
    print("Frequency:", FREQUENCY)
    print("Seasonality:", SEASONAL_PERIOD)

    print("\nStarting training process...")

    successful = []
    failed = []

    for parameter in PARAMETERS:

        name = parameter.upper()

        try:

            run(
                parameter=parameter,
                freq=FREQUENCY,
                m=SEASONAL_PERIOD,
                name=name,
                sensor_id=SENSOR_ID
            )

            successful.append(name)

        except Exception as error:

            failed.append(name)

            print("\n" + "!" * 65)
            print(f"ERROR TRAINING {name}")
            print("!" * 65)

            print(type(error).__name__, ":", error)

            warnings.warn(
                f"Training failed for {name}: {error}"
            )

    print("\n")
    print("#" * 65)
    print("SARIMAX TRAINING SUMMARY")
    print("#" * 65)

    print("\nSuccessfully trained:", successful)
    print("Failed:", failed)

    print("\nModels directory:")
    print(SAVE_DIR)

    if failed:

        print("\nWARNING: Some models were not trained.")

    else:

        print("\nALL MODELS TRAINED SUCCESSFULLY!")

    print("\nPROCESS FINISHED")
    print("#" * 65)

if __name__ == "__main__":

    main()