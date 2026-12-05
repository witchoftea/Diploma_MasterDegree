from pathlib import Path
import glob
import sys
import pandas as pd

AIR_FOLDER = Path("../monthly_data")
WEATHER_FILE = Path("../monthly_data/Meteostat_data_2025.csv")
OUTPUT_FILE = Path("../outputs/air_quality_2025_with_temp.csv")

REQUIRED_COLUMNS = [
    "parameter",
    "location",
    "sensor_id",
    "datetime",
    "value",
    "unit",
]

def load_air_quality(folder: Path) -> pd.DataFrame:
    """Load and combine air-quality CSV files."""

    air_files = glob.glob(str(folder / "*.csv"))

    if not air_files:
        raise FileNotFoundError(
            f"No CSV files found in {folder}"
        )

    air_list = []

    for file in air_files:
        df = pd.read_csv(file)

        # Normalize column names
        df.columns = df.columns.str.strip().str.lower()

        # Skip files that are not air-quality datasets
        if not all(col in df.columns for col in REQUIRED_COLUMNS):
            print(f"Skipped file: {file}")
            continue

        df = df[REQUIRED_COLUMNS]
        air_list.append(df)

        print(f"Loaded: {file}")

    if not air_list:
        raise ValueError(
            "No valid air-quality CSV files were found."
        )

    air = pd.concat(air_list, ignore_index=True)

    print(f"Total air-quality records: {len(air)}")

    return air


def load_weather(file: Path) -> pd.DataFrame:
    """Load and prepare weather data."""

    if not file.exists():
        raise FileNotFoundError(
            f"Weather file not found: {file}"
        )

    weather = pd.read_csv(file)

    weather.columns = weather.columns.str.strip().str.lower()

    required_weather_cols = ["time", "temp"]

    if not all(col in weather.columns for col in required_weather_cols):
        raise ValueError(
            f"Weather file must contain columns: {required_weather_cols}"
        )

    weather = weather[required_weather_cols]

    return weather


def merge_datasets(
    air: pd.DataFrame,
    weather: pd.DataFrame
) -> pd.DataFrame:
    """Merge air-quality and weather data by datetime."""

    air["datetime"] = pd.to_datetime(
        air["datetime"],
        utc=True
    )

    weather["time"] = pd.to_datetime(
        weather["time"],
        utc=True
    )

    merged = pd.merge(
        air,
        weather,
        left_on="datetime",
        right_on="time",
        how="left"
    )

    merged = merged.drop(columns=["time"])

    merged = merged.sort_values(
        ["datetime", "parameter"]
    )

    # Convert UTC timestamps to timezone-naive strings
    merged["datetime"] = (
        merged["datetime"]
        .dt.tz_localize(None)
        .dt.strftime("%Y-%m-%d %H:%M:%S")
    )

    return merged


def save_dataset(
    df: pd.DataFrame,
    output_file: Path
) -> None:
    """Save the merged dataset to CSV."""

    output_file.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        output_file,
        index=False
    )

    print(f"Saved to: {output_file}")
    print(f"Total records: {len(df)}")

def main():

    try:
        print("Loading air-quality data...")

        air = load_air_quality(AIR_FOLDER)

        print("\nLoading weather data...")

        weather = load_weather(WEATHER_FILE)

        print("\nMerging datasets...")

        merged = merge_datasets(
            air,
            weather
        )

        print("\nSaving result...")

        save_dataset(
            merged,
            OUTPUT_FILE
        )

        print("\nProcessing completed successfully.")

    except Exception as e:
        print(
            f"\nError: {e}",
            file=sys.stderr
        )

        raise SystemExit(1)


if __name__ == "__main__":
    main()