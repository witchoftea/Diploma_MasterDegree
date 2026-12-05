
from datetime import datetime
from pathlib import Path

from meteostat import Point, hourly, stations

LATITUDE = 52.6482
LONGITUDE = 19.0678
ELEVATION = 58

START = datetime(2025, 1, 1)
END = datetime(2025, 12, 31)

OUTPUT_FILE = Path("../monthly_data/Meteostat_data_2025.csv")

NUMBER_OF_STATIONS = 5

def main():

    # Create output directory if it does not exist
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Define geographical location
    location = Point(LATITUDE, LONGITUDE, ELEVATION)

    print("Searching for nearby weather stations...")

    # Find nearby stations
    location = Point(LATITUDE, LONGITUDE, ELEVATION)

    station_list = stations.nearby(location)
    station_list = station_list.head(NUMBER_OF_STATIONS)

    if station_list.empty:
        print("No nearby stations found.")
        return

    print("\nNearby stations:")
    print(station_list[["name", "country", "region"]])

    # Try each station until hourly data is found
    df = None

    for station_id in station_list.index:

        print(f"\nTrying station: {station_id}")

        try:
            data = hourly(station_id, START, END)
            temp_df = data.fetch()

            if not temp_df.empty:
                df = temp_df

                print(f"Data found from station: {station_id}")
                break

            print(f"No data available from station: {station_id}")

        except Exception as e:
            print(f"Error retrieving station {station_id}: {e}")

    # Save results
    if df is None or df.empty:

        print("\nNo hourly data found for this location and period.")

    else:

        df.to_csv(OUTPUT_FILE)

        print("\nData preview:")
        print(df.head())

        print(f"\nData successfully saved to: {OUTPUT_FILE}")
        print(f"Total records: {len(df)}")

if __name__ == "__main__":
    main()
