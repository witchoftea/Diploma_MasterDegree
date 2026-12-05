from openaq import OpenAQ
import os
import csv
import time
from collections import defaultdict
from datetime import datetime
API_KEY = "f024b3755f85855c31dca99d89d1c6bfa964b39961ad3b87d3c43e9b8250d258"
client = OpenAQ(api_key=API_KEY)
PM25_ID = 2
NO2_ID = 5
lat, lon = 52.65848, 19.05922
RADIUS_M = 25000
PARAMS_OF_INTEREST = ["no2", "pm25"]  # adjust as needed
DATE_FROM = "2025-01-01T00:00:00+00:00"
DATE_TO = "2026-01-01T00:00:00+00:00"
OUTPUT_DIR = "../monthly_data"
PAGE_LIMIT = 1000
SLEEP_BETWEEN_REQUESTS = 1  # seconds, to be gentle on rate limits
def fetch_all_measurements(client, sensor_id, date_from, date_to, page_limit=PAGE_LIMIT):
    """Fetch all measurements for a sensor across the date range, handling pagination."""
    all_results = []
    page = 1

    while True:
        response = client.measurements.list(
            sensors_id=sensor_id,
            datetime_from=date_from,
            datetime_to=date_to,
            data="measurements",
            limit=page_limit,
            page=page
        )

        results = response.results
        if not results:
            break

        all_results.extend(results)

        remaining = getattr(response.headers, "x_ratelimit_remaining", None)
        if remaining is not None and remaining < 5:
            print(f"  Rate limit low ({remaining} left), sleeping 30s...")
            time.sleep(30)
        else:
            time.sleep(SLEEP_BETWEEN_REQUESTS)

        if len(results) < page_limit:
            break

        page += 1

    return all_results
locations = client.locations.list(
    coordinates=(lat, lon),
    radius=RADIUS_M,
    limit=100
)


candidates_by_param = {p: [] for p in PARAMS_OF_INTEREST}

for location in locations.results:
    for sensor in location.sensors:
        pname = sensor.parameter.name.lower()
        if pname in candidates_by_param:
            candidates_by_param[pname].append((location, sensor))

for p, c in candidates_by_param.items():
    print(f"{p}: {len(c)} candidate sensors")
best_by_param = {}

for param, candidates in candidates_by_param.items():
    if not candidates:
        print(f"No sensors found for {param}")
        continue

    best_count = -1
    best_sensor = None
    best_location = None
    best_results = None

    for location, sensor in candidates:
        try:
            results = fetch_all_measurements(client, sensor.id, DATE_FROM, DATE_TO)
        except Exception as e:
            print(f"  Sensor {sensor.id} ({location.name}) for {param}: failed ({e})")
            continue

        count = len(results)
        print(f"  Sensor {sensor.id} ({location.name}) for {param}: {count} measurements")

        if count > best_count:
            best_count = count
            best_sensor = sensor
            best_location = location
            best_results = results

    if best_sensor:
        best_by_param[param] = {
            "sensor": best_sensor,
            "location": best_location,
            "results": best_results,
        }
        print(f"-> Best for {param}: sensor {best_sensor.id} at {best_location.name} ({best_count} measurements)\n")
        rows = []
        for param, info in best_by_param.items():
            for m in info["results"]:
                rows.append({
                    "parameter": param,
                    "location": info["location"].name,
                    "sensor_id": info["sensor"].id,
                    "datetime": m.period.datetime_from.utc,
                    "value": m.value,
                    "unit": m.parameter.units,
                })

        print(f"Total rows collected: {len(rows)}")
        os.makedirs(OUTPUT_DIR, exist_ok=True)

        rows_by_month = defaultdict(list)

        for row in rows:
            dt = datetime.fromisoformat(row["datetime"].replace("Z", "+00:00"))

            new_row = row.copy()
            new_row["datetime"] = dt.strftime("%Y-%m-%d %H:%M:%S")

            month_key = dt.strftime("%Y-%m")
            rows_by_month[month_key].append(new_row)

        fieldnames = ["parameter", "location", "sensor_id", "datetime", "value", "unit"]

        for month_key, month_rows in sorted(rows_by_month.items()):
            filepath = os.path.join(OUTPUT_DIR, f"AQ___data_{month_key}.csv")

            with open(filepath, "w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(month_rows)

            print(f"Saved {len(month_rows)} rows to {filepath}")