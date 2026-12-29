"""Download daily ERA5 atmosphere for the repo's 35 Assam district centroids."""
import argparse
import csv
import gzip
import json
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from pathlib import Path
from urllib.parse import urlencode

ROOT = Path(__file__).resolve().parents[1]
API = "https://archive-api.open-meteo.com/v1/archive"
VARIABLES = (
    "pressure_msl_mean",
    "temperature_2m_mean",
    "wind_speed_10m_mean",
    "relative_humidity_2m_mean",
    "dew_point_2m_mean",
    "precipitation_sum",
)
UNITS = ("hPa", "°C", "km/h", "%", "°C", "mm")


def fetch_batch(task):
    year, offset, districts, cache = task
    start, end = date(year, 1, 1), date(year, 12, 31)
    dates = [(start + timedelta(days=i)).isoformat() for i in range((end - start).days + 1)]
    params = {
        "latitude": ",".join(f'{float(row["latitude"]):.5f}' for row in districts),
        "longitude": ",".join(f'{float(row["longitude"]):.5f}' for row in districts),
        "start_date": str(start),
        "end_date": str(end),
        "daily": ",".join(VARIABLES),
        "timezone": "Asia/Kolkata",
        "models": "era5",
    }
    url = f"{API}?{urlencode(params)}"
    cache_file = cache / f"{year}_{offset:02d}.json"
    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        payload = cached["payload"] if cached["url"] == url else None
    else:
        payload = None
    needs_cache = payload is None
    if needs_cache:
        payload = json.loads(subprocess.check_output(
            ["curl", "--fail", "--silent", "--show-error", "--retry", "3",
             "--retry-max-time", "90", "--max-time", "40", url]
        ))
    locations = payload if isinstance(payload, list) else [payload]
    if len(locations) != len(districts):
        raise ValueError(f"Unexpected location count for {year}, batch {offset}")
    output = []
    for district, location in zip(districts, locations):
        daily = location["daily"]
        if (location["utc_offset_seconds"] != 19800 or daily["time"] != dates
                or tuple(location["daily_units"][key] for key in VARIABLES) != UNITS):
            raise ValueError(f"Unexpected dates, time zone, or units for {district['district']}, {year}")
        for day, *values in zip(dates, *(daily[key] for key in VARIABLES), strict=True):
            if any(v is None or not math.isfinite(v) for v in values):
                raise ValueError(f"Invalid daily data for {district['district']}, {day}")
            output.append((district["district"], day, *values))
    if needs_cache:
        cache_file.write_text(json.dumps({"url": url, "payload": payload}), encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--districts", type=Path, default=ROOT / "processed/assam_districts.csv")
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="Destination .csv.gz")
    args = parser.parse_args()
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    with args.districts.open(encoding="utf-8", newline="") as source:
        districts = list(csv.DictReader(source))
    batches = [
        (year, offset, districts[offset:offset + 7], args.cache_dir)
        for year in range(2018, 2026)
        for offset in range(0, len(districts), 7)
    ]
    temporary = args.output.with_suffix(".tmp")
    with ThreadPoolExecutor(max_workers=4) as pool, gzip.open(
        temporary, "wt", encoding="utf-8", newline=""
    ) as destination:
        writer = csv.writer(destination)
        writer.writerow(("district", "date", *VARIABLES))
        count = 0
        for index, rows in enumerate(pool.map(fetch_batch, batches), start=1):
            writer.writerows(rows)
            count += len(rows)
            print(f"Validated batch {index}/{len(batches)} ({count:,} rows)", flush=True)
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
