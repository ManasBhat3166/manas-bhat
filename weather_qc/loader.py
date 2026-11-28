
from pathlib import Path

import numpy as np
import pandas as pd


SENSOR_COLUMNS = [
    "temp_c",
    "rh_pct",
    "pressure_hpa",
    "wind_kmh",
    "wind_dir_deg",
    "rain_mm",
    "ghi_wm2",
]

WEATHER_COLUMNS = ["timestamp_utc"] + SENSOR_COLUMNS

METADATA_COLUMNS = [
    "station_id",
    "name",
    "lat",
    "lon",
    "elevation_m",
    "logger_interval_min",
]


def load_dataset(pack_path):
    root = Path(pack_path)

    if not root.is_dir():
        raise FileNotFoundError(f"Dataset not found: {root}")

    metadata = pd.read_csv(
        root / "stations.csv",
        dtype={"station_id": str}
    )

    missing = set(METADATA_COLUMNS) - set(metadata.columns)

    if missing:
        raise ValueError(f"Missing metadata columns: {missing}")

    if metadata["station_id"].isna().any():
        raise ValueError("Missing station ID in metadata")

    if metadata["station_id"].duplicated().any():
        raise ValueError("Duplicate station IDs in metadata")

    for col in ["lat", "lon", "elevation_m", "logger_interval_min"]:
        metadata[col] = pd.to_numeric(
            metadata[col], errors="coerce"
        )

    intervals = metadata["logger_interval_min"]

    if (
        not np.isfinite(intervals).all()
        or (intervals <= 0).any()
        or (intervals % 1 != 0).any()
    ):
        raise ValueError("Invalid logging interval")

    weather = {}

    for file in sorted((root / "data").glob("*.csv")):
        station_id = file.stem
        df = pd.read_csv(file)

        missing = set(WEATHER_COLUMNS) - set(df.columns)

        if missing:
            raise ValueError(f"{file.name}: missing {missing}")

        # Preserve original CSV row order.
        df["source_row"] = np.arange(2, len(df) + 2)
        df["station_id"] = station_id

        df["timestamp_raw"] = df["timestamp_utc"]

        df["timestamp_utc"] = pd.to_datetime(
            df["timestamp_utc"],
            errors="coerce",
            utc=True
        )

        for col in SENSOR_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce")

        weather[station_id] = df

    if not weather:
        raise ValueError("No weather CSV files found")

    unknown = set(weather) - set(metadata["station_id"])

    if unknown:
        raise ValueError(f"Stations missing metadata: {unknown}")

    gps_files = {
        file.stem: file
        for file in (root / "gps").glob("*.nmea")
    }

    return metadata, weather, gps_files
