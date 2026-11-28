
import pandas as pd

from .loader import WEATHER_COLUMNS, SENSOR_COLUMNS


def find_missing_intervals(timestamps, interval_minutes):
    times = pd.DatetimeIndex(
        timestamps.dropna().unique()
    ).sort_values()

    if len(times) < 2:
        return []

    step = pd.Timedelta(minutes=interval_minutes)
    gaps = []

    for previous, current in zip(times[:-1], times[1:]):
        difference = current - previous

        if difference > step:
            missing_count = int(
                (difference - pd.Timedelta(nanoseconds=1)) // step
            )

            gaps.append({
                "start_utc": previous + step,
                "end_utc": previous + missing_count * step,
                "missing_records": missing_count,
                "missing_hours": missing_count * interval_minutes / 60,
                "gap_minutes": difference.total_seconds() / 60,
                "grid_aligned": difference % step == pd.Timedelta(0)
            })

    return gaps


def analyze_integrity(metadata, weather):
    summaries = []
    gaps = []
    duplicates = []
    jumps = []

    meta = metadata.set_index("station_id")

    for station_id, df in weather.items():
        interval = int(
            meta.loc[station_id, "logger_interval_min"]
        )

        step = pd.Timedelta(minutes=interval)

        valid = df[df["timestamp_utc"].notna()].copy()

        # Repeated timestamps, including all involved rows.
        repeated = valid["timestamp_utc"].duplicated(
            keep=False
        )

        # Additional exact copies.
        exact = valid.duplicated(
            subset=WEATHER_COLUMNS,
            keep="first"
        )

        # Distinct observations sharing one timestamp.
        distinct = valid.drop_duplicates(
            subset=WEATHER_COLUMNS
        )

        conflicting_times = distinct.loc[
            distinct["timestamp_utc"].duplicated(keep=False),
            "timestamp_utc"
        ].unique()

        for idx, row in valid.loc[repeated].iterrows():
            duplicates.append({
                "station_id": station_id,
                "source_row": row["source_row"],
                "timestamp_utc": row["timestamp_utc"],
                "additional_exact_copy": bool(exact.loc[idx]),
                "conflicting_timestamp": (
                    row["timestamp_utc"] in conflicting_times
                ),
                **{col: row[col] for col in SENSOR_COLUMNS}
            })

        # Check progression in ORIGINAL file order.
        differences = df["timestamp_utc"].diff()

        for position in range(1, len(df)):
            difference = differences.iloc[position]

            if pd.isna(difference) or difference == step:
                continue

            if difference < pd.Timedelta(0):
                issue = "backward_jump"
            elif difference == pd.Timedelta(0):
                issue = "repeated_timestamp"
            elif difference > step:
                issue = "forward_gap"
            else:
                issue = "short_interval"

            jumps.append({
                "station_id": station_id,
                "source_row": df.iloc[position]["source_row"],
                "previous_utc": df.iloc[position - 1]["timestamp_utc"],
                "current_utc": df.iloc[position]["timestamp_utc"],
                "difference_minutes": difference.total_seconds() / 60,
                "issue": issue
            })

        station_gaps = find_missing_intervals(
            valid["timestamp_utc"], interval
        )

        for gap in station_gaps:
            gaps.append({
                "station_id": station_id,
                **gap
            })

        summaries.append({
            "station_id": station_id,
            "total_rows": len(df),
            "invalid_timestamps": int(
                df["timestamp_utc"].isna().sum()
            ),
            "missing_sensor_cells": int(
                df[SENSOR_COLUMNS].isna().sum().sum()
            ),
            "unique_timestamps": valid["timestamp_utc"].nunique(),
            "repeated_timestamps": int(
                valid["timestamp_utc"].duplicated().sum()
            ),
            "exact_duplicates": int(exact.sum()),
            "conflicting_timestamp_groups": len(conflicting_times),
            "backward_jumps": int(
                (differences < pd.Timedelta(0)).sum()
            ),
            "forward_gaps": int((differences > step).sum()),
            "missing_within_span": sum(
                gap["missing_records"] for gap in station_gaps
            ),
            "first_timestamp": valid["timestamp_utc"].min(),
            "last_timestamp": valid["timestamp_utc"].max()
        })

    return {
        "integrity_summary": pd.DataFrame(summaries),
        "missing_intervals": pd.DataFrame(gaps),
        "duplicate_details": pd.DataFrame(duplicates),
        "timestamp_jumps": pd.DataFrame(jumps)
    }
