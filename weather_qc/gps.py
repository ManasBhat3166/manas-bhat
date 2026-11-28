
import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pynmea2


def haversine_distance(lat1, lon1, lat2, lon2):
    values = [lat1, lon1, lat2, lon2]

    if not all(np.isfinite(values)):
        return np.nan

    lat1, lon1, lat2, lon2 = map(
        math.radians, values
    )

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(lat1)
        * math.cos(lat2)
        * math.sin(dlon / 2) ** 2
    )

    a = min(1.0, max(0.0, a))

    return 6371000 * 2 * math.asin(math.sqrt(a))


def valid_coordinates(msg):
    if not msg.lat or not msg.lon:
        return False

    if msg.lat_dir not in ("N", "S"):
        return False

    if msg.lon_dir not in ("E", "W"):
        return False

    return (
        -90 <= msg.latitude <= 90
        and -180 <= msg.longitude <= 180
    )


def parse_gps_file(station_id, file):
    records = []

    with open(file, encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):

            line = line.strip()

            if not line:
                continue

            row = {
                "station_id": station_id,
                "source_line": line_number,
                "logger_utc": pd.NaT,
                "gps_utc": pd.NaT,
                "sentence_type": None,
                "checksum_valid": False,
                "fix_valid": False,
                "latitude": np.nan,
                "longitude": np.nan,
                "altitude_m": np.nan,
                "satellites": np.nan,
                "hdop": np.nan,
                "offset_seconds": np.nan,
                "error": ""
            }

            try:
                logger_text, sentence = line.split(",", 1)

                row["logger_utc"] = pd.to_datetime(
                    logger_text,
                    utc=True,
                    errors="coerce"
                )

                sentence = sentence.strip()

                row["sentence_type"] = (
                    sentence.split(",")[0][-3:]
                )

                # Require a present and correct checksum.
                msg = pynmea2.parse(sentence, check=True)

                row["checksum_valid"] = True
                row["sentence_type"] = msg.sentence_type

                if msg.sentence_type == "RMC":

                    row["fix_valid"] = msg.status == "A"

                    if row["fix_valid"]:

                        if msg.datestamp and msg.timestamp:
                            gps_time = datetime.combine(
                                msg.datestamp,
                                msg.timestamp
                            ).replace(tzinfo=timezone.utc)

                            row["gps_utc"] = pd.Timestamp(gps_time)

                        if valid_coordinates(msg):
                            row["latitude"] = msg.latitude
                            row["longitude"] = msg.longitude

                        if (
                            pd.notna(row["logger_utc"])
                            and pd.notna(row["gps_utc"])
                        ):
                            row["offset_seconds"] = (
                                row["logger_utc"] - row["gps_utc"]
                            ).total_seconds()

                elif msg.sentence_type == "GGA":

                    # Autonomous, differential and RTK fixes.
                    quality = int(msg.gps_qual or 0)

                    row["fix_valid"] = quality in {
                        1, 2, 3, 4, 5
                    }

                    row["satellites"] = float(
                        msg.num_sats or 0
                    )

                    row["hdop"] = float(
                        msg.horizontal_dil or np.nan
                    )

                    if row["fix_valid"]:
                        if valid_coordinates(msg):
                            row["latitude"] = msg.latitude
                            row["longitude"] = msg.longitude

                        if msg.altitude_units == "M":
                            row["altitude_m"] = float(
                                msg.altitude
                            )

                if pd.isna(row["logger_utc"]):
                    row["error"] = "Invalid logger timestamp"

            except (
                pynmea2.ParseError,
                ValueError,
                TypeError,
                AttributeError,
                OverflowError
            ) as error:
                row["error"] = str(error)

            records.append(row)

    return pd.DataFrame(records)


def analyze_gps(metadata, gps_files):
    summaries = []
    details = []
    meta = metadata.set_index("station_id")

    for station_id in meta.index:

        if station_id not in gps_files:
            summaries.append({
                "station_id": station_id,
                "status": "missing_gps_file"
            })
            continue

        df = parse_gps_file(
            station_id, gps_files[station_id]
        )

        if df.empty:
            summaries.append({
                "station_id": station_id,
                "status": "empty_gps_file"
            })
            continue

        details.append(df)

        trusted = df[
            df["checksum_valid"]
            & df["fix_valid"]
            & df["error"].eq("")
        ]

        rmc = trusted[
            trusted["sentence_type"].eq("RMC")
        ]

        gga = trusted[
            trusted["sentence_type"].eq("GGA")
        ]

        positions = trusted.dropna(
            subset=["latitude", "longitude"]
        )

        offsets = rmc["offset_seconds"].dropna()

        station = meta.loc[station_id]

        distances = [
            haversine_distance(
                station["lat"],
                station["lon"],
                row.latitude,
                row.longitude
            )
            for row in positions.itertuples()
        ]

        altitudes = gga["altitude_m"].dropna()

        altitude = (
            altitudes.median()
            if len(altitudes)
            else np.nan
        )

        summaries.append({
            "station_id": station_id,
            "status": "parsed",
            "total_sentences": len(df),
            "valid_checksums": int(
                df["checksum_valid"].sum()
            ),
            "invalid_checksums_or_parse": int(
                (~df["checksum_valid"]).sum()
            ),
            "valid_fixes": len(trusted),
            "valid_rmc_offsets": len(offsets),
            "valid_gga": len(gga),
            "median_offset_seconds": offsets.median(),
            "min_offset_seconds": offsets.min(),
            "max_offset_seconds": offsets.max(),
            "metadata_lat": station["lat"],
            "metadata_lon": station["lon"],
            "gps_median_lat": positions["latitude"].median(),
            "gps_median_lon": positions["longitude"].median(),
            "median_position_error_m": (
                np.nanmedian(distances)
                if distances else np.nan
            ),
            "metadata_elevation_m": station["elevation_m"],
            "gps_median_elevation_m": altitude,
            "elevation_difference_m": (
                altitude - station["elevation_m"]
            ),
            "median_hdop": gga["hdop"].median()
        })

    gps_details = (
        pd.concat(details, ignore_index=True)
        if details else pd.DataFrame()
    )

    return pd.DataFrame(summaries), gps_details


def detect_clock_segments(
    gps_details,
    tolerance_seconds=60,
    min_observations=3
):
    if gps_details.empty:
        return pd.DataFrame()

    trusted = gps_details[
        gps_details["checksum_valid"]
        & gps_details["fix_valid"]
        & gps_details["error"].eq("")
        & gps_details["sentence_type"].eq("RMC")
        & gps_details["offset_seconds"].notna()
    ].copy()

    results = []

    for station_id, group in trusted.groupby("station_id"):

        # GPS file order is preserved.
        group = group.sort_values("source_line")

        current_segment = []
        previous = None

        # Estimate normal GPS sampling interval.
        cadence = group["gps_utc"].diff().dt.total_seconds()
        positive = cadence[cadence > 0]

        normal_cadence = (
            positive.median()
            if len(positive) else np.nan
        )

        def save_segment(segment):
            if not segment:
                return

            data = pd.DataFrame(segment)
            offsets = data["offset_seconds"]

            median_offset = offsets.median()

            results.append({
                "station_id": station_id,
                "first_gps_line": data["source_line"].iloc[0],
                "last_gps_line": data["source_line"].iloc[-1],
                "gps_start_utc": data["gps_utc"].iloc[0],
                "gps_end_utc": data["gps_utc"].iloc[-1],
                "logger_start_utc": data["logger_utc"].iloc[0],
                "logger_end_utc": data["logger_utc"].iloc[-1],
                "observations": len(data),
                "median_offset_seconds": median_offset,
                "offset_hours": median_offset / 3600,
                "offset_mad_seconds": (
                    offsets - median_offset
                ).abs().median(),
                "candidate_correction_seconds": -median_offset,
                "persistent": len(data) >= min_observations,
                "nonzero_offset": (
                    abs(median_offset) > tolerance_seconds
                )
            })

        for row in group.to_dict("records"):

            if current_segment:
                reference = np.median([
                    item["offset_seconds"]
                    for item in current_segment
                ])

                time_gap = (
                    row["gps_utc"] - previous["gps_utc"]
                ).total_seconds()

                changed = (
                    abs(row["offset_seconds"] - reference)
                    > tolerance_seconds
                )

                discontinuity = (
                    time_gap <= 0
                    or (
                        np.isfinite(normal_cadence)
                        and time_gap > 3 * normal_cadence
                    )
                )

                if changed or discontinuity:
                    save_segment(current_segment)
                    current_segment = []

            current_segment.append(row)
            previous = row

        save_segment(current_segment)

    return pd.DataFrame(results)
