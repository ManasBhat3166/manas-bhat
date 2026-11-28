import pandas as pd


def refine_clock_correction(
    weather,
    gps_segment,
    interval_minutes,
    tolerance_seconds=60,
):
    """
    Reconcile a persistent GPS clock offset with a
    discontinuity in the original weather row sequence.

    Returns a corrected copy and correction evidence.
    Never modifies the original dataframe.
    """

    result = weather.copy().reset_index(drop=True)

    timestamps = pd.to_datetime(
        result["timestamp_utc"],
        utc=True,
        errors="coerce",
    )

    if timestamps.isna().any():
        return result, None

    expected = interval_minutes * 60

    gps_offset = float(
        gps_segment["median_offset_seconds"]
    )

    if abs(gps_offset) <= tolerance_seconds:
        return result, None

    gps_correction = -gps_offset

    gps_start = pd.to_datetime(
        gps_segment["gps_start_utc"], utc=True
    )

    differences = timestamps.diff().dt.total_seconds()

    candidates = []

    for i in range(1, len(result)):

        observed = differences.iloc[i]
        correction = expected - observed

        if abs(correction) <= tolerance_seconds:
            continue

        # GPS and weather evidence must agree.
        if abs(correction - gps_correction) > tolerance_seconds:
            continue

        corrected_start = (
            timestamps.iloc[i]
            + pd.Timedelta(seconds=correction)
        )

        # GPS evidence should support the reset boundary.
        if corrected_start > gps_start:
            continue

        if gps_start - corrected_start > pd.Timedelta(hours=2):
            continue

        candidates.append((i, correction))

    # Refuse ambiguous corrections.
    if len(candidates) != 1:
        return result, None

    start_index, correction = candidates[0]

    corrected = timestamps.copy()

    corrected.iloc[start_index:] += pd.Timedelta(
        seconds=correction
    )

    # Validate before accepting the correction.
    if corrected.duplicated().any():
        return result, None

    if not corrected.is_monotonic_increasing:
        return result, None

    corrected_steps = (
        corrected.diff().dropna().dt.total_seconds()
    )

    # Allow missing intervals but require grid alignment.
    if not (corrected_steps % expected == 0).all():
        return result, None

    result["timestamp_utc"] = corrected

    evidence = {
        "start_index": start_index,
        "gps_correction_seconds": gps_correction,
        "refined_correction_seconds": correction,
        "affected_records": len(result) - start_index,
        "recorded_start": timestamps.iloc[start_index],
        "corrected_start": corrected.iloc[start_index],
        "corrected_end": corrected.iloc[-1],
        "remaining_duplicates": int(
            corrected.duplicated().sum()
        ),
    }

    return result, evidence