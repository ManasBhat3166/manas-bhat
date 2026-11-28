
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from weather_qc.loader import load_dataset
from weather_qc.integrity import analyze_integrity
from weather_qc.gps import (
    analyze_gps,
    detect_clock_segments
)


def save_table(df, name, output):
    path = output / f"{name}.csv"
    df.to_csv(path, index=False)
    print(f"Saved: {path}")


def plot_clock_offsets(details, output):

    if details.empty:
        return

    trusted = details[
        details["checksum_valid"]
        & details["fix_valid"]
        & details["error"].eq("")
        & details["offset_seconds"].notna()
    ]

    stations = sorted(
        details["station_id"].unique()
    )

    fig, axes = plt.subplots(
        len(stations),
        1,
        figsize=(14, max(4, len(stations) * 2.2)),
        sharex=True,
        squeeze=False
    )

    for ax, station_id in zip(axes[:, 0], stations):

        station = trusted[
            trusted["station_id"].eq(station_id)
        ]

        ax.scatter(
            station["gps_utc"],
            station["offset_seconds"] / 3600,
            s=5
        )

        ax.axhline(0, linestyle="--", alpha=0.5)
        ax.set_ylabel(f"{station_id}\nHours")
        ax.grid(alpha=0.2)

        if station.empty:
            ax.text(
                0.5, 0.5,
                "No validated GPS time evidence",
                transform=ax.transAxes,
                ha="center"
            )

    axes[0, 0].set_title(
        "Logger clock offset relative to validated GPS UTC"
    )

    axes[-1, 0].set_xlabel("GPS UTC")

    fig.tight_layout()
    fig.savefig(
        output / "gps_clock_offsets.png",
        dpi=160
    )
    plt.close(fig)


def plot_metadata_comparison(summary, output):

    if "median_position_error_m" not in summary:
        return

    valid = summary.dropna(
        subset=["median_position_error_m"]
    )

    if not valid.empty:
        fig, ax = plt.subplots(figsize=(10, 5))

        ax.bar(
            valid["station_id"],
            valid["median_position_error_m"]
        )

        ax.set_title("GPS position vs installation metadata")
        ax.set_ylabel("Median distance error (m)")
        ax.grid(axis="y", alpha=0.2)

        fig.tight_layout()
        fig.savefig(
            output / "gps_position_errors.png",
            dpi=160
        )
        plt.close(fig)

    valid = summary.dropna(
        subset=["gps_median_elevation_m"]
    )

    if not valid.empty:
        ax = valid.set_index("station_id")[
            [
                "metadata_elevation_m",
                "gps_median_elevation_m"
            ]
        ].plot.bar(figsize=(11, 5))

        ax.set_title("Metadata elevation vs GPS elevation")
        ax.set_ylabel("Elevation (m)")

        fig = ax.get_figure()
        fig.tight_layout()
        fig.savefig(
            output / "gps_elevation_comparison.png",
            dpi=160
        )
        plt.close(fig)


def main():

    parser = argparse.ArgumentParser(
        description="Phase 2: Data integrity and GPS validation"
    )

    parser.add_argument(
        "pack_path",
        help="Path to extracted dataset folder"
    )

    parser.add_argument(
        "--output",
        default="outputs/phase2"
    )

    parser.add_argument(
        "--clock-tolerance",
        type=float,
        default=60
    )

    parser.add_argument(
        "--min-gps-observations",
        type=int,
        default=3
    )

    args = parser.parse_args()

    if args.clock_tolerance <= 0:
        parser.error("Clock tolerance must be positive")

    if args.min_gps_observations < 2:
        parser.error("At least two GPS observations required")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    print("\nLoading dataset...")

    metadata, weather, gps_files = load_dataset(
        args.pack_path
    )

    print(f"Weather stations: {len(weather)}")
    print(f"GPS files: {len(gps_files)}")
    print(f"Weather records: {sum(map(len, weather.values()))}")

    print("\nRunning data integrity checks...")

    integrity = analyze_integrity(metadata, weather)

    for name, table in integrity.items():
        save_table(table, name, output)

    print("\nValidating GPS sentences...")

    gps_summary, gps_details = analyze_gps(
        metadata, gps_files
    )

    save_table(gps_summary, "gps_summary", output)
    save_table(gps_details, "gps_details", output)

    print("\nDetecting clock offset segments...")

    segments = detect_clock_segments(
        gps_details,
        tolerance_seconds=args.clock_tolerance,
        min_observations=args.min_gps_observations
    )

    save_table(segments, "clock_segments", output)

    if not segments.empty:
        candidates = segments[
            segments["persistent"]
            & segments["nonzero_offset"]
        ]
    else:
        candidates = segments.copy()

    save_table(
        candidates,
        "clock_candidates",
        output
    )

    print("\nGenerating plots...")

    plot_clock_offsets(gps_details, output)
    plot_metadata_comparison(gps_summary, output)

    report = [
        "PHASE 2: DATA INTEGRITY AND GPS VALIDATION",
        "=" * 65,
        f"Dataset: {args.pack_path}",
        f"Weather stations: {len(weather)}",
        f"Clock tolerance: {args.clock_tolerance} seconds",
        f"Minimum GPS observations: {args.min_gps_observations}",
        "\nINTEGRITY SUMMARY",
        integrity["integrity_summary"].to_string(index=False),
        "\nMISSING INTERVALS (RECORDED CLOCK)",
        integrity["missing_intervals"].to_string(index=False),
        "\nTIMESTAMP JUMPS",
        integrity["timestamp_jumps"].to_string(index=False),
        "\nGPS SUMMARY",
        gps_summary.to_string(index=False),
        "\nCLOCK SEGMENTS",
        segments.to_string(index=False),
        "\nPERSISTENT CLOCK OFFSET CANDIDATES",
        candidates.to_string(index=False),
        "\nLIMITATIONS",
        "Recorded-clock gaps are provisional.",
        "GPS segment endpoints are evidence bounds.",
        "Metadata differences require contextual validation.",
        "No weather records have been corrected or deleted."
    ]

    text = "\n".join(report)

    (output / "phase2_summary.txt").write_text(
        text,
        encoding="utf-8"
    )

    print("\n" + text)

    print("\nPhase 2 diagnostics completed.")
    print(f"Output directory: {output.resolve()}")
    print("Original dataset remains unchanged.")


if __name__ == "__main__":
    main()
