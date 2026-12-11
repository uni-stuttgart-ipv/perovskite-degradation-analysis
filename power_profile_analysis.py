#Power Profile and Short-Term Forecasting Analysis

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.backends.backend_pdf import PdfPages

BASE = Path(__file__).resolve().parent
RUN = (
    BASE
    / "lstm_run_2026_07_25_193610_150_epo_T_H_TH"
)
ALIGNED_CSV = (
    RUN
    / "lstm_results"
    / "pce_analysis_output_area_0.7"
    / "aligned_df_0.7.csv"
)
TEST_PARQUET = (
    RUN
    / "training_data"
    / "test_scaled.parquet"
)


#peak tail analysis
def analyse_peak_tail():
    OUT = BASE / "peak_tail_extended"
    OUT.mkdir(parents=True, exist_ok=True)

    # Load prediction results
    pred = pd.read_csv(ALIGNED_CSV)

    pred["timestamp"] = pd.to_datetime(
        pred["timestamp"], utc=True
    )

    pred = pred[
        pred["_split"].astype(str).str.lower() == "test"
    ].copy()

    pred = (
        pred.sort_values("timestamp")
        .drop_duplicates("timestamp")
    )
    # Load processed test data
    test = pd.read_parquet(TEST_PARQUET)

    validity = (
        test[["bad_day_perovskite_1", "P_perovskite_1"]]
        .reset_index()
        .rename(columns={"_time": "timestamp"})
    )

    validity["timestamp"] = pd.to_datetime(
        validity["timestamp"], utc=True
    )

    # Merge and filter valid measurements
    df = pred.merge(
        validity,
        on="timestamp",
        how="inner",
        validate="one_to_one"
    )

    df = df[
        (df["bad_day_perovskite_1"] == 0)
        & df["P_perovskite_1"].notna()
        & df["true_P_perovskite_1"].notna()
        & df["pred_P_perovskite_1"].notna()
    ].copy()

    # Exclude suspicious zero readings
    df = df[
        ~(
            (df["Irr"] >= 100)
            & (df["P_perovskite_1"] == 0)
            & (df["true_P_perovskite_1"] == 0)
        )
    ].copy()

    df["date"] = df["timestamp"].dt.date

    results = []
    peak_records = []

    # Daily peak and tail analysis
    for date, day in df.groupby("date"):

        day = day.sort_values("timestamp").copy()

        # Minimum observation criterion
        if len(day) < 12:
            continue

        # Identify measured daily maximum
        peak_idx = day["true_P_perovskite_1"].idxmax()
        peak_time = day.loc[peak_idx, "timestamp"]
        daily_peak = day.loc[
            peak_idx, "true_P_perovskite_1"
        ]
        predicted_at_peak = day.loc[
            peak_idx, "pred_P_perovskite_1"
        ]
        # Signed error at measured daily maximum
        signed_peak = predicted_at_peak - daily_peak

        peak_records.append({
            "date": date,
            "peak_time": peak_time,
            "measured_peak_W": daily_peak,
            "signed_peak_error_W": signed_peak,
            "signed_peak_error_pct": (
                100 * signed_peak / daily_peak
                if daily_peak > 0 else np.nan
            )
        })

        # Time difference from measured maximum
        minutes_from_peak = (
            (day["timestamp"] - peak_time)
            .dt.total_seconds() / 60
        )

        # Define daily power regions
        day["region"] = np.select(
            [
                minutes_from_peak < -30,
                minutes_from_peak.between(-30, 30),
                minutes_from_peak > 30
            ],
            ["Rising tail", "Peak", "Falling tail"],
            default="Other"
        )

        day["absolute_error_W"] = abs(
            day["pred_P_perovskite_1"]
            - day["true_P_perovskite_1"]
        )

        # Regional error calculations
        for region, group in day.groupby("region"):

            mae = group["absolute_error_W"].mean()

            regional_mean = (
                group["true_P_perovskite_1"].mean()
            )

            # MAE normalised by daily maximum
            nmae_daily_peak = (
                100 * mae / daily_peak
                if daily_peak > 0 else np.nan
            )

            # MAE normalised by regional mean
            nmae_regional_mean = (
                100 * mae / regional_mean
                if regional_mean > 0 else np.nan
            )

            results.append({
                "date": date,
                "region": region,
                "observations": len(group),
                "MAE_W": mae,
                "daily_peak_W": daily_peak,
                "regional_mean_W": regional_mean,
                "NMAE_daily_peak_pct": nmae_daily_peak,
                "NMAE_regional_mean_pct": nmae_regional_mean
            })

    # Save daily regional results
    regions = ["Rising tail", "Peak", "Falling tail"]

    daily_results = pd.DataFrame(results)

    if daily_results.empty:
        raise RuntimeError("No eligible days found.")

    daily_results.to_csv(
        OUT / "daily_regional_errors.csv",
        index=False
    )

    # Regional summary function
    def summarise(data):

        return (
            data.groupby("region")
            .agg(
                days=("date", "nunique"),

                total_observations=(
                    "observations", "sum"
                ),

                mean_observations_per_day=(
                    "observations", "mean"
                ),

                mean_MAE_W=(
                    "MAE_W", "mean"
                ),

                mean_NMAE_daily_peak_pct=(
                    "NMAE_daily_peak_pct", "mean"
                ),

                valid_daily_peak_ratios=(
                    "NMAE_daily_peak_pct", "count"
                ),

                mean_NMAE_regional_mean_pct=(
                    "NMAE_regional_mean_pct", "mean"
                ),

                valid_regional_ratios=(
                    "NMAE_regional_mean_pct", "count"
                )
            )
            .reindex(regions)
        )

    # Summary using all available days
    summary = summarise(daily_results)

    summary.to_csv(
        OUT / "regional_summary_all_days.csv"
    )

    print("\nREGIONAL SUMMARY - ALL AVAILABLE DAYS\n")

    print(summary.round(4).to_string())

    # Comparison using common days
    counts = daily_results.groupby("date")[
        "region"
    ].nunique()

    common_dates = counts[counts == 3].index

    common = daily_results[
        daily_results["date"].isin(common_dates)
    ]

    common_summary = summarise(common)

    common_summary.to_csv(
        OUT / "regional_summary_common_days.csv"
    )

    print(
        "\nREGIONAL SUMMARY - COMMON DAYS:",
        len(common_dates)
    )

    print(common_summary.round(4).to_string())

    # Signed peak error analysis
    peaks = pd.DataFrame(peak_records)

    peaks.to_csv(
        OUT / "daily_signed_peak_errors.csv",
        index=False
    )

    e = peaks["signed_peak_error_W"]

    n = len(e)

    zero = np.isclose(
        e, 0, atol=1e-9, rtol=0
    )

    over = (e > 0) & ~zero
    under = (e < 0) & ~zero

    stats = pd.Series({

        "days": n,

        "overestimated_days": int(over.sum()),

        "underestimated_days": int(under.sum()),

        "zero_error_days": int(zero.sum()),

        "overestimated_pct": (
            100 * over.sum() / n
        ),

        "underestimated_pct": (
            100 * under.sum() / n
        ),

        "zero_error_pct": (
            100 * zero.sum() / n
        ),

        "mean_signed_error_W": e.mean(),

        "median_signed_error_W": e.median(),

        "std_signed_error_W": e.std(),

        "mean_absolute_error_W": e.abs().mean(),

        "mean_signed_error_pct": (
            peaks["signed_peak_error_pct"].mean()
        ),

        "mean_absolute_error_pct": (
            peaks["signed_peak_error_pct"].abs().mean()
        ),

        "valid_relative_peak_days": (
            peaks["signed_peak_error_pct"].count()
        )
    })

    stats.to_csv(
        OUT / "signed_peak_summary.csv",
        header=["value"]
    )

    print("\nSIGNED ERRORS AT EXACT DAILY MAXIMUM\n")

    print(stats.round(4).to_string())

    # Histogram of signed peak errors
    fig, ax = plt.subplots(figsize=(7, 4))

    ax.hist(
        e,
        bins=12,
        edgecolor="black"
    )

    ax.axvline(
        0,
        color="black",
        linestyle="--",
        label="Zero error"
    )

    ax.set_xlabel(
        "Signed error at measured daily maximum (W)"
    )

    ax.set_ylabel("Number of days")

    ax.legend()

    fig.tight_layout()

    fig.savefig(
        OUT / "signed_peak_histogram.png",
        dpi=300
    )

    plt.close(fig)

    # Signed peak errors by date
    fig, ax = plt.subplots(figsize=(10, 4))

    ax.bar(
        pd.to_datetime(peaks["date"]),
        e,
        width=0.8
    )

    ax.axhline(
        0,
        color="black",
        linewidth=0.8
    )

    ax.set_xlabel("Date")

    ax.set_ylabel("Signed peak error (W)")

    fig.autofmt_xdate()

    fig.tight_layout()

    fig.savefig(
        OUT / "signed_peak_by_date.png",
        dpi=300
    )

    plt.close(fig)

    print("\nAnalysis completed.")
    print("Results saved to:", OUT)

#Daily power profile
def plot_daily_profiles():
    OUTPUT_DIR = BASE / "daily_power_plots_valid"
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    PDF_PATH = OUTPUT_DIR / "daily_power_comparison_valid.pdf"
   # Load predictions
    pred = pd.read_csv(ALIGNED_CSV)
    pred["timestamp"] = pd.to_datetime(
        pred["timestamp"], utc=True
    )

    pred = pred[
        pred["_split"].astype(str).str.lower() == "test"
    ].copy()

    pred = pred.sort_values("timestamp")

    pred = pred.drop_duplicates(
        subset=["timestamp"], keep="first"
    )

    # Load validity information
    test = pd.read_parquet(TEST_PARQUET)

    validity = test[
        ["bad_day_perovskite_1", "P_perovskite_1"]
    ].copy()

    validity = validity.reset_index()

    validity = validity.rename(
        columns={"_time": "timestamp"}
    )

    validity["timestamp"] = pd.to_datetime(
        validity["timestamp"], utc=True
    )

    # Match predictions with validity flags
    df = pred.merge(
        validity,
        on="timestamp",
        how="left",
        validate="one_to_one",
        indicator=True
    )

    print("Prediction rows:", len(df))

    print(
        "Unmatched timestamps:",
        (df["_merge"] != "both").sum()
    )

    # Keep only valid observations
    df = df[
        (df["_merge"] == "both")
        & (df["bad_day_perovskite_1"] == 0)
        & (df["P_perovskite_1"].notna())
        & (df["true_P_perovskite_1"].notna())
        & (df["pred_P_perovskite_1"].notna())
    ].copy()

    print("Valid rows remaining:", len(df))

    # Create daily plots
    df["date"] = df["timestamp"].dt.date

    with PdfPages(PDF_PATH) as pdf:

        for date, day in df.groupby("date"):

            fig, ax = plt.subplots(figsize=(12, 5))

            ax.plot(
                day["timestamp"],
                day["true_P_perovskite_1"],
                color="blue",
                linewidth=1.8,
                label="Measured power"
            )

            ax.plot(
                day["timestamp"],
                day["pred_P_perovskite_1"],
                color="red",
                linestyle="--",
                linewidth=1.8,
                label="Predicted power"
            )

            ax.set_title(
                f"Measured vs Predicted Power - Perovskite 1\n{date}"
            )

            ax.set_xlabel("Time (UTC)")
            ax.set_ylabel("Power (W)")

            ax.xaxis.set_major_formatter(
                mdates.DateFormatter("%H:%M", tz=mdates.UTC)
            )

            ax.grid(True, alpha=0.3)
            ax.legend()

            fig.autofmt_xdate()
            fig.tight_layout()

            fig.savefig(
                OUTPUT_DIR / f"{date}.png",
                dpi=200,
                bbox_inches="tight"
            )

            pdf.savefig(fig)

            plt.close(fig)

    print("\nSaved corrected PDF:")
    print(PDF_PATH)

#Short term power variation
def analyse_power_changes():
    # Load predictions
    pred = pd.read_csv(ALIGNED_CSV)
    pred["timestamp"] = pd.to_datetime(
        pred["timestamp"], utc=True
    )

    pred = pred[
        pred["_split"].astype(str).str.lower() == "test"
    ].copy()

    pred = pred.sort_values("timestamp")

    pred = pred.drop_duplicates(
        subset=["timestamp"],
        keep="first"
    )

    # Load validity information
    test = pd.read_parquet(TEST_PARQUET)

    validity = test[
        [
            "bad_day_perovskite_1",
            "P_perovskite_1",
            "bad_day_perovskite_2",
            "P_perovskite_2"
        ]
    ].copy()

    validity = validity.reset_index()

    validity = validity.rename(
        columns={"_time": "timestamp"}
    )

    validity["timestamp"] = pd.to_datetime(
        validity["timestamp"], utc=True
    )

    # Merge predictions and validity information
    df = pred.merge(
        validity,
        on="timestamp",
        how="left",
        validate="one_to_one",
        indicator=True
    )

    print("Prediction rows:", len(df))

    print(
        "Unmatched timestamps:",
        (df["_merge"] != "both").sum()
    )

    # Calculate power changes for each module
    results = []

    for module in [1, 2]:

        true_col = f"true_P_perovskite_{module}"
        pred_col = f"pred_P_perovskite_{module}"
        power_col = f"P_perovskite_{module}"
        bad_col = f"bad_day_perovskite_{module}"

        required = [
            true_col,
            pred_col,
            power_col,
            bad_col
        ]

        missing = [
            col for col in required
            if col not in df.columns
        ]

        if missing:

            print(
                f"\nPerovskite {module}: "
                f"Missing columns: {missing}"
            )

            continue

        valid = df[
            (df["_merge"] == "both")
            & (df[bad_col] == 0)
            & (df[power_col].notna())
            & (df[true_col].notna())
            & (df[pred_col].notna())
        ].copy()

        valid = valid.sort_values("timestamp")

        time_diff = valid["timestamp"].diff()

        consecutive = (
            time_diff == pd.Timedelta(minutes=10)
        )

        measured_change = valid[true_col].diff()

        predicted_change = valid[pred_col].diff()

        measured_mean = (
            measured_change[consecutive].abs().mean()
        )

        predicted_mean = (
            predicted_change[consecutive].abs().mean()
        )

        if pd.notna(measured_mean) and measured_mean > 0:

            reduction = (
                (measured_mean - predicted_mean)
                / measured_mean
                * 100
            )

        else:

            reduction = float("nan")

        results.append({
            "Module": f"Perovskite {module}",
            "Valid rows": len(valid),
            "Consecutive pairs": int(consecutive.sum()),
            "Measured change (W)": measured_mean,
            "Predicted change (W)": predicted_mean,
            "Reduction (%)": reduction
        })

        print("\n-----------------------------------")
        print(f"PEROVSKITE {module}")
        print("-----------------------------------")

        print("Valid rows:", len(valid))

        print(
            "Consecutive 10-minute pairs:",
            int(consecutive.sum())
        )

        print(
            f"Average absolute measured change: "
            f"{measured_mean:.3f} W"
        )

        print(
            f"Average absolute predicted change: "
            f"{predicted_mean:.3f} W"
        )

        print(
            f"Reduction in predicted variability: "
            f"{reduction:.2f}%"
        )

    # Save comparison
    summary = pd.DataFrame(results)

    OUTPUT_CSV = BASE / "power_change_comparison_both.csv"

    summary.to_csv(OUTPUT_CSV, index=False)

    print("\n===================================")
    print("FINAL COMPARISON")
    print("===================================")

    print(summary.to_string(index=False))

    print("\nSaved results to:", OUTPUT_CSV)

def main():
    parser = argparse.ArgumentParser(
        description="Chapter 7: Power profile analysis"
    )

    parser.add_argument(
        "--analysis",
        choices=[
            "peak-tail",
            "daily-profiles",
            "power-changes",
            "all"
        ],
        default="all",
        help="Select the analysis to execute."
    )

    args = parser.parse_args()

    if args.analysis in ("peak-tail", "all"):

        analyse_peak_tail()

    if args.analysis in ("daily-profiles", "all"):

        plot_daily_profiles()

    if args.analysis in ("power-changes", "all"):

        analyse_power_changes()


if __name__ == "__main__":
    main()