from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

BASE_DIR = Path(
    r"C:\Users\Madhuvanti\DA"
    r"\lstm_run_2026_07_25_193610_150_epo_T_H_TH"
    r"\lstm_results\pce_analysis_output_area_0.7"
)

WINDOW_DAYS_LIST = [30, 45, 60]
PRIMARY_WINDOW = 45
MIN_PAIRS = 15

OUTPUT_DIR = (
    BASE_DIR / "rolling_environmental_correlation_extended"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

ENV_VARS = {
    "temp_K_mean": "Temperature [K]",
    "humidity_mean": "Relative Humidity [%]",
    "temp_humidity_interaction_mean":
        "Temperature-Humidity Interaction",
}

LOSS_TYPES = {
    "total": (
        "total_loss_true_pct",
        "total_loss_pred_pct",
    ),
    "reversible": (
        "reversible_loss_true_pct",
        "reversible_loss_pred_pct",
    ),
    "irreversible": (
        "irreversible_loss_true_pct",
        "irreversible_loss_pred_pct",
    ),
}

def load_data():

    aligned_path = BASE_DIR / "aligned_df.csv"

    if not aligned_path.exists():
        aligned_path = BASE_DIR / "aligned_df_0.7.parquet"

    degradation_path = BASE_DIR / "daily_degradation_0.7.csv"

    if not aligned_path.exists():
        raise FileNotFoundError(
            f"Aligned data file not found: {aligned_path}"
        )

    if not degradation_path.exists():
        raise FileNotFoundError(
            f"Degradation file not found: {degradation_path}"
        )

    if aligned_path.suffix == ".csv":
        aligned = pd.read_csv(aligned_path)
    else:
        aligned = pd.read_parquet(aligned_path)

    degradation = pd.read_csv(degradation_path)

    aligned["date"] = pd.to_datetime(
        aligned["date"], utc=True
    ).dt.normalize()

    degradation["date"] = pd.to_datetime(
        degradation["date"], utc=True
    ).dt.normalize()

    print(f"Aligned rows: {len(aligned)}")
    print(f"Degradation rows: {len(degradation)}")

    return aligned, degradation

#Daily environment average
def calculate_daily_environment(aligned):

    daily_env = (
        aligned
        .groupby("date")
        .agg(
            temp_K_mean=("temp_K", "mean"),
            humidity_mean=("humidity", "mean"),
            temp_humidity_interaction_mean=(
                "temp_humidity_interaction", "mean"
            ),
            irr_mean_env=("Irr", "mean"),
        )
        .reset_index()
    )

    return daily_env

#Merge environmental and degradation data
def merge_data(degradation, daily_env):

    degradation = degradation.copy()

    degradation["total_loss_true_pct"] = (
        degradation["reversible_loss_true_pct"]
        + degradation["irreversible_loss_true_pct"]
    )

    degradation["total_loss_pred_pct"] = (
        degradation["reversible_loss_pred_pct"]
        + degradation["irreversible_loss_pred_pct"]
    )

    data = degradation.merge(
        daily_env,
        on="date",
        how="inner",
        validate="one_to_one",
    )

    data = (
        data
        .sort_values("date")
        .set_index("date")
    )

    if data.empty:
        raise ValueError(
            "No matching dates found."
        )

    if data.index.has_duplicates:
        raise ValueError(
            "Duplicate daily dates found."
        )

    data.to_csv(
        OUTPUT_DIR / "daily_environmental_degradation_data.csv"
    )

    print(f"Merged daily rows: {len(data)}")

    return data

#Rolling Pearson correlations
def calculate_rolling_correlations(data):
    results = []
    end_dates = pd.date_range(
        start=data.index.min(),
        end=data.index.max(),
        freq="D",
    )

    for window_days in WINDOW_DAYS_LIST:

        print(f"Calculating {window_days}-day correlations...")

        for env_col in ENV_VARS:

            for loss_type, (true_col, pred_col) in LOSS_TYPES.items():

                for source, loss_col in [
                    ("measured", true_col),
                    ("lstm", pred_col),
                ]:

                    for end_date in end_dates:

                        start_date = (
                            end_date
                            - pd.Timedelta(days=window_days - 1)
                        )

                        pair = data.loc[
                            (data.index >= start_date)
                            & (data.index <= end_date),
                            [env_col, loss_col],
                        ]

                        pair = (
                            pair
                            .replace(
                                [np.inf, -np.inf],
                                np.nan,
                            )
                            .dropna()
                        )

                        n_pairs = len(pair)
                        correlation = np.nan

                        if (
                            n_pairs >= MIN_PAIRS
                            and pair[env_col].nunique() > 1
                            and pair[loss_col].nunique() > 1
                        ):

                            correlation = pair[
                                env_col
                            ].corr(pair[loss_col])

                        results.append({
                            "window_days": window_days,
                            "window_start": start_date,
                            "window_end": end_date,
                            "environment": env_col,
                            "loss_type": loss_type,
                            "source": source,
                            "n_pairs": n_pairs,
                            "pearson_r": correlation,
                        })

    rolling_df = pd.DataFrame(results)

    rolling_df.to_csv(
        OUTPUT_DIR / "rolling_correlations_all_windows.csv",
        index=False,
    )

    print("Rolling correlations calculated.")

    return rolling_df

#Agreement between rolling curves
def calculate_rolling_curve_agreement(rolling_df):
    results = []
    for window_days in WINDOW_DAYS_LIST:
        for env_col in ENV_VARS:

            for loss_type in LOSS_TYPES:

                subset = rolling_df.loc[
                    (rolling_df["window_days"] == window_days)
                    & (rolling_df["environment"] == env_col)
                    & (rolling_df["loss_type"] == loss_type)
                ]

                comparison = subset.pivot(
                    index="window_end",
                    columns="source",
                    values="pearson_r",
                )

                comparison = comparison[
                    ["measured", "lstm"]
                ].dropna()

                n_valid = len(comparison)

                agreement_r = np.nan
                mean_abs_difference = np.nan
                rmse_difference = np.nan
                mean_bias = np.nan
                sign_agreement = np.nan

                if n_valid > 0:

                    difference = (
                        comparison["lstm"]
                        - comparison["measured"]
                    )

                    mean_abs_difference = (
                        difference.abs().mean()
                    )

                    rmse_difference = np.sqrt(
                        np.mean(difference ** 2)
                    )

                    mean_bias = difference.mean()

                    sign_agreement = (
                        np.sign(comparison["measured"])
                        == np.sign(comparison["lstm"])
                    ).mean()

                    if (
                        n_valid >= 2
                        and comparison["measured"].nunique() > 1
                        and comparison["lstm"].nunique() > 1
                    ):

                        agreement_r = (
                            comparison["measured"].corr(
                                comparison["lstm"]
                            )
                        )

                results.append({
                    "window_days": window_days,
                    "environment": env_col,
                    "loss_type": loss_type,
                    "valid_windows": n_valid,
                    "rolling_curve_pearson_r": agreement_r,
                    "mean_absolute_r_difference":
                        mean_abs_difference,
                    "rmse_r_difference": rmse_difference,
                    "mean_r_bias_lstm_minus_measured":
                        mean_bias,
                    "sign_agreement_fraction": sign_agreement,
                })

    agreement_df = pd.DataFrame(results)

    agreement_df.to_csv(
        OUTPUT_DIR / "rolling_curve_agreement.csv",
        index=False,
    )

    return agreement_df

#Compare window lengths against 45 days
def calculate_window_sensitivity(rolling_df):

    results = []

    for env_col in ENV_VARS:

        for loss_type in LOSS_TYPES:

            for source in ["measured", "lstm"]:

                subset = rolling_df.loc[
                    (rolling_df["environment"] == env_col)
                    & (rolling_df["loss_type"] == loss_type)
                    & (rolling_df["source"] == source)
                ]

                comparison = subset.pivot(
                    index="window_end",
                    columns="window_days",
                    values="pearson_r",
                )

                for alternative_window in [30, 60]:

                    pair = comparison[
                        [PRIMARY_WINDOW, alternative_window]
                    ].dropna()

                    n_valid = len(pair)
                    curve_correlation = np.nan
                    mean_abs_difference = np.nan
                    sign_agreement = np.nan

                    if n_valid > 0:

                        difference = (
                            pair[alternative_window]
                            - pair[PRIMARY_WINDOW]
                        )

                        mean_abs_difference = (
                            difference.abs().mean()
                        )

                        sign_agreement = (
                            np.sign(pair[alternative_window])
                            == np.sign(pair[PRIMARY_WINDOW])
                        ).mean()

                        if (
                            n_valid >= 2
                            and pair[PRIMARY_WINDOW].nunique() > 1
                            and pair[alternative_window].nunique() > 1
                        ):

                            curve_correlation = (
                                pair[PRIMARY_WINDOW].corr(
                                    pair[alternative_window]
                                )
                            )

                    results.append({
                        "environment": env_col,
                        "loss_type": loss_type,
                        "source": source,
                        "reference_window_days": PRIMARY_WINDOW,
                        "alternative_window_days":
                            alternative_window,
                        "valid_matched_windows": n_valid,
                        "curve_pearson_r": curve_correlation,
                        "mean_absolute_r_difference":
                            mean_abs_difference,
                        "sign_agreement_fraction":
                            sign_agreement,
                    })

    sensitivity_df = pd.DataFrame(results)

    sensitivity_df.to_csv(
        OUTPUT_DIR / "window_length_sensitivity.csv",
        index=False,
    )

    return sensitivity_df

#Measured vs LSTM rolling correlations
def plot_measured_vs_lstm(rolling_df):

    plot_count = 0

    for env_col, env_label in ENV_VARS.items():

        for loss_type in LOSS_TYPES:

            subset = rolling_df.loc[
                (rolling_df["window_days"] == PRIMARY_WINDOW)
                & (rolling_df["environment"] == env_col)
                & (rolling_df["loss_type"] == loss_type)
            ]

            fig, ax = plt.subplots(
                figsize=(11, 5)
            )

            for source, label, linestyle in [
                ("measured", "Measured-data-derived", "-"),
                ("lstm", "LSTM-derived", "--"),
            ]:

                curve = subset.loc[
                    subset["source"] == source
                ].sort_values("window_end")

                ax.plot(
                    curve["window_end"],
                    curve["pearson_r"],
                    label=label,
                    linestyle=linestyle,
                    linewidth=2,
                )

            ax.axhline(
                0,
                color="gray",
                linestyle=":",
                linewidth=1,
            )

            ax.set_title(
                f"{PRIMARY_WINDOW}-Day Rolling Pearson Correlation\n"
                f"{env_label} and {loss_type.capitalize()} Loss"
            )

            ax.set_xlabel("Date")
            ax.set_ylabel("Pearson Correlation Coefficient")
            ax.set_ylim(-1.05, 1.05)
            ax.grid(alpha=0.3)
            ax.legend()

            fig.autofmt_xdate()
            fig.tight_layout()

            filename = (
                f"comparison_{env_col}_{loss_type}.png"
            )

            fig.savefig(
                OUTPUT_DIR / filename,
                dpi=300,
                bbox_inches="tight",
            )

            plt.close(fig)
            plot_count += 1

    print(f"Generated {plot_count} primary comparison plots.")

#Comparison of window lengths plot
def plot_window_comparison(rolling_df):

    plot_count = 0

    for env_col, env_label in ENV_VARS.items():

        for loss_type in LOSS_TYPES:

            fig, ax = plt.subplots(
                figsize=(12, 5)
            )

            for window_days in WINDOW_DAYS_LIST:

                subset = rolling_df.loc[
                    (rolling_df["window_days"] == window_days)
                    & (rolling_df["environment"] == env_col)
                    & (rolling_df["loss_type"] == loss_type)
                    & (rolling_df["source"] == "measured")
                ].sort_values("window_end")

                ax.plot(
                    subset["window_end"],
                    subset["pearson_r"],
                    label=f"{window_days}-day",
                    linewidth=1.8,
                )

            ax.axhline(
                0,
                color="gray",
                linestyle=":",
                linewidth=1,
            )

            ax.set_title(
                f"Window-Length Sensitivity\n"
                f"{env_label} and "
                f"Measured-data-derived {loss_type.capitalize()} Loss"
            )

            ax.set_xlabel("Date")
            ax.set_ylabel("Pearson Correlation Coefficient")
            ax.set_ylim(-1.05, 1.05)
            ax.grid(alpha=0.3)
            ax.legend()

            fig.autofmt_xdate()
            fig.tight_layout()

            filename = (
                f"window_comparison_{env_col}_{loss_type}.png"
            )

            fig.savefig(
                OUTPUT_DIR / filename,
                dpi=300,
                bbox_inches="tight",
            )

            plt.close(fig)
            plot_count += 1

    print(f"Generated {plot_count} window comparison plots.")

def print_summary(agreement_df, sensitivity_df):

    print("\nROLLING CURVE AGREEMENT")
    print("=" * 80)

    primary_agreement = agreement_df.loc[
        agreement_df["window_days"] == PRIMARY_WINDOW
    ]

    print(
        primary_agreement.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}",
        )
    )

    print("\nWINDOW-LENGTH SENSITIVITY")
    print("=" * 80)

    print(
        sensitivity_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.3f}",
        )
    )

def main():

    print("\nStarting Extended Rolling Environmental Analysis")
    print("=" * 80)

    aligned, degradation = load_data()

    daily_env = calculate_daily_environment(aligned)

    data = merge_data(
        degradation,
        daily_env,
    )

    print("\nTABLE 9.1 — OVERALL PEARSON CORRELATIONS")
    print("=" * 65)

    for env_col, env_label in ENV_VARS.items():

        print(f"\n{env_label}")

        for loss_type, (true_col, pred_col) in LOSS_TYPES.items():
            measured_r = data[env_col].corr(data[true_col])
            lstm_r = data[env_col].corr(data[pred_col])

            print(
                f"{loss_type:15s} "
                f"Measured: {measured_r:+.3f}  "
                f"LSTM: {lstm_r:+.3f}"
            )


    rolling_df = calculate_rolling_correlations(data)

    agreement_df = calculate_rolling_curve_agreement(
        rolling_df
    )

    sensitivity_df = calculate_window_sensitivity(
        rolling_df
    )

    plot_measured_vs_lstm(rolling_df)

    plot_window_comparison(rolling_df)

    print_summary(
        agreement_df,
        sensitivity_df,
    )

    print("\nAnalysis completed successfully.")
    print(f"Output directory: {OUTPUT_DIR}")

if __name__ == "__main__":
    main()
