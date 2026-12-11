"""
Training Data Relationship Analysis
Analyses:
1. Temperature-power relationships
2. Irradiance-band correlations
3. Partial correlations controlling environmental variables
4. Conditional correlations after power quality filtering
"""

import argparse
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


BASE = Path(__file__).resolve().parent
RUN_DIR = (
    BASE / "lstm_run_2026_07_25_193610_150_epo_T_H_TH"
)

DATA_DIR = RUN_DIR / "training_data"
targets = ["P_perovskite_1", "P_perovskite_2"]


def load_training_data():

    df = pd.read_parquet(
        DATA_DIR / "train_scaled.parquet"
    )

    with open(DATA_DIR / "scalers.pkl", "rb") as f:
        feature_scalers = pickle.load(f)["feature_scalers"]

    with open(DATA_DIR / "p_scalers.pkl", "rb") as f:
        power_scalers = pickle.load(f)

    print("Available columns:")
    print(df.columns.tolist())

    def inverse_column(column, scaler):
        values = df[column].to_numpy(dtype=float)
        result = np.full(len(values), np.nan)
        valid = np.isfinite(values)

        result[valid] = scaler.inverse_transform(
            values[valid].reshape(-1, 1)
        ).ravel()

        return result

    required = ["temp_K", "humidity", "Irr",
                "P_perovskite_1", "P_perovskite_2"]

    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    data = pd.DataFrame(index=df.index)

    data["temperature_C"] = (
        inverse_column("temp_K", feature_scalers["temp_K"])
        - 273.15
    )

    data["humidity"] = inverse_column(
        "humidity", feature_scalers["humidity"]
    )

    data["irradiance"] = inverse_column(
        "Irr", feature_scalers["Irr"]
    )

    for target in ["P_perovskite_1", "P_perovskite_2"]:
        data[target] = inverse_column(
            target, power_scalers[target]
        )

    return data


def analyse_training_relationships(data):

    OUT_DIR = (
        RUN_DIR / "lstm_results"
        / "training_relationships"
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    data = data.copy()

    print("\nPhysical data ranges:")
    print(data.describe().to_string())

    # Use daytime observations with valid measurements.
    data = data[
        (data["irradiance"] > 50)
        & data["temperature_C"].notna()
        & data["humidity"].notna()
    ].copy()

    def partial_corr(frame, target, controls):
        subset = frame[
            ["temperature_C", target] + controls
        ].dropna()

        if len(subset) < 10:
            return np.nan

        X = np.column_stack([
            np.ones(len(subset)),
            subset[controls].to_numpy(dtype=float)
        ])

        temperature = subset["temperature_C"].to_numpy()
        power = subset[target].to_numpy()

        temp_residual = temperature - X @ np.linalg.lstsq(
            X, temperature, rcond=None
        )[0]

        power_residual = power - X @ np.linalg.lstsq(
            X, power, rcond=None
        )[0]

        if np.std(temp_residual) == 0 or np.std(power_residual) == 0:
            return np.nan

        return np.corrcoef(
            temp_residual, power_residual
        )[0, 1]

    rows = []

    for target in ["P_perovskite_1", "P_perovskite_2"]:
        subset = data[
            ["temperature_C", "humidity", "irradiance", target]
        ].dropna()

        correlations = {
            "target": target,
            "n": len(subset),
            "corr_temperature_power": subset[
                "temperature_C"
            ].corr(subset[target]),
            "corr_irradiance_power": subset[
                "irradiance"
            ].corr(subset[target]),
            "corr_temperature_irradiance": subset[
                "temperature_C"
            ].corr(subset["irradiance"]),
            "partial_corr_control_irradiance": partial_corr(
                subset, target, ["irradiance"]
            ),
            "partial_corr_control_irradiance_humidity": partial_corr(
                subset, target, ["irradiance", "humidity"]
            )
        }

        rows.append(correlations)

        # Temperature-power relationship within irradiance bands.
        bands = [(50, 200), (200, 400),
                 (400, 600), (600, 800), (800, np.inf)]

        band_rows = []

        fig, ax = plt.subplots(figsize=(8, 5))

        for lower, upper in bands:
            band = subset[
                (subset["irradiance"] >= lower)
                & (subset["irradiance"] < upper)
            ]

            if len(band) < 20:
                continue

            correlation = band["temperature_C"].corr(
                band[target]
            )

            band_rows.append({
                "irradiance_lower": lower,
                "irradiance_upper": upper,
                "n": len(band),
                "temperature_power_correlation": correlation
            })

            ax.scatter(
                band["temperature_C"],
                band[target],
                s=4,
                alpha=0.12,
                label=f"{lower}-{upper} W/m²"
            )

        ax.set_xlabel("Ambient temperature (°C)")
        ax.set_ylabel("Measured power (W)")
        ax.set_title(f"Temperature and power: {target}")
        ax.legend(markerscale=3)
        fig.tight_layout()

        fig.savefig(
            OUT_DIR / f"{target}_temperature_power.png",
            dpi=300
        )
        plt.close(fig)

        pd.DataFrame(band_rows).to_csv(
            OUT_DIR / f"{target}_irradiance_band_correlations.csv",
            index=False
        )

    summary = pd.DataFrame(rows)

    summary.to_csv(
        OUT_DIR / "training_correlations.csv",
        index=False
    )

    print("\nTRAINING DATA CORRELATIONS")
    print(summary.to_string(index=False))
    print("\nSaved to:", OUT_DIR)

def analyse_filtered_correlations(data):

    OUT_DIR = (
        RUN_DIR / "lstm_results"
        / "chapter9_filtered_correlations"
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)

    data = data.copy()

    def partial_correlation(frame, target):
        columns = [
            "temperature_C", "irradiance",
            "humidity", target
        ]
        sub = frame[columns].dropna()

        if len(sub) < 20:
            return np.nan

        controls = np.column_stack([
            np.ones(len(sub)),
            sub["irradiance"].to_numpy(),
            sub["humidity"].to_numpy()
        ])

        t = sub["temperature_C"].to_numpy()
        p = sub[target].to_numpy()

        t_res = t - controls @ np.linalg.lstsq(
            controls, t, rcond=None
        )[0]

        p_res = p - controls @ np.linalg.lstsq(
            controls, p, rcond=None
        )[0]

        if np.std(t_res) == 0 or np.std(p_res) == 0:
            return np.nan

        return float(np.corrcoef(t_res, p_res)[0, 1])

    results = []
    quality = []

    for target in targets:

        valid = data[
            ["temperature_C", "irradiance",
             "humidity", target]
        ].dropna()

        daytime = valid[valid["irradiance"] > 50]

        # Count questionable observations before filtering.
        quality.append({
            "target": target,
            "n_valid": len(valid),
            "n_daytime": len(daytime),
            "n_nonpositive_daytime": int(
                (daytime[target] <= 0).sum()
            ),
            "fraction_nonpositive_daytime": float(
                (daytime[target] <= 0).mean()
            ),
            "n_nonpositive_high_irradiance": int(
                (
                    (daytime["irradiance"] > 200)
                    & (daytime[target] <= 0)
                ).sum()
            )
        })

        scenarios = {
            "original_daytime": daytime,

            "positive_power": daytime[
                daytime[target] > 0
            ],

            "high_irradiance_positive_power": daytime[
                (daytime["irradiance"] > 200)
                & (daytime[target] > 0)
            ]
        }

        for name, subset in scenarios.items():

            results.append({
                "target": target,
                "scenario": name,
                "n": len(subset),
                "temperature_power_r": (
                    subset["temperature_C"].corr(
                        subset[target]
                    )
                ),
                "temperature_irradiance_r": (
                    subset["temperature_C"].corr(
                        subset["irradiance"]
                    )
                ),
                "partial_r_control_irradiance_humidity": (
                    partial_correlation(subset, target)
                )
            })

    results_df = pd.DataFrame(results)
    quality_df = pd.DataFrame(quality)

    results_df.to_csv(
        OUT_DIR / "filtered_correlations.csv",
        index=False
    )

    quality_df.to_csv(
        OUT_DIR / "power_quality_counts.csv",
        index=False
    )

    print("\nPOWER QUALITY COUNTS")
    print(quality_df.to_string(index=False))

    print("\nFILTERED CORRELATIONS")
    print(results_df.to_string(index=False))

    print("\nResults saved to:", OUT_DIR)


def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--analysis",
        choices=[
            "relationships",
            "filtered",
            "all",
        ],
        default="all",
    )

    args = parser.parse_args()

    data = load_training_data()

    if args.analysis in ("relationships", "all"):
        with plt.rc_context():
            analyse_training_relationships(data)

    if args.analysis in ("filtered", "all"):
        analyse_filtered_correlations(data)


if __name__ == "__main__":
    main()
