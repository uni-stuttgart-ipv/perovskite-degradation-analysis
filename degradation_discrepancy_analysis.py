"""
Degradation Discrepancy Analysis
"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

BASE = Path(__file__).resolve().parent
RUN = BASE / "lstm_run_2026_07_25_193610_150_epo_T_H_TH"
OUTPUT = RUN / "lstm_results" / "pce_analysis_output_area_0.7"
ALIGNED = OUTPUT / "aligned_df_0.7.parquet"
DAILY = OUTPUT / "daily_degradation_0.7.csv"
TEST = RUN / "training_data" / "test_scaled.parquet"

PANEL_AREA = 0.7




# ANALYSE_DAILY_SMOOTHNESS

def analyse_daily_smoothness():
    """Generate daily power profiles and smoothness statistics."""

    with plt.rc_context():


        PLOT_DIR = BASE / "daily_power_with_reference"
        PLOT_DIR.mkdir(parents=True, exist_ok=True)


        # Load data
        df = pd.read_parquet(ALIGNED)
        test = pd.read_parquet(TEST)
        df.index = pd.to_datetime(df.index, utc=True)
        test.index = pd.to_datetime(test.index, utc=True)
        # Keep test period only
        df = df.loc[df.index.isin(test.index)].copy()

        #Apply filtering
        validity = test[
            ["bad_day_perovskite_1", "P_perovskite_1"]
        ].reindex(df.index)

        df = df[
            (validity["bad_day_perovskite_1"] == 0)
            & validity["P_perovskite_1"].notna()
        ].copy()

        required = [
            "true_P_perovskite_1",
            "pred_P_perovskite_1",
            "eta_ref_true",
            "Irr"
        ]

        df = df.dropna(subset=required)
        #Exclude suspicious zero readings
        df = df[
            ~(
                (df["Irr"] >= 100)
                & (df["true_P_perovskite_1"] == 0)
            )
        ].copy()

        #Calculate reference power

        df["reference_power_W"] = (
            df["eta_ref_true"] / 100.0
            * df["Irr"]
            * PANEL_AREA
        )

        df["date"] = df.index.date

        #Plot
        plt.rcParams.update({
            "font.family": "serif",
            "font.size": 13,
            "font.weight": "bold",
            "axes.titlesize": 16,
            "axes.titleweight": "bold",
            "axes.labelsize": 15,
            "axes.labelweight": "bold",
            "xtick.labelsize": 13,
            "ytick.labelsize": 13,
            "legend.fontsize": 12,
            "axes.linewidth": 1.2,
            "savefig.dpi": 300
        })

        stats = []
        saved_count = 0

        for date, day in df.groupby("date"):
            day = day.sort_index()
            if len(day) < 6:
                continue
            measured = day["true_P_perovskite_1"]
            predicted = day["pred_P_perovskite_1"]
            reference = day["reference_power_W"]
            fig, ax = plt.subplots(figsize=(10, 4.8))

            # Measured power - thick blue curve
            ax.plot(
                day.index,
                measured,
                label="Measured power",
                color="#1F77B4",
                linewidth=2.5
            )

            # LSTM predicted power - thick red curve
            ax.plot(
                day.index,
                predicted,
                label="LSTM predicted power",
                color="#D62728",
                linewidth=2.5
            )

            # Reference power - thick dashed green curve
            ax.plot(
                day.index,
                reference,
                label="Reference power",
                color="#2CA02C",
                linestyle="--",
                linewidth=2.7
            )

            ax.set_title(
                f"Perovskite 1 - {date}",
                fontsize=16,
                fontweight="bold",
                pad=15
            )

            ax.set_xlabel(
                "Time (UTC)",
                fontsize=15,
                fontweight="bold",
                labelpad=10
            )

            ax.set_ylabel(
                "Power (W)",
                fontsize=15,
                fontweight="bold",
                labelpad=10
            )

            # Format time axis
            ax.xaxis.set_major_formatter(
                mdates.DateFormatter("%H:%M", tz=mdates.UTC)
            )

            ax.xaxis.set_major_locator(
                mdates.HourLocator(interval=2, tz=mdates.UTC)
            )

            # Bold all X and Y tick values
            for tick in ax.get_xticklabels():
                tick.set_fontweight("bold")
                tick.set_fontsize(13)

            for tick in ax.get_yticklabels():
                tick.set_fontweight("bold")
                tick.set_fontsize(13)

            ax.legend(
                loc="upper center",
                bbox_to_anchor=(0.5, 1.0),
                ncol=3,
                frameon=False,
                prop={
                    "family": "serif",
                    "size": 12,
                    "weight": "bold"
                }
            )

            ax.grid(
                axis="both",
                linestyle="--",
                color="#D9D9D9",
                alpha=0.5,
                linewidth=0.8
            )

            ax.set_axisbelow(True)

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)

            ax.spines["left"].set_linewidth(1.2)
            ax.spines["bottom"].set_linewidth(1.2)

            ax.tick_params(
                axis="both",
                width=1.2,
                length=5
            )

            plt.tight_layout()

            image_path = PLOT_DIR / f"{date}.png"
            fig.savefig(
                image_path,
                dpi=300,
                bbox_inches="tight"
            )
            plt.close(fig)

            saved_count += 1
            print(f"Saved: {image_path.name}")


            #Calculate smoothness statistics
            intervals = day.index.to_series().diff().dt.total_seconds()
            consecutive = intervals.eq(600)
            measured_changes = measured.diff()[consecutive]
            predicted_changes = predicted.diff()[consecutive]
            if len(measured_changes) > 0:
                stats.append({
                    "date": date,
                    "n_changes": len(measured_changes),
                    "mean_abs_change_measured_W":
                        measured_changes.abs().mean(),
                    "mean_abs_change_predicted_W":
                        predicted_changes.abs().mean(),
                    "mean_abs_change_difference_W":
                        measured_changes.abs().mean()
                        - predicted_changes.abs().mean()
                })
        stats_df = pd.DataFrame(stats)
        stats_path = BASE / "daily_smoothness_comparison.csv"
        stats_df.to_csv(stats_path, index=False)
        print("\n----------------------------------")
        print("All daily plots generated")
        print("----------------------------------")
        print("Number of plots saved:", saved_count)
        print("Plot folder:", PLOT_DIR)
        print("Smoothness statistics:", stats_path)

        if not stats_df.empty:

            print("\nAverage daily absolute 10-minute power change:")
            print(
                "Measured:",
                round(
                    stats_df["mean_abs_change_measured_W"].mean(),
                    3
                ),
                "W"
            )
            print(
                "Predicted:",
                round(
                    stats_df["mean_abs_change_predicted_W"].mean(),
                    3
                ),
                "W"
            )


#Analyse smoothing

def analyse_peak_preserving_smoothing():
    """Evaluate the effect of peak-preserving smoothing."""

    with plt.rc_context():
        WINDOW = 3
        START = "2025-10-29"
        END = "2025-12-31"

        df = pd.read_parquet(ALIGNED)
        df.index = pd.to_datetime(df.index, utc=True)
        df = df.sort_index()
        df = df.loc[START:END].copy()
        original = pd.read_csv(DAILY)
        original["date"] = pd.to_datetime(original["date"]).dt.date
        original = original.set_index("date")

        records = []
        examples = []

        #Degradation Calculation
        def calculate_loss(pce, reference, weights):
            pce = np.asarray(pce, dtype=float)
            reference = np.asarray(reference, dtype=float)
            weights = np.asarray(weights, dtype=float)

            delta = (reference - pce) / reference

            scale = np.clip(
                1 + np.min(delta), 1, 1.2
            )

            e_ref = np.sum(reference * weights)
            e_meas = np.sum(pce * weights)
            e_adj = e_meas * scale

            return {
                "total": 100 * (e_ref - e_meas) / e_ref,
                "reversible": 100 * max(
                    0, (e_ref - e_adj) / e_ref
                ),
                "irreversible": 100 * max(
                    0, (e_adj - e_meas) / e_ref
                ),
                "energy": e_meas,
                "scale": scale
            }

        for date, group in df.groupby(df.index.date):
            if date not in original.index:
                continue
            day = group.copy().sort_index()

            required = [
                "Irr", "dt_hours",
                "pce_true", "pce_pred",
                "eta_ref_true", "eta_ref_pred",
                "true_P_perovskite_1",
                "pred_P_perovskite_1"
            ]

            day = day.dropna(subset=required)
            day = day[
                (day["Irr"] >= 300)
                & (day["eta_ref_true"] > 0)
                & (day["eta_ref_pred"] > 0)
                & (day["pce_true"] <= day["eta_ref_true"])
                & (day["pce_pred"] <= day["eta_ref_pred"])
            ].copy()

            if len(day) < 5:
                continue

            measured_power = day["true_P_perovskite_1"].copy()
            predicted_power = day["pred_P_perovskite_1"].copy()

            # Smooth separately across continuous
            # 10-minute measurement segments.
            gaps = (
                day.index.to_series()
                .diff()
                .dt.total_seconds()
                .ne(600)
            )
            segments = gaps.cumsum()
            smoothed_power = measured_power.groupby(
                segments
            ).transform(
                lambda s: s.rolling(
                    WINDOW,
                    center=True,
                    min_periods=1
                ).mean()
            )
            #Preserving daily peak
            peak_time = measured_power.idxmax()
            measured_peak = measured_power.max()
            peak_preserved_power = smoothed_power.copy()

            # Restore the original peak at its timestamp.
            peak_preserved_power.loc[peak_time] = measured_peak
            peak_preserved_power = peak_preserved_power.clip(
                upper=measured_peak
            )
            peak_difference = abs(
                peak_preserved_power.max() - measured_peak
            )

            # Convert to PCE
            def power_to_pce(power):
                return (
                    100 * power /
                    (day["Irr"] * PANEL_AREA)
                )
            peak_pce = power_to_pce(
                peak_preserved_power
            )

            # No reference clipping: record violations.

            above_ref = int(
                (peak_pce > day["eta_ref_true"]).sum()
            )

            #Calculate Losses
            weights = (
                day["Irr"] * day["dt_hours"] / 100
            )

            measured = calculate_loss(
                day["pce_true"],
                day["eta_ref_true"],
                weights
            )

            predicted = calculate_loss(
                day["pce_pred"],
                day["eta_ref_pred"],
                weights
            )

            peak_smoothed = calculate_loss(
                peak_pce,
                day["eta_ref_true"],
                weights
            )

            #store results
            record = {
                "date": date,
                "n_points": len(day),
                "peak_difference_W": peak_difference,
                "above_reference_count": above_ref,
                "measured_peak_W": measured_peak,
                "peak_smoothed_peak_W": peak_preserved_power.max(),
            }
            for name, values in [
                ("measured", measured),
                ("predicted", predicted),
                ("peak_smoothed", peak_smoothed)
            ]:
                for key, value in values.items():
                    record[f"{name}_{key}"] = value

            for component in [
                "reversible",
                "irreversible",
                "total"
            ]:

                record[f"peak_effect_{component}_pp"] = (
                    peak_smoothed[component]
                    - measured[component]
                )

                record[f"lstm_effect_{component}_pp"] = (
                    predicted[component]
                    - measured[component]
                )

            record["energy_difference_pct"] = (
                100 * (
                    peak_smoothed["energy"]
                    - measured["energy"]
                ) / measured["energy"]
                if measured["energy"] != 0 else np.nan
            )

            records.append(record)

            if len(examples) < 4:

                reference_power = (
                    day["eta_ref_true"]
                    * day["Irr"]
                    * PANEL_AREA / 100
                )

                examples.append({
                    "date": date,
                    "time": day.index,
                    "measured": measured_power.copy(),
                    "peak_smoothed": peak_preserved_power.copy(),
                    "predicted": predicted_power.copy(),
                    "reference": reference_power.copy()
                })


        #csv save
        if not records:
            raise RuntimeError("No matching test days found.")

        result = pd.DataFrame(records).sort_values("date")

        result.to_csv(
            BASE / "peak_preserving_smoothing_results.csv",
            index=False
        )
        print("\nNUMBER OF DAYS:", len(result))
        print(
            "Maximum peak difference (W):",
            result["peak_difference_W"].max()
        )
        print(
            "Values above reference:",
            result["above_reference_count"].sum()
        )
        print("\nBASELINE VERIFICATION")

        for component in ["reversible", "irreversible"]:

            baseline = result.set_index("date")[
                f"measured_{component}"
            ]

            original_values = original.loc[
                baseline.index,
                f"{component}_loss_true_pct"
            ]
            print(
                component,
                "maximum difference (pp):",
                (baseline - original_values).abs().max()
            )

        #Statistical Comparison
        print("\nPEAK-PRESERVING SMOOTHING RESULTS")
        for component in [
            "reversible",
            "irreversible",
            "total"
        ]:
            peak_effect = result[
                f"peak_effect_{component}_pp"
            ]

            lstm_effect = result[
                f"lstm_effect_{component}_pp"
            ]

            print(f"\n{component.upper()}")

            print(
                "Mean signed peak-smoothing effect:",
                round(peak_effect.mean(), 3), "pp"
            )

            print(
                "Mean absolute peak-smoothing effect:",
                round(peak_effect.abs().mean(), 3), "pp"
            )

            print(
                "Mean absolute LSTM discrepancy:",
                round(lstm_effect.abs().mean(), 3), "pp"
            )

            print(
                "Correlation with LSTM discrepancy:",
                round(peak_effect.corr(lstm_effect), 3)
            )

        print("\nENERGY CHANGE")

        print(
            "Mean signed energy change (%):",
            round(result["energy_difference_pct"].mean(), 3)
        )

        print(
            "Mean absolute energy change (%):",
            round(result["energy_difference_pct"].abs().mean(), 3)
        )
#plot
        fig, axes = plt.subplots(
            2, 1, figsize=(12, 8), sharex=True
        )
        for ax, component in zip(
            axes,
            ["reversible", "irreversible"]
        ):
            ax.plot(
                result["date"],
                result[f"peak_effect_{component}_pp"],
                marker="o",
                label="Peak-preserved smoothing - measured"
            )
            ax.plot(
                result["date"],
                result[f"lstm_effect_{component}_pp"],
                marker="s",
                label="LSTM - measured"
            )
            ax.axhline(0, color="gray", linewidth=0.8)

            ax.set_ylabel(
                f"{component.title()} difference (pp)"
            )
            ax.grid(alpha=0.3)
            ax.legend(fontsize=9)
        axes[-1].tick_params(axis="x", rotation=45)
        fig.tight_layout()
        fig.savefig(
            BASE / "peak_preserving_smoothing_comparison.png",
            dpi=180
        )
        plt.close(fig)

        #Daily power plots
        for example in examples:
            fig, ax = plt.subplots(figsize=(12, 5))

            for key, label in [
                ("measured", "Measured"),
                ("peak_smoothed", "Peak-preserved smoothed"),
                ("predicted", "LSTM"),
                ("reference", "Reference")
            ]:

                ax.plot(
                    example["time"],
                    example[key],
                    label=label
                )

            ax.set_title(str(example["date"]))
            ax.set_ylabel("Power (W)")
            ax.grid(alpha=0.3)
            ax.legend()

            fig.autofmt_xdate()
            fig.tight_layout()

            fig.savefig(
                BASE / f"peak_smoothing_{example['date']}.png",
                dpi=150
            )

            plt.close(fig)

        print("\nExperiment completed.")
        print("Results saved to:", BASE)



# Degradation Configuration
def analyse_degradation_contributions():
    """Separate energy and adjustment-factor contributions."""

    with plt.rc_context():
        RESULTS_DIR = OUTPUT
        OUTPUT_DIR = RESULTS_DIR / "all_test_days_analysis"
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        START_DATE = "2025-10-29"
        END_DATE = "2025-12-31"

        daily = pd.read_csv(
            RESULTS_DIR / "daily_degradation_0.7.csv"
        )

        daily["date"] = pd.to_datetime(
            daily["date"], utc=True
        )
        required = [
            "e_meas_true",
            "e_meas_pred",
            "e_ref_true",
            "e_ref_pred",
            "scale_true",
            "scale_pred",
            "reversible_loss_true_pct",
            "reversible_loss_pred_pct",
            "irreversible_loss_true_pct",
            "irreversible_loss_pred_pct",
            "total_loss_true_pct",
            "total_loss_pred_pct",
        ]

        missing = [
            c for c in required if c not in daily.columns
        ]

        if missing:
            raise ValueError(
                f"Missing columns: {missing}"
            )

        for c in required:
            daily[c] = pd.to_numeric(
                daily[c], errors="coerce"
            )

        test = daily[
            (daily["date"] >= pd.Timestamp(
                START_DATE, tz="UTC"
            ))
            & (daily["date"] <= pd.Timestamp(
                END_DATE, tz="UTC"
            ))
        ].dropna(subset=required).copy()

        # Require common reference energy for the
        # controlled energy/factor comparison.

        same_reference = np.isclose(
            test["e_ref_true"],
            test["e_ref_pred"],
            rtol=1e-8,
            atol=1e-8
        )
        test = test[
            same_reference
            & (test["e_ref_true"] > 0)
            & (test["e_meas_true"] > 0)
            & (test["e_meas_pred"] > 0)
        ].copy()

        test = test.sort_values("date")

        if test.empty:
            raise ValueError(
                "No valid test days found."
            )

        print("\nVALID TEST DAYS:", len(test))


        def calculate_losses(E, scale, E_ref):

            total = 100 * (E_ref - E) / E_ref

            reversible = 100 * (
                E_ref - scale * E
            ) / E_ref

            irreversible = 100 * (
                (scale - 1) * E
            ) / E_ref

            return np.column_stack([
                reversible,
                irreversible,
                total
            ])


        E_true = test["e_meas_true"].to_numpy()
        E_pred = test["e_meas_pred"].to_numpy()

        s_true = test["scale_true"].to_numpy()
        s_pred = test["scale_pred"].to_numpy()

        E_ref = test["e_ref_true"].to_numpy()

        # Four controlled scenarios

        measured = calculate_losses(
            E_true, s_true, E_ref
        )

        energy_only = calculate_losses(
            E_pred, s_true, E_ref
        )

        factor_only = calculate_losses(
            E_true, s_pred, E_ref
        )

        full_lstm = calculate_losses(
            E_pred, s_pred, E_ref
        )

        components = [
            "reversible",
            "irreversible",
            "total"
        ]
        for i, component in enumerate(components):

            saved_true = test[
                f"{component}_loss_true_pct"
            ].to_numpy()

            saved_pred = test[
                f"{component}_loss_pred_pct"
            ].to_numpy()

            if not np.allclose(
                measured[:, i],
                saved_true,
                atol=1e-5
            ):
                raise ValueError(
                    f"Measured validation failed: {component}"
                )

            if not np.allclose(
                full_lstm[:, i],
                saved_pred,
                atol=1e-5
            ):
                raise ValueError(
                    f"LSTM validation failed: {component}"
                )

        print("Validation successful for all days.")


        #Separating energy and daily contribution
        energy_effect = 0.5 * (
            (measured - energy_only)
            + (factor_only - full_lstm)
        )
        factor_effect = 0.5 * (
            (measured - factor_only)
            + (energy_only - full_lstm)
        )
        discrepancy =  measured - full_lstm

        if not np.allclose(
            energy_effect + factor_effect,
            discrepancy,
            atol=1e-8
        ):
            raise ValueError(
                "Contribution decomposition failed."
            )

        results = pd.DataFrame({
            "date": test["date"].dt.strftime(
                "%Y-%m-%d"
            ).to_numpy(),

            "energy_true": E_true,
            "energy_pred": E_pred,

            "energy_error_pct": (
                100 * (E_pred / E_true - 1)
            ),

            "scale_true": s_true,
            "scale_pred": s_pred,

            "scale_difference": s_pred - s_true,
        })

        for i, component in enumerate(components):

            results[
                f"{component}_difference_pp"
            ] = discrepancy[:, i]

            results[
                f"{component}_energy_effect_pp"
            ] = energy_effect[:, i]

            results[
                f"{component}_factor_effect_pp"
            ] = factor_effect[:, i]

        #Identifying dominant component
        energy_abs = np.abs(
            results["reversible_energy_effect_pp"]
        )
        factor_abs = np.abs(
            results["reversible_factor_effect_pp"]
        )
        results["dominant_factor"] = np.where(
            np.isclose(
                energy_abs, factor_abs,
                atol=1e-6
            ),
            "Equal",
            np.where(
                energy_abs > factor_abs,
                "Energy",
                "Adjustment factor"
            )
        )

        rev_energy = results[
            "reversible_energy_effect_pp"
        ]

        rev_factor = results[
            "reversible_factor_effect_pp"
        ]

        # Opposite signs = cancellation
        # Same signs = reinforcement

        results["interaction_pattern"] = np.where(
            (rev_energy * rev_factor) < 0,
            "Cancellation",
            np.where(
                (rev_energy * rev_factor) > 0,
                "Reinforcement",
                "Neutral"
            )
        )

        # How much the contributions cancel in absolute percentage points.
        results["cancellation_magnitude_pp"] = (
            np.abs(rev_energy)
            + np.abs(rev_factor)
            - np.abs(
                results["reversible_difference_pp"]
            )
        )

        #Adjustment clipping
        results["measured_scale_clipped"] = (
            np.isclose(
                results["scale_true"],
                1.2,
                atol=1e-6
            )
        )
        results["lstm_scale_clipped"] = (
            np.isclose(
                results["scale_pred"],
                1.2,
                atol=1e-6
            )
        )

        results["either_scale_clipped"] = (
            results["measured_scale_clipped"]
            | results["lstm_scale_clipped"]
        )

        print("\n" + "=" * 60)
        print("ALL TEST DAYS SUMMARY")
        print("=" * 60)
        print("\nREPRESENTATIVE DAYS VERIFICATION")

        selected_dates = [
            "2025-10-29",
            "2025-12-02",
            "2025-12-08"
        ]

        columns = [
            "date",
            "energy_error_pct",
            "scale_true",
            "scale_pred",
            "reversible_energy_effect_pp",
            "reversible_factor_effect_pp",
            "reversible_difference_pp"
        ]

        selected = results[
            results["date"].isin(selected_dates)
        ]

        print(
            selected[columns].to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}"
            )
        )

        print("\nNumber of days:", len(results))
        print(
            "Days with lower predicted adjustment factor:",
            (results["scale_difference"] < 0).sum()
        )

        print("\nDOMINANT CONTRIBUTOR - REVERSIBLE LOSS")
        print(
            results["dominant_factor"].value_counts()
        )

        print("\nINTERACTION PATTERN")
        print(
            results["interaction_pattern"].value_counts()
        )

        print("\nADJUSTMENT FACTOR CLIPPING")
        print(
            "Measured clipped:",
            results["measured_scale_clipped"].sum()
        )

        print(
            "LSTM clipped:",
            results["lstm_scale_clipped"].sum()
        )

        print(
            "Either clipped:",
            results["either_scale_clipped"].sum()
        )

        print("\nMEAN ABSOLUTE EFFECTS")
        for component in components:
            print(f"\n{component.upper()}")

            print(
                "Mean absolute discrepancy:",
                round(
                    results[
                        f"{component}_difference_pp"
                    ].abs().mean(),
                    4
                ),
                "pp"
            )
            print(
                "Mean absolute energy effect:",
                round(
                    results[
                        f"{component}_energy_effect_pp"
                    ].abs().mean(),
                    4
                ),
                "pp"
            )

            print(
                "Mean absolute factor effect:",
                round(
                    results[
                        f"{component}_factor_effect_pp"
                    ].abs().mean(),
                    4
                ),
                "pp"
            )


        #Graph:Daily contribution
        fig, ax = plt.subplots(
            figsize=(14, 6)
        )
        x = np.arange(len(results))
        ax.bar(
            x,
            results["reversible_energy_effect_pp"],
            label="Energy contribution"
        )
        ax.bar(
            x,
            results["reversible_factor_effect_pp"],
            bottom=results[
                "reversible_energy_effect_pp"
            ],
            label="Adjustment-factor contribution",
            alpha=0.75
        )
        ax.plot(
            x,
            results["reversible_difference_pp"],
            "k.",
            label="Actual discrepancy",
            markersize=5
        )

        ax.axhline(
            0, color="gray", linewidth=0.8
        )

        ax.set_xlabel("Test day")
        ax.set_ylabel("Percentage points")

        ax.set_title(
            "Daily contributions to reversible-loss discrepancy"
        )

        ax.legend()
        ax.grid(axis="y", alpha=0.25)

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / "daily_reversible_contributions.png",
            dpi=200
        )

        plt.close(fig)

        counts = results[
            "dominant_factor"
        ].value_counts()

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )
        bars = ax.bar(
            counts.index,
            counts.values
        )

        ax.bar_label(bars)

        ax.set_ylabel("Number of days")

        ax.set_title(
            "Dominant contributor to reversible mismatch"
        )

        ax.grid(axis="y", alpha=0.25)

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / "dominant_contributor_counts.png",
            dpi=200
        )

        plt.close(fig)

        fig, ax = plt.subplots(
            figsize=(9, 6)
        )

        scatter = ax.scatter(
            results["energy_error_pct"],
            results["scale_difference"],
            c=results[
                "reversible_difference_pp"
            ],
            cmap="coolwarm",
            s=65,
            edgecolors="black",
            linewidths=0.4
        )

        plt.colorbar(
            scatter,
            ax=ax,
            label="Reversible discrepancy (pp)"
        )

        ax.axhline(
            0, color="gray", linewidth=0.8
        )

        ax.axvline(
            0, color="gray", linewidth=0.8
        )

        ax.set_xlabel(
            "Daily energy prediction error (%)"
        )

        ax.set_ylabel(
            "Adjustment-factor difference (LSTM - measured)"
        )

        ax.set_title(
            "Energy and adjustment-factor errors"
        )

        ax.grid(alpha=0.25)

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / "energy_vs_scale_difference.png",
            dpi=200
        )

        plt.close(fig)
        labels = [
            "Reversible",
            "Irreversible",
            "Total"
        ]
        mean_energy = [
            results[
                f"{c}_energy_effect_pp"
            ].abs().mean()
            for c in components
        ]
        mean_factor = [
            results[
                f"{c}_factor_effect_pp"
            ].abs().mean()
            for c in components
        ]
        x = np.arange(len(labels))
        width = 0.36

        fig, ax = plt.subplots(
            figsize=(9, 5.5)
        )
        ax.bar(
            x - width / 2,
            mean_energy,
            width,
            label="Energy contribution"
        )

        ax.bar(
            x + width / 2,
            mean_factor,
            width,
            label="Adjustment-factor contribution"
        )

        ax.set_xticks(x)
        ax.set_xticklabels(labels)

        ax.set_ylabel(
            "Mean absolute contribution (pp)"
        )

        ax.set_title(
            "Average contribution magnitudes across test days"
        )

        ax.legend()
        ax.grid(axis="y", alpha=0.25)

        plt.tight_layout()

        plt.savefig(
            OUTPUT_DIR / "mean_contribution_magnitudes.png",
            dpi=200
        )

        plt.close(fig)

        results.to_csv(
            OUTPUT_DIR / "all_test_days_results.csv",
            index=False
        )

        summary = pd.DataFrame({
            "metric": [
                "Number of valid days",
                "Energy dominant days",
                "Adjustment-factor dominant days",
                "Equal contribution days",
                "Cancellation days",
                "Reinforcement days",
                "Measured factor clipped days",
                "LSTM factor clipped days",
                "Either factor clipped days",
                "Mean absolute reversible discrepancy (pp)",
                "Mean absolute irreversible discrepancy (pp)",
                "Mean absolute total discrepancy (pp)",
            ],

            "value": [
                len(results),

                (results["dominant_factor"] == "Energy").sum(),

                (
                    results["dominant_factor"]
                    == "Adjustment factor"
                ).sum(),

                (results["dominant_factor"] == "Equal").sum(),

                (
                    results["interaction_pattern"]
                    == "Cancellation"
                ).sum(),

                (
                    results["interaction_pattern"]
                    == "Reinforcement"
                ).sum(),

                results["measured_scale_clipped"].sum(),

                results["lstm_scale_clipped"].sum(),

                results["either_scale_clipped"].sum(),

                results[
                    "reversible_difference_pp"
                ].abs().mean(),

                results[
                    "irreversible_difference_pp"
                ].abs().mean(),

                results[
                    "total_difference_pp"
                ].abs().mean(),
            ]
        })

        summary.to_csv(
            OUTPUT_DIR / "analysis_summary.csv",
            index=False
        )

        print("\n" + "=" * 60)
        print("SAVED OUTPUTS")
        print("=" * 60)

        print("\nFolder:", OUTPUT_DIR)

        print("\nCSV files:")
        print("all_test_days_results.csv")
        print("analysis_summary.csv")

        print("\nGraphs:")
        print("daily_reversible_contributions.png")
        print("dominant_contributor_counts.png")
        print("energy_vs_scale_difference.png")
        print("mean_contribution_magnitudes.png")

        print("\nAnalysis complete.")

        selected_dates = [
            "2025-10-29",
            "2025-12-02",
            "2025-12-08"
        ]

        selected = results[
            results["date"].isin(selected_dates)
        ].copy()

        selected = selected.set_index("date").loc[
            selected_dates
        ].reset_index()

        labels = [
            "29 Oct 2025",
            "2 Dec 2025",
            "8 Dec 2025"
        ]

        x = np.arange(len(labels))
        width = 0.28

        # Create a compact figure
        fig, axes = plt.subplots(
            2, 1,
            figsize=(7.5, 6),
            sharex=True
        )

        for ax, component, title in zip(
            axes,
            ["reversible", "irreversible"],
            [
                "(a) Reversible degradation",
                "(b) Irreversible degradation"
            ]
        ):

            energy = selected[
                f"{component}_energy_effect_pp"
            ].to_numpy()

            factor = selected[
                f"{component}_factor_effect_pp"
            ].to_numpy()

            # Daily energy contribution
            ax.bar(
                x - width / 2,
                energy,
                width,
                label="Daily energy"
            )

            # Adjustment-factor contribution
            ax.bar(
                x + width / 2,
                factor,
                width,
                label="Adjustment factor"
            )

            # Zero reference line
            ax.axhline(
                0,
                color="black",
                linewidth=0.8
            )

            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_visible(False)
            ax.spines["bottom"].set_visible(False)
            ax.tick_params(
                axis="both",
                length=0,
                labelsize=10
            )
            ax.set_ylabel(
                "Contribution (pp)",
                fontsize=11
            )
            ax.set_title(
                title,
                fontsize=12,
                pad=8
            )
            ax.grid(
                axis="y",
                alpha=0.15
            )
            ax.set_axisbelow(True)
        handles, legend_labels = (
            axes[0].get_legend_handles_labels()
        )
        fig.legend(
            handles,
            legend_labels,
            loc="upper center",
            ncol=2,
            frameon=False,
            fontsize=10,
            bbox_to_anchor=(0.5, 0.99)
        )
        axes[-1].set_xticks(x)
        axes[-1].set_xticklabels(
            labels,
            fontsize=10
        )
        fig.subplots_adjust(
            hspace=0.25,
            top=0.88,
            bottom=0.10,
            left=0.13,
            right=0.97
        )
        figure_path = (
            OUTPUT_DIR /
            "representative_days_contributions.png"
        )
        fig.savefig(
            figure_path,
            dpi=300,
            bbox_inches="tight",
            facecolor="white"
        )
        plt.close(fig)
        print("\nRepresentative days figure saved:")
        print(figure_path)

def main():
    parser = argparse.ArgumentParser(
        description="Chapter 8: Degradation discrepancy analysis"
    )
    parser.add_argument(
        "--analysis",
        choices=[
            "daily-smoothness",
            "peak-smoothing",
            "contributions",
            "all"
        ],
        default="all",
        help="Select the analysis to execute."
    )
    args = parser.parse_args()
    if args.analysis in ("daily-smoothness", "all"):
        analyse_daily_smoothness()
    if args.analysis in ("peak-smoothing", "all"):
        analyse_peak_preserving_smoothing()
    if args.analysis in ("contributions", "all"):
        analyse_degradation_contributions()

if __name__ == "__main__":
    main()
