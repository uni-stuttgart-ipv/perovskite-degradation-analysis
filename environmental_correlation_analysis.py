import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

base_dir = Path(
    r"C:\Users\Madhuvanti\DA"
    r"\lstm_run_2026_07_25_193610_150_epo_T_H_TH"
    r"\lstm_results\pce_analysis_output_area_0.7"
)

aligned_path = base_dir / "aligned_df_0.7.parquet"
degradation_path = base_dir / "daily_degradation_0.7.csv"

output_dir = base_dir / "environmental_degradation_updated"
output_dir.mkdir(parents=True, exist_ok=True)

aligned = pd.read_parquet(aligned_path)
daily_deg = pd.read_csv(degradation_path)

aligned["date"] = pd.to_datetime(
    aligned["date"]
).dt.normalize()

daily_deg["date"] = pd.to_datetime(
    daily_deg["date"]
).dt.normalize()

#environmental average
daily_env = (
    aligned.groupby("date")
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

#Merge environmental and degradation data
analysis_df = daily_deg.merge(
    daily_env,
    on="date",
    how="inner",
    validate="many_to_one"
)

#Add total degradation
analysis_df["total_loss_true_pct"] = (
    analysis_df["reversible_loss_true_pct"]
    + analysis_df["irreversible_loss_true_pct"]
)
analysis_df["total_loss_pred_pct"] = (
    analysis_df["reversible_loss_pred_pct"]
    + analysis_df["irreversible_loss_pred_pct"]
)


environment_cols = {
    "temp_K_mean": "Temperature [K]",
    "humidity_mean": "Relative Humidity [%]",
    "temp_humidity_interaction_mean":
        "Temperature-Humidity Interaction",
}

loss_components = {
    "Total": (
        "total_loss_true_pct",
        "total_loss_pred_pct"
    ),
    "Reversible": (
        "reversible_loss_true_pct",
        "reversible_loss_pred_pct"
    ),
    "Irreversible": (
        "irreversible_loss_true_pct",
        "irreversible_loss_pred_pct"
    ),
}

#Pearson correlation
def pearson_corr(data, x_col, y_col):
    valid = data[[x_col, y_col]].dropna()
    if len(valid) < 3:
        return np.nan, len(valid)
    if (
        valid[x_col].nunique() < 2
        or valid[y_col].nunique() < 2
    ):
        return np.nan, len(valid)
    return (
        valid[x_col].corr(valid[y_col]),
        len(valid)
    )

#Environmental correlations
environment_results = []
for env_col, env_label in environment_cols.items():
    for component, (true_col, pred_col) in (
        loss_components.items()
    ):

        #matched dates for both branches.
        data = analysis_df[
            [env_col, true_col, pred_col]
        ].dropna()

        r_true, n_true = pearson_corr(
            data, env_col, true_col
        )

        r_pred, n_pred = pearson_corr(
            data, env_col, pred_col
        )

        environment_results.append({
            "Environment": env_label,
            "Component": component,
            "Measured_r": r_true,
            "LSTM_r": r_pred,
            "Difference_r": r_pred - r_true,
            "N": len(data)
        })

environment_results = pd.DataFrame(
    environment_results
)

environment_results.to_csv(
    output_dir / "environmental_correlations.csv",
    index=False
)

print("\nENVIRONMENTAL CORRELATIONS")
print("=" * 80)
print(environment_results.to_string(index=False))

#Direct measured-versus-LSTM correlation
agreement_results = []
for component, (true_col, pred_col) in (
    loss_components.items()
):

    data = analysis_df[
        [true_col, pred_col]
    ].dropna()

    r, n = pearson_corr(
        data, true_col, pred_col
    )

    error = data[pred_col] - data[true_col]

    agreement_results.append({
        "Component": component,
        "Pearson_r": r,
        "MAE_percentage_points": error.abs().mean(),
        "RMSE_percentage_points": np.sqrt(
            np.mean(error ** 2)
        ),
        "Bias_percentage_points": error.mean(),
        "N": n
    })

agreement_results = pd.DataFrame(
    agreement_results
)

agreement_results.to_csv(
    output_dir / "measured_vs_lstm_agreement.csv",
    index=False
)

print("\nMEASURED VS LSTM AGREEMENT")
print("=" * 80)
print(agreement_results.to_string(index=False))

#Environmental scatter plots
for env_col, env_label in environment_cols.items():
    fig, axes = plt.subplots(
        3, 2,
        figsize=(12, 13)

    )

    for row, (component, cols) in enumerate(
        loss_components.items()
    ):

        true_col, pred_col = cols

        data = analysis_df[
            [env_col, true_col, pred_col]
        ].dropna()

        for col, (loss_col, branch) in enumerate([
            (true_col, "Measured-derived"),
            (pred_col, "LSTM-derived")
        ]):

            ax = axes[row, col]

            x = data[env_col].to_numpy()
            y = data[loss_col].to_numpy()
            branch_color = "#4477AA" if col == 0 else "#EE7733"

            ax.scatter(
                x, y,
                alpha=0.5,
                s=18,
                color=branch_color
            )

            r, n = pearson_corr(
                data, env_col, loss_col
            )

            if (
                len(data) >= 3
                and np.unique(x).size >= 2
                and np.unique(y).size >= 2
            ):

                slope, intercept = np.polyfit(
                    x, y, 1
                )

                x_line = np.linspace(
                    x.min(), x.max(), 200
                )

             #   ax.plot(
              #      x_line,
               #     slope * x_line + intercept,
                #    linewidth=2
                #)
            ax.plot(
                x_line,
                slope * x_line + intercept,
                linewidth=2,
                color=branch_color
            )

            ax.set_title(
                f"{component} - {branch}\n"
                f"Pearson r = {r:.3f}, N = {n}"
            )

            ax.set_xlabel(env_label)
            ax.set_ylabel("Estimated Loss [%]")
            ax.grid(alpha=0.3)

    fig.suptitle(
        f"Environmental Correlations: {env_label}",
        fontsize=14
    )

    fig.tight_layout()

    filename = env_col + "_comparison.png"

    fig.savefig(
        output_dir / filename,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {filename}")

#Direct agreement scatter plots
fig, axes = plt.subplots(
    1, 3,
    figsize=(16, 5)
)

for ax, (component, cols) in zip(
    axes, loss_components.items()
):

    true_col, pred_col = cols

    data = analysis_df[
        [true_col, pred_col]
    ].dropna()

    x = data[true_col].to_numpy()
    y = data[pred_col].to_numpy()

    ax.scatter(
        x, y,
        alpha=0.5,
        s=18
    )

    r, n = pearson_corr(
        data, true_col, pred_col
    )

    if len(data) > 0:

        low = min(x.min(), y.min())
        high = max(x.max(), y.max())

        if high == low:
            high = low + 1

        ax.plot(
            [low, high],
            [low, high],
            linestyle="--",
            linewidth=1.5,
            label="Perfect agreement"
        )

        ax.set_xlim(low, high)
        ax.set_ylim(low, high)

    ax.set_title(
        f"{component} Loss\n"
        f"Pearson r = {r:.3f}"
    )

    ax.set_xlabel("Measured-derived Loss [%]")
    ax.set_ylabel("LSTM-derived Loss [%]")
    ax.grid(alpha=0.3)
    ax.legend()

fig.tight_layout()

fig.savefig(
    output_dir / "measured_vs_lstm_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

analysis_df.to_csv(
    output_dir / "analysis_data.csv",
    index=False
)

print("\nAnalysis completed.")
print(f"Results saved in:\n{output_dir}")
