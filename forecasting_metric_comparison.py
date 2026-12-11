
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

# --------------------------------------------------
# 1. Output directory
# --------------------------------------------------

output_dir = Path("evaluation_figures")
output_dir.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Test-set evaluation metrics
# --------------------------------------------------

modules = ["Perovskite 1", "Perovskite 2"]

metrics = {
    "MAE": {
        "Without TH": [0.020085, 0.021060],
        "With TH": [0.019025, 0.023165]
    },

    "RMSE": {
        "Without TH": [0.048875, 0.045943],
        "With TH": [0.049307, 0.049620]
    },

    "MAPE": {
        "Without TH": [13.469861, 17.580953],
        "With TH": [12.593482, 20.451693]
    },

    "R2": {
        "Without TH": [0.934475, 0.878190],
        "With TH": [0.933310, 0.857913]
    }
}

# --------------------------------------------------
# 3. Figure formatting
# --------------------------------------------------

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 13,
    "font.weight": "bold",
    "axes.labelsize": 15,
    "axes.labelweight": "bold",
    "xtick.labelsize": 13,
    "ytick.labelsize": 12,
    "legend.fontsize": 11
})

colors = {
    "Without TH": "#1F77B4",
    "With TH": "#FF7F0E"
}

# Spacing between Perovskite 1 and Perovskite 2
x = np.arange(len(modules)) * 0.65

# Narrow bars touching within each group
width = 0.16

# --------------------------------------------------
# 4. Generate grouped bar charts
# --------------------------------------------------

for metric, values in metrics.items():

    fig, ax = plt.subplots(figsize=(7, 4.5))

    bars_without = ax.bar(
        x - width / 2,
        values["Without TH"],
        width,
        label="Without TH interaction",
        color=colors["Without TH"]
    )

    bars_with = ax.bar(
        x + width / 2,
        values["With TH"],
        width,
        label="With TH interaction",
        color=colors["With TH"]
    )

    # --------------------------------------------------
    # 5. Axis labels
    # --------------------------------------------------

    ax.set_xticks(x)
    ax.set_xticklabels(
        modules,
        fontsize=13,
        fontweight="bold"
    )

    if metric == "MAPE":
        ax.set_ylabel("MAPE (%)")
        value_format = "%.2f"

    elif metric == "R2":
        ax.set_ylabel(r"$R^2$")
        value_format = "%.4f"

    else:
        ax.set_ylabel(f"{metric} (normalized power)")
        value_format = "%.4f"

    # --------------------------------------------------
    # 6. Numerical labels at different heights
    # --------------------------------------------------

    max_value = max(
        max(values["Without TH"]),
        max(values["With TH"])
    )

    # Vertical offsets relative to the data range
    offset_without = max_value * 0.025
    offset_with = max_value * 0.020

    for bar in bars_without:
        height = bar.get_height()

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + offset_without,
            value_format % height,
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="black"
        )

    for bar in bars_with:
        height = bar.get_height()

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + offset_with,
            value_format % height,
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
            color="black"
        )

    # --------------------------------------------------
    # 7. Clean axis formatting
    # --------------------------------------------------

    # Remove top and right borders
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Subtle remaining borders
    ax.spines["left"].set_color("#777777")
    ax.spines["bottom"].set_color("#777777")

    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_linewidth(0.8)

    # Light horizontal grid
    ax.grid(
        axis="y",
        linestyle="--",
        color="#D9D9D9",
        alpha=0.5,
        linewidth=0.7
    )

    ax.set_axisbelow(True)

    # Bold Y-axis tick labels
    for tick in ax.get_yticklabels():
        tick.set_fontweight("bold")

    # Legend above plot
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=2,
        frameon=False,
        prop={
            "family": "serif",
            "size": 11,
            "weight": "bold"
        }
    )

    # Extra vertical space for labels
    ax.set_ylim(0, max_value * 1.35)

    # Horizontal spacing around groups
    ax.set_xlim(x[0] - 0.38, x[-1] + 0.38)

    plt.tight_layout()

    # --------------------------------------------------
    # 8. Save PNG only
    # --------------------------------------------------

    fig.savefig(
        output_dir / f"{metric}_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved {metric} comparison")

print("All four PNG comparison figures generated.")
