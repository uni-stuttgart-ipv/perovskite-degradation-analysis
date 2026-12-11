import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from PIL import Image
from pathlib import Path

# ==================================================
# 1. File paths
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

original_path = Path(
    r"C:\Users\Madhuvanti\Desktop\Thesis\rev_vs_irr_error.png"
)

lower_path = BASE_DIR / "corrected_lower_panels.png"

output_path = BASE_DIR / "rev_vs_irr_error_corrected.png"

# ==================================================
# 2. Plot settings
# ==================================================

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 12,
    "mathtext.fontset": "stix",
    "axes.spines.top": False,
    "axes.spines.right": False
})

# Colours consistent with original figure
c_ref = "#FF8000"
c_meas = "#0066CC"
c_pred = "#FF0000"
c_adj = "#229900"

c_rev = "#F4A261"
c_irr = "#90CAF9"

# Illustrative daytime interval
t = np.linspace(8, 16, 481)

# ==================================================
# 3. Reference and measured efficiency profiles
# ==================================================

eta_ref = 0.12 + 0.04 * np.exp(
    -((t - 12) / 2.5)**2
)

gap_meas = 0.10 + 0.10 * (
    1 - np.exp(-((t - 12) / 1.8)**2)
)

eta_meas = eta_ref * (1 - gap_meas)

# ==================================================
# 4. Scenario A:
# Prediction error near minimum relative gap
# ==================================================

gap_a = gap_meas - 0.06 * np.exp(
    -((t - 12) / 0.8)**2
)

eta_pred_a = eta_ref * (1 - gap_a)

# ==================================================
# 5. Scenario B:
# Prediction error in afternoon tail
# ==================================================

tail_error = 0.12 * (
    np.maximum(t - 13, 0) / 3
)**2

gap_b = gap_meas + tail_error

eta_pred_b = eta_ref * (1 - gap_b)

# ==================================================
# 6. Calculate adjustment factors
# ==================================================

def calculate_adjustment(eta):

    relative_gap = (
        (eta_ref - eta) / eta_ref
    )

    valid = (
        (eta_ref > 0) &
        (eta <= eta_ref)
    )

    valid_indices = np.where(valid)[0]

    idx_min = valid_indices[
        np.argmin(relative_gap[valid])
    ]

    delta_min = relative_gap[idx_min]

    s = np.clip(
        1 + delta_min,
        1.0,
        1.2
    )

    eta_adj = s * eta

    return delta_min, s, eta_adj, idx_min


delta_meas, s_meas, eta_adj_meas, idx_meas = (
    calculate_adjustment(eta_meas)
)

delta_a, s_a, eta_adj_a, idx_a = (
    calculate_adjustment(eta_pred_a)
)

delta_b, s_b, eta_adj_b, idx_b = (
    calculate_adjustment(eta_pred_b)
)

# ==================================================
# 7. Verify mathematical consistency
# ==================================================

# Scenario A:
# Different minimum gap and adjustment factor

assert not np.isclose(delta_a, delta_meas)
assert not np.isclose(s_a, s_meas)

# Scenario B:
# Identical minimum gap and adjustment factor

assert np.isclose(delta_b, delta_meas)
assert np.isclose(s_b, s_meas)

# Verify correct ordering of efficiency curves

profiles = [
    (eta_meas, eta_adj_meas),
    (eta_pred_a, eta_adj_a),
    (eta_pred_b, eta_adj_b)
]

for eta, eta_adj in profiles:

    assert np.all(
        eta <= eta_adj + 1e-12
    )

    assert np.all(
        eta_adj <= eta_ref + 1e-12
    )

# ==================================================
# 8. Illustrative daily energy calculation
# ==================================================

# Schematic irradiance profile in W/m²
G = 800 * np.exp(
    -((t - 12) / 2.5)**2
)

# Compatibility with different NumPy versions
integrate = (
    np.trapezoid
    if hasattr(np, "trapezoid")
    else np.trapz
)

E_ref = integrate(
    eta_ref * G, t
)


def calculate_losses(eta, s):

    E = integrate(
        eta * G, t
    )

    L_total = (
        E_ref - E
    ) / E_ref

    L_rev = (
        E_ref - s * E
    ) / E_ref

    L_irr = (
        (s - 1) * E
    ) / E_ref

    assert np.isclose(
        L_total,
        L_rev + L_irr
    )

    return np.array([
        E,
        L_total,
        L_rev,
        L_irr
    ])


results_meas = calculate_losses(
    eta_meas, s_meas
)

results_a = calculate_losses(
    eta_pred_a, s_a
)

results_b = calculate_losses(
    eta_pred_b, s_b
)

# Verify that daily energy changes
assert not np.isclose(
    results_meas[0],
    results_a[0]
)

assert not np.isclose(
    results_meas[0],
    results_b[0]
)

# Verify that both loss components change
assert np.all(
    ~np.isclose(
        results_meas[2:],
        results_a[2:]
    )
)

assert np.all(
    ~np.isclose(
        results_meas[2:],
        results_b[2:]
    )
)

# ==================================================
# 9. Print verification results
# ==================================================

verification = [
    (
        "Measured",
        delta_meas,
        s_meas,
        results_meas
    ),
    (
        "Scenario A",
        delta_a,
        s_a,
        results_a
    ),
    (
        "Scenario B",
        delta_b,
        s_b,
        results_b
    )
]

for name, delta, s, results in verification:

    E, L_total, L_rev, L_irr = results

    print(f"\n{name}")

    print(
        f"Minimum relative gap: {delta:.4f}"
    )

    print(
        f"Adjustment factor: {s:.4f}"
    )

    print(
        f"Daily energy: {E:.2f} Wh/m²"
    )

    print(
        f"Total loss: {L_total * 100:.2f}%"
    )

    print(
        f"Reversible loss: {L_rev * 100:.2f}%"
    )

    print(
        f"Irreversible loss: {L_irr * 100:.2f}%"
    )

# ==================================================
# 10. Create corrected lower panels
# ==================================================

fig, axes = plt.subplots(
    1, 2,
    figsize=(12, 4.8),
    sharey=True
)

scenarios = [
    (
        eta_pred_a,
        eta_adj_a,
        "(a) Change near the minimum relative gap",
        "Minimum relative gap changes\n"
        "Adjustment factor changes\n"
        "Estimated loss components change"
    ),
    (
        eta_pred_b,
        eta_adj_b,
        "(b) Change in the afternoon tail",
        "Adjustment factor unchanged\n"
        "Daily energy changes\n"
        "Estimated loss components change"
    )
]

# ==================================================
# 11. Plot curves and shaded components
# ==================================================

for ax, (eta_pred, eta_adj, title, note) in zip(
    axes, scenarios
):

    # Reversible component
    ax.fill_between(
        t,
        eta_adj,
        eta_ref,
        color=c_rev,
        alpha=0.32
    )

    # Irreversible component
    ax.fill_between(
        t,
        eta_pred,
        eta_adj,
        color=c_irr,
        alpha=0.55
    )

    # Reference PCE
    ax.plot(
        t,
        eta_ref,
        color=c_ref,
        linewidth=2.2
    )

    # Measured PCE
    ax.plot(
        t,
        eta_meas,
        color=c_meas,
        linewidth=2.2
    )

    # LSTM-predicted PCE
    ax.plot(
        t,
        eta_pred,
        color=c_pred,
        linestyle="--",
        linewidth=2.0
    )

    # Adjusted LSTM PCE
    ax.plot(
        t,
        eta_adj,
        color=c_adj,
        linewidth=2.0
    )

    # Minimum relative gap location
    ax.axvline(
        t[idx_meas],
        color="0.6",
        linestyle=":",
        linewidth=1.0
    )

    # Panel title
    ax.set_title(
        title,
        fontsize=13,
        fontweight="bold",
        pad=12
    )

    # Axis formatting
    ax.set_xlabel(
        "Time",
        fontsize=13
    )

    ax.set_xlim(8, 16)
    ax.set_ylim(0.075, 0.18)

    # Remove numerical axis values and ticks
    ax.set_xticks([])
    ax.set_yticks([])

    ax.grid(False)

    ax.spines["left"].set_linewidth(1.3)
    ax.spines["bottom"].set_linewidth(1.3)

    # Explanation below each panel
    ax.text(
        0.5,
        -0.17,
        note,
        transform=ax.transAxes,
        ha="center",
        va="top",
        fontsize=11,
        linespacing=1.4
    )

axes[0].set_ylabel(
    "PCE",
    fontsize=13
)

axes[1].set_ylabel(
    "PCE",
    fontsize=13
)

# ==================================================
# 12. Panel A annotation
# ==================================================

axes[0].annotate(
    "Different minimum\nrelative gaps",
    xy=(
        t[idx_a],
        eta_pred_a[idx_a]
    ),
    xytext=(8.3, 0.173),
    arrowprops=dict(
        arrowstyle="->",
        color="black",
        linewidth=1.0
    ),
    fontsize=10
)

# ==================================================
# 13. Panel B annotation
# ==================================================

axes[1].annotate(
    "Underestimated tail",
    xy=(
        15.4,
        np.interp(
            15.4,
            t,
            eta_pred_b
        )
    ),
    xytext=(13.1, 0.167),
    arrowprops=dict(
        arrowstyle="->",
        color="black",
        linewidth=1.0
    ),
    fontsize=10
)

# ==================================================
# 14. Common legend
# ==================================================

handles = [

    Line2D(
        [], [],
        color=c_ref,
        linewidth=2.2,
        label=(
            r"Reference PCE "
            r"$\eta_{\mathrm{ref}}(t)$"
        )
    ),

    Line2D(
        [], [],
        color=c_meas,
        linewidth=2.2,
        label=(
            r"Measured PCE "
            r"$\eta_{\mathrm{true}}(t)$"
        )
    ),

    Line2D(
        [], [],
        color=c_pred,
        linestyle="--",
        linewidth=2.0,
        label="LSTM-predicted PCE"
    ),

    Line2D(
        [], [],
        color=c_adj,
        linewidth=2.0,
        label=(
            r"Adjusted PCE "
            r"$\eta_{\mathrm{adj}}(t)$"
        )
    ),

    Patch(
        facecolor=c_rev,
        alpha=0.32,
        label="Reversible component"
    ),

    Patch(
        facecolor=c_irr,
        alpha=0.55,
        label="Irreversible component"
    )
]

fig.legend(
    handles=handles,
    loc="lower center",
    bbox_to_anchor=(0.5, 0.015),
    ncol=3,
    frameon=True,
    edgecolor="0.7",
    fontsize=11,
    columnspacing=2.0
)

# ==================================================
# 15. Lower panel layout
# ==================================================

fig.subplots_adjust(
    left=0.06,
    right=0.98,
    top=0.91,
    bottom=0.35,
    wspace=0.15
)

# ==================================================
# 16. Save corrected lower panels
# ==================================================

fig.savefig(
    lower_path,
    dpi=600,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)

# ==================================================
# 17. Load original figure
# ==================================================

original = Image.open(
    original_path
).convert("RGB")

width, height = original.size

print(
    f"\nOriginal image size: "
    f"{width} x {height}"
)

# ==================================================
# 18. Preserve original upper three panels
# ==================================================

# Original image resolution: 1536 x 1024
# Upper panels end before pixel 495

crop_height = int(
    height * 495 / 1024
)

upper = original.crop(
    (
        0,
        0,
        width,
        crop_height
    )
)

# Load newly generated lower panels
lower = Image.open(
    lower_path
).convert("RGB")

# ==================================================
# 19. Match image widths
# ==================================================

target_width = max(
    upper.width,
    lower.width
)


def resize_to_width(img, target_width):

    ratio = target_width / img.width

    new_height = round(
        img.height * ratio
    )

    return img.resize(
        (
            target_width,
            new_height
        ),
        Image.Resampling.LANCZOS
    )


upper = resize_to_width(
    upper,
    target_width
)

lower = resize_to_width(
    lower,
    target_width
)

# ==================================================
# 20. Combine upper and lower panels
# ==================================================

spacing = int(
    target_width * 0.01
)

combined = Image.new(
    "RGB",
    (
        target_width,
        upper.height + spacing + lower.height
    ),
    "white"
)

# Original upper panels
combined.paste(
    upper,
    (0, 0)
)

# Corrected lower panels
combined.paste(
    lower,
    (
        0,
        upper.height + spacing
    )
)

# ==================================================
# 21. Save final combined figure
# ==================================================

combined.save(
    output_path,
    dpi=(600, 600)
)

print(
    f"\nFinal figure saved to:\n"
    f"{output_path}"
)

# ==================================================
# 22. Display final combined figure
# ==================================================

plt.figure(
    figsize=(14, 10)
)

plt.imshow(combined)
plt.axis("off")
plt.tight_layout()
plt.show()