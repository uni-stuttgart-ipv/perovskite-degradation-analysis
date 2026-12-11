#Environmental Input Perturbation Analysis
from pathlib import Path
import argparse
import json
import pickle
import numpy as np
import pandas as pd
import torch
from torch import nn
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm


DT = [-5, -2, 0, 2, 5]
DH = [-10, -5, 0, 5, 10]

WINDOW = 48
HORIZON = 36
STRIDE = 36
BATCH = 128

class MultiOutputLSTMModel(nn.Module):

    def __init__(
        self,
        input_size,
        hidden_size,
        num_layers,
        num_outputs,
        forecast_steps,
        dropout,
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size,
            hidden_size,
            num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
        )

        self.fc = nn.Linear(
            hidden_size,
            forecast_steps * num_outputs,
        )

        self.relu = nn.ReLU()
        self.forecast_steps = forecast_steps
        self.num_outputs = num_outputs

    def forward(self, x):

        output, _ = self.lstm(x)

        output = output[:, -1, :]

        output = self.fc(output)
        output = self.relu(output)

        return output.reshape(
            -1,
            self.forecast_steps,
            self.num_outputs,
        )

def predict(model, x):

    predictions = []

    with torch.no_grad():

        for i in range(0, len(x), BATCH):

            batch = torch.from_numpy(
                x[i:i + BATCH]
            )

            output = model(batch).cpu().numpy()

            predictions.append(output)

    return np.concatenate(
        predictions,
        axis=0,
    )

def prepare(run_dir, model_file):

    data_dir = run_dir / "training_data"
    result_dir = run_dir / "lstm_results"

    with open(
        result_dir / "model_info_multi.json",
        encoding="utf-8",
    ) as f:
        info = json.load(f)

    features = info[
        "data_config"
    ]["features"]["feature_cols"]

    targets = info[
        "data_config"
    ]["features"]["target_cols"]

    required = [
        "temp_K",
        "humidity",
        "temp_humidity_interaction",
    ]

    for name in required:
        if name not in features:
            raise ValueError(
                f"Missing required feature: {name}"
            )

    with open(
        data_dir / "scalers.pkl",
        "rb",
    ) as f:
        feature_scalers = pickle.load(f)[
            "feature_scalers"
        ]

    with open(
        data_dir / "p_scalers.pkl",
        "rb",
    ) as f:
        target_scalers = pickle.load(f)

    df = pd.read_parquet(
        data_dir / "test_scaled.parquet"
    ).sort_index()

    expected_th = (
        df["temp_K"] * df["humidity"]
    )

    if not np.allclose(
        df["temp_humidity_interaction"],
        expected_th,
        atol=1e-5,
        equal_nan=True,
    ):
        raise ValueError(
            "Stored TH does not match scaled T * RH."
        )

    source = df[features].to_numpy(
        dtype=np.float32
    )

    source = np.nan_to_num(
        source,
        nan=0.0,
        posinf=0.0,
        neginf=0.0,
    )

    sequence_length = WINDOW + HORIZON

    starts = np.arange(
        0,
        len(source) - sequence_length + 1,
        STRIDE,
    )

    if len(starts) == 0:
        raise ValueError(
            "Not enough test data for a full sequence."
        )

    X = np.stack([
        source[i:i + sequence_length]
        for i in starts
    ])

    if model_file is not None:
        checkpoints = [model_file]
    else:
        checkpoints = list(
            result_dir.glob("*_model_multi.pt")
        )

    if len(checkpoints) != 1:
        raise ValueError(
            "Specify --model-file. "
            f"Found checkpoints: {checkpoints}"
        )

    checkpoint = checkpoints[0]

    arch = info["architecture"]

    model = MultiOutputLSTMModel(
        input_size=len(features),
        hidden_size=arch["hidden_size"],
        num_layers=arch["num_layers"],
        num_outputs=len(targets),
        forecast_steps=HORIZON,
        dropout=arch["dropout"],
    )

    state = torch.load(
        checkpoint,
        map_location="cpu",
        weights_only=True,
    )

    model.load_state_dict(
        state,
        strict=True,
    )

    model.eval()

    return (
        X,
        model,
        features,
        targets,
        feature_scalers,
        target_scalers,
        str(checkpoint),
    )

def humidity_units(scaler, requested):

    if requested != "auto":
        return requested

    minimum = float(scaler.data_min_[0])
    maximum = float(scaler.data_max_[0])

    if 0 <= minimum <= maximum <= 1.01:
        return "fraction"

    if (
        0 <= minimum <= maximum <= 100.01
        and maximum > 1.5
    ):
        return "percent"

    raise ValueError(
        "Cannot determine humidity units. "
        "Use --humidity-unit percent or fraction."
    )

#Perturbation
def perturb(
    X,
    region,
    dt,
    dh,
    ti,
    hi,
    thi,
    t_scaler,
    h_scaler,
    unit,
    scaler_clip=False,
):

    modified = X.copy()

    original_temp = X[
        :, region, ti
    ].astype(np.float64)

    original_humidity = X[
        :, region, hi
    ].astype(np.float64)

    temp_span = float(
        t_scaler.data_range_[0]
    )

    humidity_span = float(
        h_scaler.data_range_[0]
    )

    if min(temp_span, humidity_span) <= 0:
        raise ValueError(
            "Scaler ranges must be positive."
        )

    rh_factor = (
        100.0 if unit == "fraction" else 1.0
    )

    humidity_raw = (
        original_humidity * humidity_span
        + float(h_scaler.data_min_[0])
    )

    humidity_pp = humidity_raw * rh_factor

    if np.any(
        (humidity_pp < -1e-3)
        | (humidity_pp > 100.001)
    ):
        raise ValueError(
            "Original relative humidity is outside "
            "the physical range of 0-100%."
        )

    #Humidity perturbation.
    requested_humidity = humidity_pp + dh

    # Enforce physical bounds only.
    bounded_humidity = np.clip(
        requested_humidity,
        0.0,
        100.0,
    )

    # Convert back to scaled feature values.

    humidity_new = (
        (
            bounded_humidity / rh_factor
            - float(h_scaler.data_min_[0])
        )
        / humidity_span
    )

    #Temperature perturbation
    temp_new = (
        original_temp + dt / temp_span
    )

    if scaler_clip:

        temp_new = np.clip(
            temp_new, 0.0, 1.0
        )

        humidity_new = np.clip(
            humidity_new, 0.0, 1.0
        )

    modified[:, region, ti] = (
        temp_new.astype(np.float32)
    )

    modified[:, region, hi] = (
        humidity_new.astype(np.float32)
    )

    #Recalculate TH for modified inputs
    modified[:, region, thi] = (
        modified[:, region, ti]
        * modified[:, region, hi]
    )

    stats = {
        "fraction_rh_physically_bounded": float(
            np.mean(
                (requested_humidity < 0)
                | (requested_humidity > 100)
            )
        ),

        "fraction_temp_outside_training_range": float(
            np.mean(
                (original_temp + dt / temp_span < 0)
                | (original_temp + dt / temp_span > 1)
            )
        ),

        "fraction_humidity_outside_training_range": float(
            np.mean(
                (humidity_new < 0)
                | (humidity_new > 1)
            )
        ),

        "effective_mean_temp_shift_C": float(
            np.mean(
                (temp_new - original_temp)
                * temp_span
            )
        ),

        "effective_mean_humidity_shift_pp": float(
            np.mean(
                (humidity_new - original_humidity)
                * humidity_span
                * rh_factor
            )
        ),
    }

    return modified, stats

#Heatmaps
def save_heatmaps(results, output_dir):
    maximum = (
        results["mean_delta_power_W"]
        .abs()
        .max()
    )

    limit = max(
        0.01,
        np.ceil(maximum / 0.05) * 0.05,
    )

    norm = TwoSlopeNorm(
        vmin=-limit,
        vcenter=0,
        vmax=limit,
    )

    for target, subset in results.groupby("target"):

        table = subset.pivot(
            index="delta_humidity_pp",
            columns="delta_temp_C",
            values="mean_delta_power_W",
        )

        table = table.reindex(
            index=DH[::-1],
            columns=DT,
        )

        fig, ax = plt.subplots(
            figsize=(8, 6)
        )

        image = ax.imshow(
            table.to_numpy(),
            cmap="coolwarm",
            norm=norm,
            aspect="auto",
        )

        ax.set_xticks(
            range(len(DT)),
            DT,
        )

        ax.set_yticks(
            range(len(DH)),
            DH[::-1],
        )

        ax.set_xlabel(
            "Temperature change (°C)"
        )

        ax.set_ylabel(
            "Relative humidity change (percentage points)"
        )

        ax.set_title(
            target.replace("P_perovskite_", "Perovskite ")
        )

        fig.colorbar(
            image,
            ax=ax,
            label="Mean predicted power change (W)",
        )

        fig.tight_layout()

        output_file = (
            output_dir / f"{target}_heatmap.png"
        )

        fig.savefig(
            output_file,
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

    print(
        f"Shared symmetric colour scale: "
        f"±{limit:.2f} W"
    )

def analyse_combined_perturbations(args):
    (
        X,
        model,
        features,
        targets,
        scalers,
        target_scalers,
        checkpoint,
    ) = prepare(
        args.run_dir,
        args.model_file,
    )

    unit = humidity_units(
        scalers["humidity"],
        args.humidity_unit,
    )

    folder_name = (
        "chapter9_physical_plus_scaler_clip"
        if args.scaler_clip
        else "chapter9_physical_no_scaler_clip"
    )

    output_dir = (
        args.run_dir
        / "lstm_results"
        / folder_name
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("Model:", checkpoint)
    print("Humidity units:", unit)
    print("Number of windows:", len(X))

    ti = features.index("temp_K")
    hi = features.index("humidity")

    thi = features.index(
        "temp_humidity_interaction"
    )

    baseline = predict(model, X)

    rows = []

    # All 25 combinations.

    for dt in DT:

        for dh in DH:

            modified, stats = perturb(
                X,
                slice(None),
                dt,
                dh,
                ti,
                hi,
                thi,
                scalers["temp_K"],
                scalers["humidity"],
                unit,
                args.scaler_clip,
            )

            prediction = predict(
                model,
                modified,
            )

            for j, target in enumerate(targets):

                power_span = float(
                    target_scalers[target].data_range_[0]
                )

                power_min = float(
                    target_scalers[target].data_min_[0]
                )

                delta = (
                    prediction[:, :, j]
                    - baseline[:, :, j]
                ) * power_span

                baseline_w = (
                    baseline[:, :, j] * power_span
                    + power_min
                )

                mean_baseline = float(
                    baseline_w.mean()
                )

                mean_delta = float(
                    delta.mean()
                )

                relative_change = (
                    100 * mean_delta / mean_baseline
                    if mean_baseline != 0
                    else np.nan
                )

                rows.append({
                    "target": target,
                    "delta_temp_C": dt,
                    "delta_humidity_pp": dh,
                    "mean_delta_power_W": mean_delta,
                    "mean_abs_delta_power_W": float(
                        np.abs(delta).mean()
                    ),
                    "mean_baseline_power_W": mean_baseline,
                    "relative_mean_change_pct": relative_change,
                    "n_windows": len(X),
                    "n_forecast_values": int(delta.size),
                    **stats,
                })

    results = pd.DataFrame(rows)

    results.to_csv(
        output_dir / "sensitivity_grid.csv",
        index=False,
    )

    save_heatmaps(
        results,
        output_dir,
    )

    interaction_rows = []

    for target, subset in results.groupby("target"):

        grid = subset.pivot(
            index="delta_humidity_pp",
            columns="delta_temp_C",
            values="mean_delta_power_W",
        )

        for dh in DH:

            for dt in DT:

                interaction = (
                    grid.loc[dh, dt]
                    - grid.loc[0, dt]
                    - grid.loc[dh, 0]
                    + grid.loc[0, 0]
                )

                interaction_rows.append({
                    "target": target,
                    "delta_temp_C": dt,
                    "delta_humidity_pp": dh,
                    "interaction_residual_W": float(
                        interaction
                    ),
                })

    interaction_df = pd.DataFrame(
        interaction_rows
    )

    interaction_df.to_csv(
        output_dir / "interaction_residuals.csv",
        index=False,
    )

    metadata = {
        "model_file": checkpoint,
        "humidity_unit": unit,
        "scaler_clip": args.scaler_clip,
        "n_windows": len(X),
        "window": WINDOW,
        "horizon": HORIZON,
        "stride": STRIDE,
    }

    with open(
        output_dir / "run_metadata.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            metadata,
            f,
            indent=2,
        )

    print("\nResults saved to:")
    print(output_dir)

    print(
        results[
            [
                "target",
                "delta_temp_C",
                "delta_humidity_pp",
                "mean_delta_power_W",
                "fraction_rh_physically_bounded",
            ]
        ].to_string(index=False)
    )

#Historical and future temp inputs
def analyse_temperature_regions(args):
    (
        X,
        model,
        features,
        targets,
        scalers,
        target_scalers,
        checkpoint,
    ) = prepare(
        args.run_dir,
        args.model_file,
    )

    unit = humidity_units(
        scalers["humidity"],
        args.humidity_unit,
    )

    output_dir = (
        args.run_dir
        / "lstm_results"
        / "chapter9_temperature_regions_no_scaler_clip"
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    ti = features.index("temp_K")
    hi = features.index("humidity")

    thi = features.index(
        "temp_humidity_interaction"
    )

    baseline = predict(model, X)

    scenarios = {
        "historical_only": slice(0, WINDOW),
        "future_only": slice(
            WINDOW,
            WINDOW + HORIZON,
        ),
        "full_sequence": slice(
            0,
            WINDOW + HORIZON,
        ),
    }
    results = []

    for scenario, region in scenarios.items():

        for dt in DT:

            modified, stats = perturb(
                X,
                region,
                dt,
                0,
                ti,
                hi,
                thi,
                scalers["temp_K"],
                scalers["humidity"],
                unit,
                scaler_clip=False,
            )

            prediction = predict(
                model,
                modified,
            )

            for j, target in enumerate(targets):

                power_span = float(
                    target_scalers[target].data_range_[0]
                )

                power_min = float(
                    target_scalers[target].data_min_[0]
                )

                delta = (
                    prediction[:, :, j]
                    - baseline[:, :, j]
                ) * power_span

                baseline_w = (
                    baseline[:, :, j] * power_span
                    + power_min
                )

                mean_baseline = float(
                    baseline_w.mean()
                )

                mean_delta = float(
                    delta.mean()
                )

                relative_change = (
                    100 * mean_delta / mean_baseline
                    if mean_baseline != 0
                    else np.nan
                )

                results.append({
                    "target": target,
                    "scenario": scenario,
                    "delta_temp_C": dt,
                    "mean_delta_power_W": mean_delta,
                    "mean_abs_delta_power_W": float(
                        np.abs(delta).mean()
                    ),
                    "mean_baseline_power_W": mean_baseline,
                    "relative_mean_change_pct": relative_change,
                    "n_windows": len(X),
                    "n_forecast_values": int(delta.size),
                    **stats,
                })

    df = pd.DataFrame(results)

    df.to_csv(
        output_dir / "temperature_region_sensitivity.csv",
        index=False,
    )

    #Comparison plot
    for target in targets:

        fig, ax = plt.subplots(
            figsize=(8, 5)
        )

        for scenario in scenarios:

            subset = df[
                (df["target"] == target)
                & (df["scenario"] == scenario)
            ].sort_values("delta_temp_C")

            ax.plot(
                subset["delta_temp_C"],
                subset["mean_delta_power_W"],
                marker="o",
                label=scenario.replace("_", " "),
            )

        ax.axhline(
            0,
            color="gray",
            linewidth=0.8,
        )

        ax.set_xlabel(
            "Temperature perturbation (°C)"
        )

        ax.set_ylabel(
            "Mean change in predicted power (W)"
        )

        ax.set_title(
            f"Historical vs future temperature sensitivity: {target}"
        )

        ax.legend()

        fig.tight_layout()

        fig.savefig(
            output_dir / f"{target}_temperature_regions.png",
            dpi=300,
            bbox_inches="tight",
        )

        plt.close(fig)

    # ========================================================
    # SAVE METADATA
    # ========================================================

    metadata = {
        "model_file": checkpoint,
        "humidity_unit": unit,
        "n_windows": len(X),
        "window": WINDOW,
        "horizon": HORIZON,
        "stride": 36,
        "scaler_clip": False,
    }

    with open(
        output_dir / "run_metadata.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            metadata,
            f,
            indent=2,
        )

    print("\nResults saved to:")
    print(output_dir)

    print(df.to_string(index=False))

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--analysis",
        choices=[
            "combined",
            "temperature-regions",
            "all",
        ],
        default="all",
    )

    parser.add_argument(
        "--run-dir",
        type=Path,
        default=(
            Path(__file__).resolve().parent
            / "lstm_run_2026_07_25_193610_150_epo_T_H_TH"
        ),
    )

    parser.add_argument(
        "--model-file",
        type=Path,
    )

    parser.add_argument(
        "--humidity-unit",
        choices=["auto", "percent", "fraction"],
        default="auto",
    )

    parser.add_argument(
        "--scaler-clip",
        action="store_true",
        help="Optional MinMax clipping for combined analysis only.",
    )

    args = parser.parse_args()

    if args.analysis in ("combined", "all"):
        with plt.rc_context():
            analyse_combined_perturbations(args)

    if args.analysis in ("temperature-regions", "all"):
        with plt.rc_context():
            analyse_temperature_regions(args)


if __name__ == "__main__":
    main()
