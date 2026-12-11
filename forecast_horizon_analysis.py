
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from train_lstm_model import (
    MultiOutputLSTMModel,
    NonOverlappingMultiOutputDataset,
    predict_with_loader,
    detect_bad_day_columns,
)
from torch.utils.data import DataLoader


RUN_DIR = Path(
    r"C:\Users\Madhuvanti\DA\lstm_run_2026_07_25_193610_150_epo_T_H_TH"
)

RESULTS_DIR = RUN_DIR / "lstm_results"
DATA_DIR = RUN_DIR / "training_data"

# Load configuration from the original training run
with open(RESULTS_DIR / "model_info_multi.json") as f:
    info = json.load(f)

arch = info["architecture"]
config = info["data_config"]
features = config["features"]
wh = config["window_horizon"]

target_cols = features["target_cols"]
feature_cols = features["feature_cols"]

window = int(wh["window"])
horizon = int(wh["horizon"])

test_df = pd.read_parquet(
    DATA_DIR / "test_scaled.parquet"
)

bad_day_mapping = detect_bad_day_columns(
    test_df, target_cols
)

dataset = NonOverlappingMultiOutputDataset(
    df=test_df,
    feature_cols=feature_cols,
    target_cols=target_cols,
    window=window,
    horizon=horizon,
    use_bad_day=features["use_bad_day"],
    mask_bad_days=features["mask_bad_days"],
    bad_day_mapping=bad_day_mapping,
)

# Locate original trained model
checkpoints = list(RESULTS_DIR.glob("*_model_multi.pt"))

if len(checkpoints) != 1:
    raise RuntimeError(
        f"Expected one checkpoint, found: {checkpoints}"
    )

checkpoint_path = checkpoints[0]
print("Using checkpoint:", checkpoint_path.name)

model = MultiOutputLSTMModel(
    input_size=int(arch["input_size"]),
    hidden_size=int(arch["hidden_size"]),
    num_layers=int(arch["num_layers"]),
    num_outputs=int(arch["num_outputs"]),
    forecast_steps=int(arch["forecast_steps"]),
    dropout=float(arch["dropout"]),
)

state = torch.load(
    checkpoint_path,
    map_location="cpu",
    weights_only=True,
)
model.load_state_dict(state)
model.eval()

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=False,
)

preds, trues, bad = predict_with_loader(
    model, loader, torch.device("cpu")
)

if preds is None or len(preds) == 0:
    raise RuntimeError("No test predictions generated.")

# Calculate error at each forecast step
valid = (
    (bad < 0.5)
    & np.isfinite(trues)
    & np.isfinite(preds)
)

absolute_error = np.abs(preds - trues)

rows = []

for j, target in enumerate(target_cols):
    for step in range(horizon):
        mask = valid[:, step, j]

        mae = (
            absolute_error[:, step, j][mask].mean()
            if mask.any()
            else np.nan
        )

        rows.append({
            "target": target,
            "forecast_step": step + 1,
            "minutes_ahead": (step + 1) * 10,
            "MAE_normalized": mae,
            "valid_samples": int(mask.sum()),
        })

result = pd.DataFrame(rows)

output_csv = RUN_DIR / "forecast_horizon_mae.csv"
result.to_csv(output_csv, index=False)

print("\nForecast horizon results:")
print(result.to_string(index=False))

plt.figure(figsize=(10, 5))

for target, group in result.groupby("target"):
    plt.plot(
        group["minutes_ahead"],
        group["MAE_normalized"],
        marker="o",
        markersize=3,
        label=target,
    )

plt.xlabel("Forecast step (minutes ahead)")
plt.ylabel("MAE (normalized power)")
plt.title("Prediction error versus forecast horizon")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

output_png = RUN_DIR / "forecast_horizon_mae.png"
plt.savefig(output_png, dpi=150)
plt.show()

print("\nSaved:", output_csv)
print("Saved:", output_png)
