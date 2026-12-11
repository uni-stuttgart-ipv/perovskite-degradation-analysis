# Forecasting Degradation Analysis

ML-based PV power forecasting and degradation analysis framework using a multi-output LSTM model architecture. The framework downloads and merges sensor data from the WSN (Wireless Sensor Network) and weather data from the DWD (German Weather Service), validates and cleans the data, adds environmental and time features, and trains a multi-output LSTM to forecast power output across multiple PV modules simultaneously.

The original framework developed by Rohan Sanjay Khamkar is extended to investigate forecasting performance, reversible and irreversible degradation, and the sensitivity of environmental parameters for perovskite PV modules.

# Training LSTM Model

## File Structure

```text
forecasting-degradation-analysis/
├── get_influxdb_pv_data.py       # PV data download from InfluxDB
├── get_dwd_weather_data.py       # DWD weather data download and cleaning
├── data_validation.py           # PV data validation and cleaning pipeline
├── merge_pv_and_dwd_data.py      # Merges validated PV data with DWD weather data
├── create_features_and_scale.py # Feature engineering and MinMax scaling
├── train_lstm_model.py          # Multi-output LSTM training and evaluation
└── lstm_pipeline_entry.py       # Orchestrates the full pipeline
```

## File Descriptions

### `get_influxdb_pv_data.py`

Downloads 10-minute aggregated PV measurements (`P`, `I`, `U`, `Temp`, `Irr`) from InfluxDB for all modules. Results are saved to `data_export_<timestamp>.csv`.

### `get_dwd_weather_data.py`

Downloads and merges weather data from two DWD stations:

- Stuttgart-Echterdingen (04931): temperature, humidity, precipitation, cloud cover
- Stuttgart-Schnarrenberg (04928): global radiation, sunshine duration

Output columns: `temp_C`, `humidity`, `precip_mm`, `global_radiation`, `cloud_cover`, `precip_indicator`, `sunshine_duration`

Results are saved to: `weather_data_10min_cleaned.csv`

### `data_validation.py`

```text
PVValidationPipeline
├── clean_module_names()           # Normalizes inconsistent module names
├── align_resample()               # Removes data before installation and drops duplicates
├── create_reference_copies()      # Creates reference irradiance copies for gap filling
├── drop_non_validation_modules()  # Drops modules not listed in validation_modules
├── fill_irradiance_gaps()         # Fills missing Irr using reference sensors and scaled DWD radiation
├── night_detector()               # Handles nighttime rows
├── map_module_metadata()          # Adds module_id, module_type, and category columns
├── range_validation()             # Flags physically implausible values per module type
├── detect_statistical_outliers()  # Flags daytime outliers using z-score thresholding
├── detect_correlation_anomalies() # Flags decorrelated changes in P and Irr
├── generate_feature_nan_masks()   # Creates binary NaN mask columns per feature
├── combine_masks()                # Combines all invalid flags into invalid_any
├── normalise_power_per_module()   # Scales power per module by its 95th percentile
├── compute_module_average()       # Aggregates to category-level or per-module columns
└── run()                          # Saves validated PV data
```

### `merge_pv_and_dwd_data.py`

```text
PVDWDDataMerger
├── detect_data_structure_from_filename()  # Infers category-averaged or per-module structure
├── build_column_mapping()                 # Maps PV columns to parameters and module metadata
├── load_and_parse_pv()                    # Loads validated PV CSV and removes duplicates
├── load_and_parse_dwd()                   # Loads DWD CSV and resamples to 10 min
├── align_pv_to_backbone()                 # Left-joins PV data onto the DWD time grid
├── fill_missing_irradiance()              # Applies saved irradiance scaling factors
├── create_specific_bad_day_columns()      # Creates category/module-specific bad-day columns
├── mark_before_installation_bad()         # Flags PV data before installation
├── mark_maintenance_periods()             # Masks PV values during maintenance periods
├── mark_low_quality_days_by_p_count()     # Flags days with insufficient power readings
├── enforce_bounds_and_irradiance()        # Applies physical bounds on good days
├── drop_unwanted_columns()                # Retains PV, weather and bad-day columns
├── finalize_nan_cleanup()                 # Reports NaN statistics
└── process_data()                         # Exports merged_pv_dwd_step.csv
```

### `create_features_and_scale.py`

```text
FeatureEnggPipeline
├── load_input_csv()                       # Loads merged_pv_dwd_step.csv
├── add_time_features()                    # Adds cyclical sin/cos encodings
├── add_age_features()                     # Adds days since installation
├── add_environment_features()             # Converts ambient temperature to Kelvin
├── retain_only_features_and_target()      # Retains selected features and targets
├── temporal_fixed_date_split()            # Splits into train/val/test datasets
├── temporal_fixed_date_split_train_test() # Train/test split without a separate validation set
├── scale_features_and_save()              # Fits MinMaxScaler on train and calculates TH interaction
└── process_pipeline()                     # Saves parquets and column metadata
```

The temperature–humidity interaction feature (`temp_humidity_interaction`) is calculated as the product of MinMax-scaled temperature and humidity. The TH-enabled model uses 16 input features and two power targets (`P_perovskite_1`, `P_perovskite_2`).

### `train_lstm_model.py`

```text
├── MultiOutputLSTMModel                      # Stacked LSTM layers with ReLU activated output
├── MultiOutputDataset                        # Overlapping sliding-window sequences (stride=1)
├── NonOverlappingMultiOutputDataset          # Non-overlapping sequences (stride=horizon)
├── detect_bad_day_columns()                  # Maps each target to its bad-day column
├── masked_mae_with_multiple_bad_days()       # MAE loss on valid target observations
├── split_train_val_from_sequences()          # Splits training sequences into train/val
├── train_loop()                              # Adam, scheduler, gradient clipping and early stopping
├── predict_with_loader()                     # Runs model inference
├── build_continuous_series_multi_output()    # Reconstructs continuous time series per target
├── compute_metrics_from_continuous_series()  # Computes error metrics per target
├── save_target_visualizations()              # Saves per-target forecasting plots
├── save_all_metrics_to_txt()                 # Writes metrics report
└── run_lstm_training_multi_output()          # Top-level entry point
```

### `lstm_pipeline_entry.py`

Imports the files and runs each class. The current configuration uses a historical window of 48 time steps and a forecast horizon of 36 time steps at 10-minute resolution.

Each run produces a timestamped output folder. Depending on the enabled pipeline stages, the folder contains:

```text
lstm_run_YYYY_MM_DD_HHMMSS/
├── data_export_<timestamp>.csv
├── pv_cleaned_masked.csv
├── pv_per_module.csv
├── dwd_irradiance_scaling_factors.json
├── validation_plot/
├── merged_pv_dwd_step.csv
├── training_data/
│   ├── train_scaled.parquet
│   ├── test_scaled.parquet
│   ├── scalers.pkl
│   ├── p_scalers.pkl
│   └── column_info.pkl
└── lstm_results/
    ├── <timestamp>_model_multi.pt
    ├── training_metrics_multi.txt
    ├── model_info_multi.json
    ├── model_info_multi.pkl
    └── plots_multi/
```

## Steps to run the project

```bash
# 1. Clone repository
git clone <repository-url>
cd forecasting-degradation-analysis

# 2. Create virtual environment (Python 3.10.11)
python -m venv venv

# Windows PowerShell
# .\venv\Scripts\Activate.ps1

# Linux/macOS
# source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure .env file
# Copy the example file:
# Windows: Copy-Item .env.example .env
# Linux/macOS: cp .env.example .env

# Open .env and replace the placeholder values:
# INFLUXDB_URL=https://your-influxdb-host:8086
# INFLUXDB_TOKEN=your_api_token_here
# INFLUXDB_ORG=your_org_name
# INFLUXDB_BUCKET=your_bucket_name

# 5. Configure lstm_pipeline_entry.py
# Set the date range, PV data path, weather CSV path,
# merged data path, validation_modules and target_cols.
# Ensure the target columns are consistent with
# create_features_and_scale.py.

# 6. Run the configured pipeline
python lstm_pipeline_entry.py
```

The current pipeline reuses existing raw PV and merged datasets. Enable the corresponding data acquisition and merging operations when generating new datasets.

# Forecasting Performance Analysis

## File Structure

```text
├── forecasting_metric_comparison.py # Comparison of forecasting metrics
├── power_profile_analysis.py        # Daily power profiles, peak-tail and power variation analysis
└── forecast_horizon_analysis.py     # Forecasting errors across the prediction horizon
```

## `forecasting_metric_comparison.py`

Compares forecasting performance metrics for the perovskite modules across model configurations with and without the temperature–humidity interaction feature.

## `power_profile_analysis.py`

Analyses discrepancies between measured and predicted daily power profiles, forecasting errors in the rising tail, peak and falling tail regions, and short-term power variations.

```text
├── analyse_peak_tail()      # Computes regional and signed peak errors
├── plot_daily_profiles()   # Generates valid daily power comparison plots
└── analyse_power_changes() # Compares consecutive 10-minute power changes
```

Execution:

```bash
python power_profile_analysis.py --analysis all
```

Individual analyses can be executed using `peak-tail`, `daily-profiles` or `power-changes`.

Main output files:

```text
├── peak_tail_extended/
│   ├── daily_regional_errors.csv
│   ├── daily_signed_peak_errors.csv
│   ├── regional_summary_all_days.csv
│   ├── regional_summary_common_days.csv
│   └── signed_peak_summary.csv
├── daily_power_plots_valid/
│   ├── Daily power comparison plots
│   └── daily_power_comparison_valid.pdf
└── power_change_comparison_both.csv
```

## `forecast_horizon_analysis.py`

Evaluates forecasting performance across the prediction horizon using the saved LSTM model and test dataset.

# Degradation Analysis

## File Structure

```text
├── degradation_analysis_new.py         # Reference surface and degradation decomposition
├── degradation_discrepancy_analysis.py # Smoothing and degradation error contributions
└── degradation_error_illustration.py  # Supporting degradation error illustrations
```

## `degradation_analysis_new.py`

Computes degradation metrics using a reference PCE surface constructed from the first 120 available dates and the 95th percentile PCE within the corresponding bins. The perovskite module area is set to 0.7 m².

The script decomposes daily energy losses into reversible and irreversible components for both measured and predicted power.

Main output files:

```text
pce_analysis_output_area_0.7/
├── aligned_df_0.7.parquet     # Full aligned DataFrame with PCE
├── aligned_df_0.7.csv         # CSV export of aligned data
├── daily_degradation_0.7.csv  # Daily degradation metrics
└── Reference surface and degradation plots
```

## `degradation_discrepancy_analysis.py`

Investigates the influence of power profile discrepancies on reversible and irreversible degradation estimates.

```text
├── analyse_daily_smoothness()          # Compares measured and predicted power smoothness
├── analyse_peak_preserving_smoothing() # Evaluates degradation after peak-preserving smoothing
└── analyse_degradation_contributions() # Separates energy and adjustment factor contributions
```

Execution:

```bash
python degradation_discrepancy_analysis.py --analysis all
```

Individual analyses can be executed using `daily-smoothness`, `peak-smoothing` or `contributions`.

Main output files:

```text
├── daily_power_with_reference/
├── daily_smoothness_comparison.csv
├── peak_preserving_smoothing_results.csv
├── peak_preserving_smoothing_comparison.png
├── peak_smoothing_*.png
└── all_test_days_analysis/
```

## `degradation_error_illustration.py`

Generates supporting illustrations for the reversible and irreversible degradation error analysis. The original source image and its configured path are required.

# Environmental Sensitivity Analysis

## File Structure

```text
├── environmental_correlation_analysis.py  # Overall Pearson correlation analysis
├── rolling_correlation_analysis.py        # Rolling Pearson correlation analysis
├── environmental_regression_analysis.py   # Multivariable regression and diagnostics
├── environmental_perturbation_analysis.py # Environmental input perturbation experiments
└── training_data_analysis.py             # Environmental relationships in training data
```

## `environmental_correlation_analysis.py`

Computes Pearson correlations between temperature, humidity, temperature–humidity interaction and the degradation components for measured and LSTM-predicted power.

Main output files:

```text
environmental_degradation_updated/
├── environmental_correlations.csv
├── measured_vs_lstm_agreement.csv
├── analysis_data.csv
└── Correlation comparison plots
```

## `rolling_correlation_analysis.py`

Computes rolling Pearson correlations using 30-, 45- and 60-day windows to investigate temporal variations in environmental relationships with degradation.

Main output files:

```text
rolling_environmental_correlation_extended/
├── daily_environmental_degradation_data.csv
├── rolling_correlations_all_windows.csv
├── rolling_curve_agreement.csv
├── window_length_sensitivity.csv
└── Rolling correlation plots
```

## `environmental_regression_analysis.py`

Performs multivariable regression to investigate environmental relationships with degradation while accounting for irradiance and module age. Models with and without the temperature–humidity interaction term are evaluated.

The script generates regression coefficients, model diagnostics, variance inflation factors and residual plots.

Requires `daily_environmental_degradation_data.csv` generated by `rolling_correlation_analysis.py`.

## `environmental_perturbation_analysis.py`

Performs environmental input perturbation experiments using the trained LSTM model. Temperature and humidity are perturbed in physical units, and the temperature–humidity interaction is recalculated.

The script also investigates temperature sensitivity separately across the historical, future and complete input sequences.

```text
├── MultiOutputLSTMModel
├── prepare()                         # Loads model, scalers and test sequences
├── predict()                         # Generates model predictions
├── humidity_units()                  # Determines humidity representation
├── perturb()                         # Applies environmental perturbations
├── save_heatmaps()                   # Generates sensitivity heatmaps
├── analyse_combined_perturbations()  # Combined temperature and humidity perturbations
└── analyse_temperature_regions()     # Historical, future and full sequence perturbations
```

Execution:

```bash
python environmental_perturbation_analysis.py --analysis all
```

Individual analyses can be executed using `combined` or `temperature-regions`.

Main output files:

```text
chapter9_physical_no_scaler_clip/
├── sensitivity_grid.csv
├── interaction_residuals.csv
├── P_perovskite_1_heatmap.png
├── P_perovskite_2_heatmap.png
└── run_metadata.json

chapter9_temperature_regions_no_scaler_clip/
├── temperature_region_sensitivity.csv
├── P_perovskite_1_temperature_regions.png
├── P_perovskite_2_temperature_regions.png
└── run_metadata.json
```

## `training_data_analysis.py`

Investigates temperature, humidity, irradiance and power relationships in the training dataset using Pearson and partial correlations under different measurement selection criteria.

```text
├── load_training_data()             # Loads and inverse-transforms training data
├── analyse_training_relationships() # Computes environmental and power correlations
└── analyse_filtered_correlations()  # Computes correlations under different filters
```

Execution:

```bash
python training_data_analysis.py --analysis all
```

Individual analyses can be executed using `relationships` or `filtered`.

Results are saved to:

```text
├── training_relationships/
└── chapter9_filtered_correlations/
```

# Running the Analysis Scripts

The analysis scripts use the saved datasets and trained model from the corresponding LSTM run.

The principal run directory used in this work is:

```text
lstm_run_2026_07_25_193610_150_epo_T_H_TH/
```

Update the dataset, model and output paths in the respective scripts before execution on another system.

The degradation analysis must be executed before analyses requiring the aligned and daily degradation datasets. The rolling correlation analysis must be executed before the environmental regression analysis if its input dataset is not already available.

Raw measurements, processed datasets, model checkpoints, fitted scalers, generated plots and InfluxDB credentials are excluded from the repository.

