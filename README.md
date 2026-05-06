# Food Price Prediction (Notebook)

This repository contains a single Jupyter notebook: `Food_prediction_ML_.ipynb`.

## What the notebook does

- **Objective**: build a machine learning model capable of predicting food prices in a country experiencing a crisis.
- **Dataset described in the notebook**: World Food Programme (WFP) Price Database.
  - The notebook links to the WFP dataset resource page: `https://data.humdata.org/dataset/global-wfp-food-prices/resource/0f2ef8c4-353f-4af1-af97-9e48562ad5b1`
- **Scope used in the notebook**: Ukraine data, focusing on the **commodity `Rice`**.

## Files used / produced by the notebook

- **Input**: `wfp_food_prices_ukr.csv` (loaded with `pd.read_csv('wfp_food_prices_ukr.csv')`)
- **Generated intermediate file**: `Reindexed.csv` (written with `reindexed_df.to_csv('Reindexed.csv')` and used in later sections via `pd.read_csv("Reindexed.csv")`)

## Data preparation (as implemented)

From the Ukraine dataset, the notebook:

- Casts several columns to numeric (`usdprice`, `price`, `latitude`, `longitude`).
- Filters to **Rice**: `df_ukr_rice = df_ukr[df_ukr['commodity']=='Rice']...`
- Creates a `Date` column from `date` using `pd.to_datetime`.
- Builds a monthly reindexed time series and handles missing data via:
  - Forward fill: `usdprice_ffil`
  - Spline interpolation: `usdprice_Inter` (used later as the main modeled series)
- Engineers indicators/features including:
  - Lag features: `Lag_1`, `Lag_3`, `Lag_6` (from `usdprice_Inter`)
  - Rolling mean (window-based): `rolling_3_mean`
  - Expanding mean: `exp_mean`
  - Exponentially weighted moving average: `ewma`

## Modeling approach (as implemented)

The notebook uses regression models for **one-step-ahead** forecasting with walk-forward validation.

### Models compared

- **Naive Forecasting (Section 2)**:
  - Predicts using the **median of prior observations** using timeframes `[3, 6, 12]`.
- **Feed-forward neural network / MLP (Section 3)**:
  - Uses multiple lag observations as input (example described: `n_input = 6`).
- **LSTM models (Section 4)**:
  - Includes multiple LSTM architectures (single-layer “basic” and stacked “advanced” variants).
  - Includes a grid-search section over configurations of:
    - `n_input`, `n_nodes`, `n_epochs`, `n_batch`, `n_diff`
- **Additional experiments (Section 4.4)**:
  - **Data scaling** using `MinMaxScaler(feature_range=(0, 1))`
  - Using engineered indicators (`ewma`, `rolling_3_mean`) as the modeled series with the “best” LSTM experiment setup

## Reported results (RMSE)

These RMSE values are printed in the notebook outputs:

- **Naive forecasting**: `0.178 RMSE (+/- 0.000)`
- **MLP**: `0.085 RMSE (+/- 0.036)`
- **LSTM experiments (unscaled `usdprice_Inter`)**:
  - Experiment 1: `0.130 RMSE (+/- 0.002)`
  - Experiment 2: `0.129 RMSE (+/- 0.002)`
  - Experiment 3: `0.128 RMSE (+/- 0.002)`
- **LSTM with MinMax scaling (Section 4.4, `usdprice_Inter`)**:
  - Printed as: ` > 0.049` and `0.048829432874979296`
- **LSTM using engineered indicators (Section 4.4)**:
  - Using `ewma`: `LSTM: 0.102 RMSE (+/- 0.006)`
  - Using `rolling_3_mean`: `LSTM: 0.108 RMSE (+/- 0.007)`

## How to run

1. Put `wfp_food_prices_ukr.csv` in the repository root (same directory as the notebook).
2. Open and run `Final_ML_Behi.ipynb` in Jupyter.
3. The notebook will create `Reindexed.csv`, and later cells will read it back.

## Libraries installed/used in the notebook

The notebook installs (via `pip`) and/or imports packages including:

- `pandas`
- `matplotlib`, `seaborn`, `plotly`
- `scikit-learn` (including `MinMaxScaler`)
- `tensorflow` / `keras`
- `torch`
- `prophet`
- `scikeras`
- `nbformat`