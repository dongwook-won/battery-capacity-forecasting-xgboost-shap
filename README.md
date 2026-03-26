# Predictive Maintenance: NASA Battery Capacity Forecasting

End-to-end predictive maintenance mini-system that demonstrates why **data leakage** happens in time-series ML, how to fix it with **chronological evaluation**, and how to improve robustness with **signal smoothing**, **physics-informed features**, and **SHAP explainability**.

## Overview

This repository uses the NASA battery dataset to predict battery **capacity** over future cycles. The project intentionally progresses from a leaky baseline (V1) to a production-style pipeline (V5) with strict chronological splitting and explainable AI.

## Tech Stack

- Python
- pandas, NumPy
- scikit-learn (metrics)
- XGBoost (`XGBRegressor`)
- Matplotlib (plots)
- SHAP (XAI)

## Project Structure

- `v1_battery_model.py`: Baseline with random split (intentionally leaky)
- `v2_chronological_split.py`: Fix leakage via chronological split (future prediction)
- `v3_signal_smoothing.py`: Moving-average smoothing to reduce capacity regeneration noise
- `v4_physics_features.py`: Physics-informed feature engineering + rolling history features
- `v5_explainable_ai_shap.py`: SHAP explanations to validate feature usage
- `nasa-battery-dataset/`: Raw dataset folder (ignored by default in `.gitignore`)
- `*_plot.png`, `v5_shap_plot.png`: Generated artifacts (ignored by default)

## Key Features

- **Leakage demonstration**: Shows how random splitting can produce suspiciously low error.
- **Chronological evaluation**: Forces the model to predict the true future, revealing real-world difficulty.
- **Signal smoothing**: Reduces capacity regeneration spikes to emphasize degradation trend.
- **Physics-informed features**: Proxies for internal resistance/heat dissipation:
  - `voltage_min`, `temp_max`, `voltage_range`
  - rolling history (`roll5`) to capture cumulative degradation
- **Explainable AI (SHAP)**: Summary plot to verify the model relies on physics-based signals.

## Quick Start

### 1) Create a virtual environment (recommended)

```bat
python -m venv .venv
.venv\Scripts\activate
```

### 2) Install dependencies

```bat
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 3) Prepare data

Place `nasa-battery-dataset/` in the repository root (same level as the scripts).  
Then run V1 once to generate `B0005.csv` automatically:

```bat
python v1_battery_model.py
```

### 4) Run each version

```bat
python v2_chronological_split.py
python v3_signal_smoothing.py
python v4_physics_features.py
python v5_explainable_ai_shap.py
```

## Results / Evaluation

The expected pattern is:

- **V1**: very low RMSE due to leakage (random split with shuffle)
- **V2**: error increases meaningfully when predicting future cycles
- **V3**: smoothing reduces noise but does not solve feature limitations
- **V4**: physics-informed + rolling history features improve stability/interpretability
- **V5**: SHAP confirms whether the model is actually using the engineered features

Logged metrics:
- `reports/results.txt`

Artifacts:
- `v1_plot.png`, `v2_plot.png`, `v3_plot.png`, `v4_plot.png`
- `v5_shap_plot.png`

