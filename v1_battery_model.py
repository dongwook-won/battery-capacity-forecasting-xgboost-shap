import os
import math

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def _build_b0005_from_nasa_dataset(out_path: str) -> str:
    """
    Build a B0005.csv-style table from the NASA Battery Dataset layout:
    - metadata at: nasa-battery-dataset/metadata.csv
    - per-test time series at: nasa-battery-dataset/data/<filename>.csv

    The generated file will contain:
      cycle, voltage_measured, current_measured, temperature_measured, capacity

    Notes:
    - We use discharge records only (where Capacity is present).
    - We aggregate each discharge time series into simple mean features.
    - 'cycle' is derived from test_id (an integer in metadata.csv).
    """
    meta_path = os.path.join("nasa-battery-dataset", "metadata.csv")
    data_dir = os.path.join("nasa-battery-dataset", "data")

    if not os.path.exists(meta_path) or not os.path.isdir(data_dir):
        raise FileNotFoundError(
            "B0005.csv is missing, and the fallback dataset layout was not found.\n"
            f"Expected: '{meta_path}' and directory '{data_dir}'."
        )

    meta = pd.read_csv(meta_path)
    meta = _normalize_columns(meta)

    required_meta_cols = {"type", "battery_id", "test_id", "filename", "capacity"}
    if not required_meta_cols.issubset(set(meta.columns)):
        raise ValueError(
            "metadata.csv is missing required columns.\n"
            f"Required: {sorted(required_meta_cols)}\n"
            f"Available: {sorted(meta.columns)}"
        )

    m = meta.copy()
    m["type"] = m["type"].astype(str).str.strip().str.lower()
    m["battery_id"] = m["battery_id"].astype(str).str.strip()

    # Discharge rows typically contain Capacity values.
    m = m[(m["battery_id"] == "B0005") & (m["type"] == "discharge")].copy()
    m = m.dropna(subset=["capacity", "filename", "test_id"])

    if m.empty:
        raise ValueError(
            "Could not find any discharge rows for battery_id='B0005' with non-null Capacity in metadata.csv."
        )

    rows = []
    for _, r in m.iterrows():
        fname = str(r["filename"]).strip()
        fpath = os.path.join(data_dir, fname)
        if not os.path.exists(fpath):
            continue

        ts = pd.read_csv(fpath)
        ts = _normalize_columns(ts)

        needed_ts = {"voltage_measured", "current_measured", "temperature_measured"}
        if not needed_ts.issubset(set(ts.columns)):
            continue

        ts = ts.dropna(subset=list(needed_ts))
        if ts.empty:
            continue

        rows.append(
            {
                "cycle": int(r["test_id"]),
                "voltage_measured": float(ts["voltage_measured"].mean()),
                "current_measured": float(ts["current_measured"].mean()),
                "temperature_measured": float(ts["temperature_measured"].mean()),
                "capacity": float(r["capacity"]),
            }
        )

    if not rows:
        raise ValueError(
            "Failed to build B0005.csv from the dataset layout. "
            "No usable discharge time series files were found or parsed."
        )

    out_df = pd.DataFrame(rows).sort_values("cycle").reset_index(drop=True)
    out_df.to_csv(out_path, index=False)
    return out_path


def main() -> None:
    data_path = "B0005.csv"

    if not os.path.exists(data_path):
        print(
            f"'{data_path}' was not found in: {os.getcwd()}\n"
            "Attempting to build it from 'nasa-battery-dataset/metadata.csv' and 'nasa-battery-dataset/data/'..."
        )
        built_path = _build_b0005_from_nasa_dataset(data_path)
        print(f"Built dataset file: {os.path.abspath(built_path)}")

    df = pd.read_csv(data_path)
    df = _normalize_columns(df)

    feature_cols = [
        "cycle",
        "voltage_measured",
        "current_measured",
        "temperature_measured",
    ]
    target_col = "capacity"

    missing = [c for c in feature_cols + [target_col] if c not in df.columns]
    if missing:
        preview_cols = ", ".join(df.columns[:50])
        raise ValueError(
            "Missing required columns in B0005.csv.\n"
            f"Missing: {missing}\n"
            f"Available columns (first 50): {preview_cols}"
        )

    X = df[feature_cols].copy()
    y = df[target_col].copy()

    # Drop rows with missing values in required fields.
    model_df = pd.concat([X, y], axis=1).dropna()
    X = model_df[feature_cols]
    y = model_df[target_col]

    # V1 baseline: intentionally use random split with shuffle=True
    # to demonstrate the data leakage trap for time/cycle-ordered data.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        shuffle=True,
        random_state=42,
    )

    model = XGBRegressor(
        n_estimators=10,  # "10 epochs" requirement
        random_state=42,
        objective="reg:squarederror",
        n_jobs=-1,
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    rmse = math.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)

    print("V1 Battery Capacity Regression (XGBoost)")
    print(f"Rows used: {len(model_df)} (after dropping NaNs)")
    print(f"Train rows: {len(X_train)} | Test rows: {len(X_test)}")
    print(f"RMSE: {rmse:.6f}")
    print(f"MAE:  {mae:.6f}")

    plt.figure(figsize=(8, 6))
    plt.scatter(y_test, y_pred, alpha=0.6, edgecolor="none")

    min_val = float(min(y_test.min(), y_pred.min()))
    max_val = float(max(y_test.max(), y_pred.max()))
    plt.plot([min_val, max_val], [min_val, max_val], linestyle="--", linewidth=2)

    plt.title("Actual vs. Predicted Capacity (V1 Baseline)")
    plt.xlabel("Actual Capacity")
    plt.ylabel("Predicted Capacity")
    plt.tight_layout()

    out_path = "v1_plot.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved plot to: {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()
