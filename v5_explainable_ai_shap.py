import math
import os

import matplotlib.pyplot as plt
import pandas as pd
import shap
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip().lower() for c in df.columns]
    return df


def main() -> None:
    data_path = "B0005.csv"
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Could not find '{data_path}' in the current directory: {os.getcwd()}\n"
            "Run v1_battery_model.py once to auto-generate B0005.csv, or place B0005.csv next to this script."
        )

    df = pd.read_csv(data_path)
    df = _normalize_columns(df)

    required_cols = {
        "cycle",
        "voltage_measured",
        "current_measured",
        "temperature_measured",
        "capacity",
    }
    missing = sorted(list(required_cols - set(df.columns)))
    if missing:
        preview_cols = ", ".join(df.columns[:50])
        raise ValueError(
            "Missing required columns in B0005.csv.\n"
            f"Missing: {missing}\n"
            f"Available columns (first 50): {preview_cols}"
        )

    df = df[list(required_cols)].copy()
    df["cycle"] = pd.to_numeric(df["cycle"], errors="coerce")
    df = df.dropna(subset=["cycle"])
    df["cycle"] = df["cycle"].astype(int)

    for c in ["voltage_measured", "current_measured", "temperature_measured", "capacity"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df = df.dropna()

    grouped = (
        df.groupby("cycle", as_index=False)
        .agg(
            voltage_min=("voltage_measured", "min"),
            voltage_max=("voltage_measured", "max"),
            temp_max=("temperature_measured", "max"),
            capacity=("capacity", "mean"),
        )
        .sort_values("cycle")
        .reset_index(drop=True)
    )
    grouped["voltage_range"] = grouped["voltage_max"] - grouped["voltage_min"]

    window = 5
    grouped["smoothed_capacity"] = grouped["capacity"].rolling(window=window, min_periods=1).mean()
    grouped["voltage_min_roll5"] = grouped["voltage_min"].rolling(window=window, min_periods=window).mean()
    grouped["temp_max_roll5"] = grouped["temp_max"].rolling(window=window, min_periods=window).mean()

    model_df = grouped.dropna().reset_index(drop=True)

    n = len(model_df)
    if n < 10:
        raise ValueError(f"Not enough rows after preprocessing: {n}")

    split_idx = int(math.floor(n * 0.7))
    split_idx = max(1, min(split_idx, n - 1))

    train_df = model_df.iloc[:split_idx].copy()
    test_df = model_df.iloc[split_idx:].copy()

    feature_cols = [
        "cycle",
        "voltage_min",
        "temp_max",
        "voltage_range",
        "voltage_min_roll5",
        "temp_max_roll5",
    ]

    X_train = train_df[feature_cols]
    y_train = train_df["smoothed_capacity"]
    X_test = test_df[feature_cols]
    y_test = test_df["smoothed_capacity"]

    model = XGBRegressor(
        n_estimators=10,
        random_state=42,
        objective="reg:squarederror",
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    rmse = math.sqrt(mean_squared_error(y_test, y_pred))
    mae = mean_absolute_error(y_test, y_pred)

    print("V5 Battery Capacity Regression (Physics Features + SHAP Explainability)")
    print(f"Rows used: {n} (after rolling feature NaN drops)")
    print(f"Target: smoothed_capacity (moving average window={window})")
    print(f"RMSE (smoothed): {rmse:.6f}")
    print(f"MAE  (smoothed): {mae:.6f}")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_test)

    plt.figure(figsize=(11, 7))
    shap.summary_plot(
        shap_values,
        X_test,
        show=False,
        plot_size=None,
    )
    plt.tight_layout()

    out_path = "v5_shap_plot.png"
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    print(f"Saved SHAP summary plot to: {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()

