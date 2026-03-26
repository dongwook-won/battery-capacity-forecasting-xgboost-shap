import math
import os

import matplotlib.pyplot as plt
import pandas as pd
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

    required_cols = {"cycle", "voltage_measured", "current_measured", "temperature_measured", "capacity"}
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

    # Physics-informed per-cycle aggregation.
    # - voltage_min: proxy for voltage drop as internal resistance increases (V = I*R)
    # - temp_max: proxy for heat dissipation increase (P = I^2 * R)
    # - voltage_range: max - min voltage within the cycle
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

    # Target smoothing (same as V3): moving average window=5.
    window = 5
    grouped["smoothed_capacity"] = grouped["capacity"].rolling(window=window, min_periods=1).mean()

    # Rolling "history" features over the past 5 cycles to capture cumulative degradation trend.
    grouped["voltage_min_roll5"] = grouped["voltage_min"].rolling(window=window, min_periods=window).mean()
    grouped["temp_max_roll5"] = grouped["temp_max"].rolling(window=window, min_periods=window).mean()

    # Drop rows that cannot be computed due to rolling history features.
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

    print("V4 Battery Capacity Regression (Physics-Informed Features + Chronological Split)")
    print(f"Rows used: {n} (after rolling feature NaN drops)")
    print(f"Target: smoothed_capacity (moving average window={window})")
    print(
        "Train cycles: "
        f"{int(train_df['cycle'].min())}..{int(train_df['cycle'].max())} "
        f"({len(train_df)} rows)"
    )
    print(
        "Test cycles:  "
        f"{int(test_df['cycle'].min())}..{int(test_df['cycle'].max())} "
        f"({len(test_df)} rows)"
    )
    print(f"RMSE (smoothed): {rmse:.6f}")
    print(f"MAE  (smoothed): {mae:.6f}")

    cycles_test = test_df["cycle"].to_numpy()

    plt.figure(figsize=(11, 6))
    plt.plot(
        cycles_test,
        y_test.to_numpy(),
        linewidth=2.5,
        label="Smoothed Actual Capacity",
    )
    plt.plot(
        cycles_test,
        y_pred,
        linestyle="--",
        linewidth=2.5,
        label="Predicted Capacity",
    )
    plt.title("Physics-Informed Features for Future Capacity Prediction (V4)")
    plt.xlabel("Cycle (Chronological)")
    plt.ylabel("Capacity")
    plt.legend()
    plt.tight_layout()

    out_path = "v4_plot.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved plot to: {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()

