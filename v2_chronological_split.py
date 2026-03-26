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

    model_df = df[feature_cols + [target_col]].dropna().copy()
    model_df["cycle"] = pd.to_numeric(model_df["cycle"], errors="coerce")
    model_df = model_df.dropna(subset=["cycle"])
    model_df["cycle"] = model_df["cycle"].astype(int)

    model_df = model_df.sort_values("cycle").reset_index(drop=True)

    n = len(model_df)
    if n < 10:
        raise ValueError(f"Not enough rows after preprocessing: {n}")

    split_idx = int(math.floor(n * 0.7))
    split_idx = max(1, min(split_idx, n - 1))

    train_df = model_df.iloc[:split_idx].copy()
    test_df = model_df.iloc[split_idx:].copy()

    X_train = train_df[feature_cols]
    y_train = train_df[target_col]
    X_test = test_df[feature_cols]
    y_test = test_df[target_col]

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

    print("V2 Battery Capacity Regression (Chronological Split, No Shuffle)")
    print(f"Rows used: {n} (after dropping NaNs)")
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
    print(f"RMSE: {rmse:.6f}")
    print(f"MAE:  {mae:.6f}")

    cycles = test_df["cycle"].to_numpy()

    plt.figure(figsize=(10, 6))
    plt.plot(cycles, y_test.to_numpy(), label="Actual", linewidth=2)
    plt.plot(cycles, y_pred, label="Predicted", linewidth=2)
    plt.title("Capacity Over Future Cycles (V2 Chronological Split)")
    plt.xlabel("Cycle (Chronological)")
    plt.ylabel("Capacity")
    plt.legend()
    plt.tight_layout()

    out_path = "v2_plot.png"
    plt.savefig(out_path, dpi=150)
    print(f"Saved plot to: {os.path.abspath(out_path)}")


if __name__ == "__main__":
    main()

