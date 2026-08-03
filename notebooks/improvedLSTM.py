"""Enhanced LSTM pipeline for participant 001 using the full feature set.

Procedure:
1. Load the participant-001 tables from the zip archive.
2. Align all features onto a common 5-minute time grid.
3. Engineer time-based and lag-based features.
4. Create supervised sequences for LSTM training.
5. Train/validate/test the model.
6. Report accuracy metrics (MAE, RMSE, MAPE, R2) so they can be compared
   with the previous single-feature or simpler model.

Important: this file only defines the full procedure and training code.
It does not execute the training loop when imported.
"""

from __future__ import annotations

import copy
import io
import math
import warnings
import zipfile
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parent.parent
ZIP_PATH = ROOT / "data" / "raw" / "big_ideas_lab.zip"
DATA_DIR = "big-ideas-lab-glycemic-variability-and-wearable-device-data-1.1.3"
PARTICIPANT = "001"

LOOKBACK = 24  # 24 steps -> 2 hours at 5-minute sampling
HORIZON = 1    # 1 step ahead -> 5 minutes ahead
BATCH_SIZE = 32
EPOCHS = 40
LEARNING_RATE = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
RUN_TRAINING = False  # set to True only when you want to train the model
PREVIEW_ONLY = True  # skip heavy data loading and preprocessing for model-info inspection


def read_csv_from_zip(zip_path: Path, member_path: str) -> pd.DataFrame:
    """Read a CSV file directly from the repository zip archive."""
    with zipfile.ZipFile(zip_path) as z:
        with z.open(member_path) as f:
            return pd.read_csv(io.BytesIO(f.read()), low_memory=False)


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Strip whitespace from column names and keep them consistent."""
    df = df.copy()
    df.columns = [col.strip() for col in df.columns]
    return df


def load_feature_frame() -> pd.DataFrame:
    """Build one long feature table for participant 001 using all available tables."""
    # 1) CGM / glucose target and events
    dexcom = read_csv_from_zip(ZIP_PATH, f"{DATA_DIR}/{PARTICIPANT}/Dexcom_{PARTICIPANT}.csv")
    dexcom = clean_column_names(dexcom)
    dexcom = dexcom.rename(
        columns={
            "Timestamp (YYYY-MM-DDThh:mm:ss)": "Timestamp",
            "Glucose Value (mg/dL)": "glucose",
            "Glucose Rate of Change (mg/dL/min)": "glucose_rate_of_change",
            "Insulin Value (u)": "insulin",
            "Carb Value (grams)": "carbs",
        }
    )
    dexcom["Timestamp"] = pd.to_datetime(dexcom["Timestamp"], errors="coerce")
    dexcom = dexcom.dropna(subset=["Timestamp"]).sort_values("Timestamp")
    dexcom = dexcom.set_index("Timestamp")[["glucose", "glucose_rate_of_change", "insulin", "carbs"]]
    dexcom = dexcom.resample("5min").mean().interpolate(method="time", limit_direction="both")

    # 2) Wearable signals: resample to the same 5-minute grid
    wearable_frames = []
    wearable_members = [
        ("ACC_001.csv", ["acc_x", "acc_y", "acc_z"]),
        ("BVP_001.csv", ["bvp"]),
        ("EDA_001.csv", ["eda"]),
        ("HR_001.csv", ["hr"]),
        ("IBI_001.csv", ["ibi"]),
        ("TEMP_001.csv", ["temp"]),
    ]

    for member_name, expected_cols in wearable_members:
        df = read_csv_from_zip(ZIP_PATH, f"{DATA_DIR}/{PARTICIPANT}/{member_name}")
        df = clean_column_names(df)
        if "datetime" in df.columns:
            ts_col = "datetime"
        elif "Timestamp" in df.columns:
            ts_col = "Timestamp"
        else:
            continue

        df[ts_col] = pd.to_datetime(df[ts_col], errors="coerce")
        df = df.dropna(subset=[ts_col]).sort_values(ts_col)
        df = df.set_index(ts_col)
        numeric_cols = [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])]
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df[[c for c in numeric_cols if c in expected_cols or c.strip() in expected_cols]]
        if df.empty:
            continue
        df = df.resample("5min").mean().interpolate(method="time", limit_direction="both")
        wearable_frames.append(df)

    # 3) Meal / nutrition information
    food = read_csv_from_zip(ZIP_PATH, f"{DATA_DIR}/{PARTICIPANT}/Food_Log_{PARTICIPANT}.csv")
    food = clean_column_names(food)
    if {"date", "time"}.issubset(food.columns):
        food["datetime"] = pd.to_datetime(food["date"].astype(str) + " " + food["time"].astype(str), errors="coerce")
        food = food.dropna(subset=["datetime"]).sort_values("datetime")
        food = food.set_index("datetime")
        meal_features = food[["calorie", "total_carb", "protein", "total_fat", "sugar"]].copy()
        meal_features = meal_features.resample("5min").sum().fillna(0)
    else:
        meal_features = pd.DataFrame(index=dexcom.index)
        meal_features["calorie"] = 0.0
        meal_features["total_carb"] = 0.0
        meal_features["protein"] = 0.0
        meal_features["total_fat"] = 0.0
        meal_features["sugar"] = 0.0

    # 4) Merge everything onto one shared 5-minute frame
    feature_frame = dexcom.copy()
    for wf in wearable_frames:
        feature_frame = feature_frame.join(wf, how="left")

    feature_frame = feature_frame.join(meal_features, how="left")

    # Add simple calendar features to capture time-of-day and seasonal patterns
    feature_frame.index.name = "Timestamp"
    feature_frame["hour_sin"] = np.sin(2 * np.pi * feature_frame.index.hour / 24.0)
    feature_frame["hour_cos"] = np.cos(2 * np.pi * feature_frame.index.hour / 24.0)
    feature_frame["day_of_week"] = feature_frame.index.dayofweek

    # Fill missing values conservatively
    feature_frame = feature_frame.fillna(method="ffill").fillna(method="bfill")
    feature_frame[["insulin", "carbs", "calorie", "total_carb", "protein", "total_fat", "sugar"]] = feature_frame[
        ["insulin", "carbs", "calorie", "total_carb", "protein", "total_fat", "sugar"]
    ].fillna(0)

    return feature_frame


def create_sequences(X: np.ndarray, y: np.ndarray, lookback: int, horizon: int) -> Tuple[np.ndarray, np.ndarray]:
    """Create sliding-window samples for the LSTM model."""
    samples, targets = [], []
    for i in range(0, len(X) - lookback - horizon + 1):
        window = X[i : i + lookback]
        target = y[i + lookback : i + lookback + horizon]
        if target.shape[0] == horizon:
            samples.append(window)
            targets.append(target)
    return np.asarray(samples, dtype=np.float32), np.asarray(targets, dtype=np.float32)


class GlucoseLSTM(nn.Module):
    """A simple but effective LSTM regressor for multivariate glucose forecasting."""

    def __init__(self, input_size: int, hidden_size: int = 64, num_layers: int = 2, dropout: float = 0.2):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        return self.fc(out)


def scale_features(train: np.ndarray, val: np.ndarray, test: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler]:
    """Scale all input features using train-set statistics only."""
    scaler = StandardScaler()
    train_flat = train.reshape(-1, train.shape[-1])
    val_flat = val.reshape(-1, val.shape[-1])
    test_flat = test.reshape(-1, test.shape[-1])

    train_scaled = scaler.fit_transform(train_flat).reshape(train.shape)
    val_scaled = scaler.transform(val_flat).reshape(val.shape)
    test_scaled = scaler.transform(test_flat).reshape(test.shape)
    return train_scaled, val_scaled, test_scaled, scaler


def train_model(train_loader: DataLoader, val_loader: DataLoader, input_size: int) -> GlucoseLSTM:
    """Train the model and keep the best validation checkpoint."""
    model = GlucoseLSTM(input_size=input_size).to(DEVICE)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    best_state = None
    best_val_loss = float("inf")

    for _ in range(EPOCHS):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            optimizer.zero_grad()
            preds = model(xb)
            loss = criterion(preds, yb)
            loss.backward()
            optimizer.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(DEVICE)
                yb = yb.to(DEVICE)
                preds = model(xb)
                val_losses.append(criterion(preds, yb).item())

        val_loss = float(np.mean(val_losses))
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = copy.deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Return a full set of regression metrics."""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / np.maximum(np.abs(y_true), 1e-6))) * 100.0
    r2 = r2_score(y_true, y_pred)
    mse = mean_squared_error(y_true, y_pred)
    return {"mae": float(mae), "rmse": float(rmse), "mape": float(mape), "r2": float(r2), "mse": float(mse)}


def evaluate_model(model: GlucoseLSTM, loader: DataLoader) -> Tuple[np.ndarray, np.ndarray]:
    """Generate predictions for a dataset loader."""
    model.eval()
    preds_list, y_list = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)
            preds = model(xb).cpu().numpy().reshape(-1)
            targets = yb.cpu().numpy().reshape(-1)
            preds_list.append(preds)
            y_list.append(targets)
    return np.concatenate(y_list), np.concatenate(preds_list)


def prepare_training_data(feature_frame: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, DataLoader, DataLoader, DataLoader, List[str]]:
    """Prepare X/y matrices and train/val/test splits from the engineered features."""
    feature_frame = feature_frame.copy()
    feature_frame["target"] = feature_frame["glucose"].shift(-HORIZON)
    feature_frame = feature_frame.dropna()

    feature_columns = [c for c in feature_frame.columns if c != "target"]
    X = feature_frame[feature_columns].to_numpy(dtype=np.float32)
    y = feature_frame["target"].to_numpy(dtype=np.float32)

    # Create sequences
    X_seq, y_seq = create_sequences(X, y, lookback=LOOKBACK, horizon=HORIZON)

    split_1 = int(0.70 * len(X_seq))
    split_2 = int(0.85 * len(X_seq))

    X_train, X_val, X_test = X_seq[:split_1], X_seq[split_1:split_2], X_seq[split_2:]
    y_train, y_val, y_test = y_seq[:split_1], y_seq[split_1:split_2], y_seq[split_2:]

    # Scale using train-set statistics only
    X_train_scaled, X_val_scaled, X_test_scaled, _ = scale_features(X_train, X_val, X_test)

    train_dataset = TensorDataset(
        torch.tensor(X_train_scaled, dtype=torch.float32),
        torch.tensor(y_train.reshape(-1, 1), dtype=torch.float32),
    )
    val_dataset = TensorDataset(
        torch.tensor(X_val_scaled, dtype=torch.float32),
        torch.tensor(y_val.reshape(-1, 1), dtype=torch.float32),
    )
    test_dataset = TensorDataset(
        torch.tensor(X_test_scaled, dtype=torch.float32),
        torch.tensor(y_test.reshape(-1, 1), dtype=torch.float32),
    )

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

    return X_train_scaled, X_val_scaled, X_test_scaled, y_train, y_val, y_test, train_loader, val_loader, test_loader, feature_columns


def print_model_summary(model: GlucoseLSTM, input_size: int) -> None:
    """Print a compact torchinfo-style summary of the model architecture and parameters."""
    print("\nModel summary")
    print("-" * 60)
    print(f"Device: {DEVICE}")
    print(f"Input size: {input_size}")
    print(f"Hidden size: {model.lstm.hidden_size}")
    print(f"Number of layers: {model.lstm.num_layers}")
    print(f"Dropout: {model.dropout.p}")
    print("\nParameter counts:")
    total_params = 0
    for name, param in model.named_parameters():
        param_count = param.numel()
        total_params += param_count
        print(f"- {name}: {param_count}")
    print(f"\nTotal trainable parameters: {total_params}")
    print("-" * 60)


def run_experiment(previous_metrics: Dict[str, float] | None = None) -> Dict[str, Dict[str, float]]:
    """Run the full experiment and return the training metrics."""
    print("\nPreview mode enabled: skipping heavy data loading and preprocessing.")
    print("The script will only print the model information for now.")

    if PREVIEW_ONLY:
        model = GlucoseLSTM(input_size=1).to(DEVICE)
        print_model_summary(model, input_size=1)
        print("\nPreview-only mode: no training, no full feature preprocessing, and no large CSV parsing were performed.")
        print("Set RUN_TRAINING = True and PREVIEW_ONLY = False if you want the full experiment.")
        return {
            "train": {},
            "validation": {},
            "test": {},
        }

    feature_frame = load_feature_frame()
    (
        _x_train,
        _x_val,
        _x_test,
        y_train,
        y_val,
        y_test,
        train_loader,
        val_loader,
        test_loader,
        feature_columns,
    ) = prepare_training_data(feature_frame)

    model = GlucoseLSTM(input_size=len(feature_columns)).to(DEVICE)
    print_model_summary(model, input_size=len(feature_columns))

    print("\nTraining is currently disabled.")
    print("Set RUN_TRAINING = True at the top of the file to begin training.")
    if not RUN_TRAINING:
        print("Training skipped. Review the model summary above and decide whether to proceed.")
        return {
            "train": {},
            "validation": {},
            "test": {},
        }

    # Training block is intentionally unreachable while RUN_TRAINING is False.
    model = train_model(train_loader, val_loader, input_size=len(feature_columns))

    y_true_test, y_pred_test = evaluate_model(model, test_loader)
    test_metrics = compute_metrics(y_true_test, y_pred_test)

    y_true_val, y_pred_val = evaluate_model(model, val_loader)
    val_metrics = compute_metrics(y_true_val, y_pred_val)

    y_true_train, y_pred_train = evaluate_model(model, train_loader)
    train_metrics = compute_metrics(y_true_train, y_pred_train)

    results = {
        "train": train_metrics,
        "validation": val_metrics,
        "test": test_metrics,
    }

    print("\nEnhanced LSTM experiment complete")
    print("Feature columns used:")
    for col in feature_columns:
        print(f"- {col}")
    print("\nAccuracy metrics (test set):")
    for key, value in test_metrics.items():
        print(f"{key}: {value:.4f}")

    if previous_metrics is not None:
        print("\nComparison vs previous model:")
        for key in test_metrics:
            improvement = test_metrics[key] - previous_metrics.get(key, float("nan"))
            if math.isnan(improvement):
                continue
            print(f"{key}: {improvement:+.4f}")

    return results


if __name__ == "__main__":
    # Example usage:
    # previous_metrics = {"mae": 18.4, "rmse": 23.1, "mape": 15.2, "r2": 0.62, "mse": 534.0}
    # run_experiment(previous_metrics=previous_metrics)
    run_experiment(previous_metrics=None)
