from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ============================================================
# CONFIGURATION
# ============================================================
LOOKBACK = 48            # 48 steps × 5 min = 4 hours of history
TRAIN_FRACTION = 0.80    # Train on 80% of the series
TEST_FRACTION = 0.20     # Test on 20% of the series
FORECAST_HORIZON_MINUTES = 60  # Forecast 60 minutes ahead
FORECAST_HORIZON_STEPS = max(1, FORECAST_HORIZON_MINUTES // 5)
EPOCHS = 50
BATCH_SIZE = 64
LEARNING_RATE = 0.0001
PATIENCE = 12            # Early stopping patience
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print (DEVICE)

#np.random.seed(42)
#torch.manual_seed(42)
#
## ============================================================
## 1. LOAD & CLEAN DEXCOM DATA
## ============================================================
#script_dir = Path(__file__).resolve().parent
#candidate_paths = [
#    script_dir / 'participant_001.csv',
#    script_dir.parent / 'data' / 'raw' / 'participant_001.csv',
#    script_dir.parent / 'notebooks' / 'participant_001.csv',
#]
#
#data_path = next((path for path in candidate_paths if path.exists()), None)
#if data_path is None:
#    raise FileNotFoundError('Could not find participant_001.csv. Check the file name or location.')
#
#print(f'Loading data from: {data_path}')
#df = pd.read_csv(data_path)
#
## Support both the original Dexcom export column names and the cleaned workspace file
#timestamp_col = 'Timestamp (YYYY-MM-DDThh:mm:ss)' if 'Timestamp (YYYY-MM-DDThh:mm:ss)' in df.columns else 'Timestamp'
#glucose_col = 'Glucose Value (mg/dL)' if 'Glucose Value (mg/dL)' in df.columns else 'Value'
#
## Keep only Estimated Glucose Value (EGV) rows with valid readings
#glucose_df = df[df['Event Type'] == 'EGV'].copy()
#glucose_df = glucose_df[glucose_df[glucose_col].notna()].copy()
#
## Parse timestamps and sort
#glucose_df['timestamp'] = pd.to_datetime(glucose_df[timestamp_col])
#glucose_df = glucose_df.sort_values('timestamp')
#
## Resample to strict 5-minute grid (fills gaps like the 3-hour dropout in your data)
#glucose_df = glucose_df.set_index('timestamp')
#glucose_df = glucose_df[[glucose_col]].resample('5min').mean()
#glucose_df[glucose_col] = glucose_df[glucose_col].interpolate()
#glucose_df = glucose_df.dropna().reset_index()
#glucose_df.columns = ['timestamp', 'glucose']
#
## Extract numpy array
#data = glucose_df['glucose'].values.reshape(-1, 1)
#
## Add simple cyclical time-of-day features to help the model track daily patterns
#hours = glucose_df['timestamp'].dt.hour + glucose_df['timestamp'].dt.minute / 60.0
#sin_time = np.sin(2 * np.pi * hours / 24.0)
#cos_time = np.cos(2 * np.pi * hours / 24.0)
#feature_matrix = np.column_stack([data[:, 0], sin_time, cos_time])
#
## ============================================================
## 2. TEMPORAL TRAIN / TEST SPLIT
## ============================================================
#split_idx = int(len(data) * TRAIN_FRACTION)
#
## CRITICAL: Fit scaler ONLY on training data for the glucose channel
#scaler = MinMaxScaler(feature_range=(0, 1))
#train_data_raw = data[:split_idx]
#scaler.fit(train_data_raw)
#
## Transform the glucose channel and keep the time-of-day features as-is
#scaled_glucose = scaler.transform(data).reshape(-1)
#scaled_features = np.column_stack([scaled_glucose, sin_time, cos_time])
#scaled_train = scaled_features[:split_idx]
#scaled_test = scaled_features[split_idx:]
#
#print(f"Training points:   {split_idx}")
#print(f"Test points:       {len(data) - split_idx}")
#print(f"Forecast horizon:  {FORECAST_HORIZON_STEPS} steps = {FORECAST_HORIZON_STEPS*5/60:.0f} minutes")
#
## ============================================================
## 3. CREATE SEQUENCES (Sliding Window)
## ============================================================
#def create_sequences(dataset, lookback, horizon):
#    X, y = [], []
#    for i in range(lookback, len(dataset) - horizon + 1):
#        X.append(dataset[i-lookback:i])
#        y.append(dataset[i:i+horizon, 0])
#    return np.array(X), np.array(y)
#
#X_train_np, y_train_np = create_sequences(scaled_train, LOOKBACK, FORECAST_HORIZON_STEPS)
#
## Validation split (also temporal, from the END of train portion)
#val_fraction = 0.1
#val_size = int(len(X_train_np) * val_fraction)
#X_val_np = X_train_np[-val_size:]
#y_val_np = y_train_np[-val_size:]
#X_train_np = X_train_np[:-val_size]
#y_train_np = y_train_np[:-val_size]
#
## PyTorch tensors: (samples, timesteps, features)
#X_train = torch.tensor(X_train_np, dtype=torch.float32)
#y_train = torch.tensor(y_train_np, dtype=torch.float32)
#X_val   = torch.tensor(X_val_np,   dtype=torch.float32)
#y_val   = torch.tensor(y_val_np,   dtype=torch.float32)
#
#train_dataset = TensorDataset(X_train, y_train)
#train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
#
## ============================================================
## 4. LSTM MODEL DEFINITION
## ============================================================
#class GlucoseLSTM(nn.Module):
#    def __init__(self, input_size=3, hidden_size=128, num_layers=2, dropout=0.1, horizon=FORECAST_HORIZON_STEPS):
#        super(GlucoseLSTM, self).__init__()
#        self.lstm = nn.LSTM(
#            input_size=input_size,
#            hidden_size=hidden_size,
#            num_layers=num_layers,
#            dropout=dropout if num_layers > 1 else 0,
#            batch_first=True
#        )
#        self.dropout = nn.Dropout(dropout)
#        self.fc = nn.Linear(hidden_size, horizon)
#    
#    def forward(self, x):
#        out, _ = self.lstm(x)
#        out = out[:, -1, :]
#        out = self.dropout(out)
#        out = self.fc(out)
#        return out
#
#model = GlucoseLSTM().to(DEVICE)
#criterion = nn.MSELoss()
#optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
#scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)
#
## ============================================================
## 5. TRAINING WITH EARLY STOPPING
## ============================================================
#best_val_loss = float('inf')
#best_model_state = None
#
#for epoch in range(EPOCHS):
#    # --- Train ---
#    model.train()
#    epoch_losses = []
#    for batch_X, batch_y in train_loader:
#        batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
#        optimizer.zero_grad()
#        outputs = model(batch_X)
#        loss = criterion(outputs, batch_y)
#        loss.backward()
#        optimizer.step()
#        epoch_losses.append(loss.item())
#    
#    avg_train_loss = np.mean(epoch_losses)
#    
#    # --- Validate ---
#    model.eval()
#    with torch.no_grad():
#        val_loss = criterion(model(X_val.to(DEVICE)), y_val.to(DEVICE)).item()
#    
#    scheduler.step(val_loss)
#    
#    # --- Early stopping check ---
#    if val_loss < best_val_loss:
#        best_val_loss = val_loss
#        best_model_state = model.state_dict().copy()
#        patience_counter = 0
#    else:
#        patience_counter += 1
#    
#    if (epoch + 1) % 10 == 0:
#        print(f"Epoch [{epoch+1:2d}/{EPOCHS}]  Train: {avg_train_loss:.6f}  Val: {val_loss:.6f}")
#    
#    if patience_counter >= PATIENCE:
#        print(f"Early stop at epoch {epoch+1}")
#        break
#
## Restore best weights
#if best_model_state:
#    model.load_state_dict(best_model_state)
#
## ============================================================
## 6. SHORT-HORIZON TEST FORECAST
## ============================================================
#model.eval()
#
## Use the last known window from the training portion to predict the next horizon steps
#last_window = scaled_train[-LOOKBACK:].reshape(1, LOOKBACK, 3)
#current_seq = torch.tensor(last_window, dtype=torch.float32).to(DEVICE)
#
#forecast_steps = min(FORECAST_HORIZON_STEPS, len(scaled_test))
#
#with torch.no_grad():
#    pred = model(current_seq)
#    predictions = pred.squeeze(0).cpu().numpy()
#
## Inverse transform back to mg/dL
#predictions_inv = scaler.inverse_transform(predictions.reshape(-1, 1))
#
## ============================================================
## 7. PLOT & METRICS
## ============================================================
#train_time = np.arange(split_idx)
#test_time = np.arange(split_idx, split_idx + forecast_steps)
#
#plt.figure(figsize=(14, 6))
#
#plt.plot(train_time, data[:split_idx], color='steelblue', 
#         label='Train History', linewidth=1.0, alpha=0.9)
#plt.plot(test_time, data[split_idx:split_idx + forecast_steps], color='green', 
#         label='True Test Future', linewidth=2.0)
#plt.plot(test_time, predictions_inv, color='crimson', 
#         label='LSTM Prediction', linewidth=2.0, linestyle='--')
#plt.axvline(x=split_idx, color='black', linestyle=':', alpha=0.7, label='Train/Test Split')
#plt.axhspan(70, 180, alpha=0.05, color='green', label='Target Range (70-180)')
#plt.axhline(70, color='orange', linestyle='--', alpha=0.5)
#plt.axhline(180, color='orange', linestyle='--', alpha=0.5)
#
#plt.title(f'LSTM Glucose Forecast: {FORECAST_HORIZON_MINUTES}-Minute Horizon')
#plt.xlabel('Time Step (5-min intervals)')
#plt.ylabel('Glucose (mg/dL)')
#plt.legend(loc='upper left')
#plt.grid(True, alpha=0.3)
#plt.tight_layout()
#plt.show()
#
## Metrics on the short test horizon
#true_test = data[split_idx:split_idx + forecast_steps].reshape(-1)
#pred_test = predictions_inv.reshape(-1)
#rmse = np.sqrt(np.mean((true_test - pred_test) ** 2))
#mae  = np.mean(np.abs(true_test - pred_test))
#mape = np.mean(np.abs((true_test - pred_test) / true_test)) * 100
#
#print(f"RMSE: {rmse:.2f} mg/dL")
#print(f"MAE:  {mae:.2f} mg/dL")
#print(f"MAPE: {mape:.2f}%")
#print(f"Within ±15 mg/dL: {np.mean(np.abs(true_test - pred_test) <= 15)*100:.1f}%")