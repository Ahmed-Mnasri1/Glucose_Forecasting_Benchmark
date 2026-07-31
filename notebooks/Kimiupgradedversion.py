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
HIDDEN_FRACTION = 0.15   # Hide last 15% (~43 hours) from model
EPOCHS = 40
BATCH_SIZE = 64
LEARNING_RATE = 0.001
PATIENCE = 8             # Early stopping patience
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ============================================================
# 1. LOAD & CLEAN DEXCOM DATA
# ============================================================
script_dir = Path(__file__).resolve().parent
candidate_paths = [
    script_dir / 'participant_001.csv',
    script_dir.parent / 'data' / 'raw' / 'participant_001.csv',
    script_dir.parent / 'notebooks' / 'participant_001.csv',
]

data_path = next((path for path in candidate_paths if path.exists()), None)
if data_path is None:
    raise FileNotFoundError('Could not find participant_001.csv. Check the file name or location.')

print(f'Loading data from: {data_path}')
df = pd.read_csv(data_path)

# Support both the original Dexcom export column names and the cleaned workspace file
timestamp_col = 'Timestamp (YYYY-MM-DDThh:mm:ss)' if 'Timestamp (YYYY-MM-DDThh:mm:ss)' in df.columns else 'Timestamp'
glucose_col = 'Glucose Value (mg/dL)' if 'Glucose Value (mg/dL)' in df.columns else 'Value'

# Keep only Estimated Glucose Value (EGV) rows with valid readings
glucose_df = df[df['Event Type'] == 'EGV'].copy()
glucose_df = glucose_df[glucose_df[glucose_col].notna()].copy()

# Parse timestamps and sort
glucose_df['timestamp'] = pd.to_datetime(glucose_df[timestamp_col])
glucose_df = glucose_df.sort_values('timestamp')

# Resample to strict 5-minute grid (fills gaps like the 3-hour dropout in your data)
glucose_df = glucose_df.set_index('timestamp')
glucose_df = glucose_df[[glucose_col]].resample('5min').mean()
glucose_df[glucose_col] = glucose_df[glucose_col].interpolate()
glucose_df = glucose_df.dropna().reset_index()
glucose_df.columns = ['timestamp', 'glucose']

# Extract numpy array
data = glucose_df['glucose'].values.reshape(-1, 1)

# ============================================================
# 2. TEMPORAL TRAIN / TEST SPLIT
# ============================================================
split_idx = int(len(data) * (1 - HIDDEN_FRACTION))

# CRITICAL: Fit scaler ONLY on training data
scaler = MinMaxScaler(feature_range=(0, 1))
train_data_raw = data[:split_idx]
scaler.fit(train_data_raw)

# Transform full series
scaled_full = scaler.transform(data)
scaled_train = scaled_full[:split_idx]

print(f"Training points:   {split_idx}")
print(f"Hidden future:     {len(data) - split_idx} steps = {(len(data)-split_idx)*5/60:.1f} hours")

# ============================================================
# 3. CREATE SEQUENCES (Sliding Window)
# ============================================================
def create_sequences(dataset, lookback):
    X, y = [], []
    for i in range(lookback, len(dataset)):
        X.append(dataset[i-lookback:i, 0])
        y.append(dataset[i, 0])
    return np.array(X), np.array(y)

X_train_np, y_train_np = create_sequences(scaled_train, LOOKBACK)

# Validation split (also temporal, from the END of train portion)
val_fraction = 0.1
val_size = int(len(X_train_np) * val_fraction)
X_val_np = X_train_np[-val_size:]
y_val_np = y_train_np[-val_size:]
X_train_np = X_train_np[:-val_size]
y_train_np = y_train_np[:-val_size]

# PyTorch tensors: (samples, timesteps, features)
X_train = torch.tensor(X_train_np, dtype=torch.float32).unsqueeze(-1)
y_train = torch.tensor(y_train_np, dtype=torch.float32).unsqueeze(-1)
X_val   = torch.tensor(X_val_np,   dtype=torch.float32).unsqueeze(-1)
y_val   = torch.tensor(y_val_np,   dtype=torch.float32).unsqueeze(-1)

train_dataset = TensorDataset(X_train, y_train)
train_loader  = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

# ============================================================
# 4. LSTM MODEL DEFINITION
# ============================================================
class GlucoseLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, dropout=0.2):
        super(GlucoseLSTM, self).__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_size, 32)
        self.fc2 = nn.Linear(32, 1)
    
    def forward(self, x):
        out, _ = self.lstm(x)        # out: (batch, seq_len, hidden)
        out = out[:, -1, :]          # Take last timestep only
        out = self.dropout(out)
        out = self.fc1(out)
        out = self.fc2(out)
        return out

model = GlucoseLSTM().to(DEVICE)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=5, factor=0.5)

# ============================================================
# 5. TRAINING WITH EARLY STOPPING
# ============================================================
best_val_loss = float('inf')
best_model_state = None

for epoch in range(EPOCHS):
    # --- Train ---
    model.train()
    epoch_losses = []
    for batch_X, batch_y in train_loader:
        batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        epoch_losses.append(loss.item())
    
    avg_train_loss = np.mean(epoch_losses)
    
    # --- Validate ---
    model.eval()
    with torch.no_grad():
        val_loss = criterion(model(X_val.to(DEVICE)), y_val.to(DEVICE)).item()
    
    scheduler.step(val_loss)
    
    # --- Early stopping check ---
    if val_loss < best_val_loss:
        best_val_loss = val_loss
        best_model_state = model.state_dict().copy()
        patience_counter = 0
    else:
        patience_counter += 1
    
    if (epoch + 1) % 10 == 0:
        print(f"Epoch [{epoch+1:2d}/{EPOCHS}]  Train: {avg_train_loss:.6f}  Val: {val_loss:.6f}")
    
    if patience_counter >= PATIENCE:
        print(f"Early stop at epoch {epoch+1}")
        break

# Restore best weights
if best_model_state:
    model.load_state_dict(best_model_state)

# ============================================================
# 6. RECURSIVE MULTI-STEP PREDICTION
# ============================================================
model.eval()
predictions = []

# Seed with the last known window from training
last_window = scaled_train[-LOOKBACK:].copy()
current_seq = torch.tensor(last_window, dtype=torch.float32).unsqueeze(0).to(DEVICE)

future_steps = len(data) - split_idx

with torch.no_grad():
    for _ in range(future_steps):
        pred = model(current_seq)
        pred_val = pred.item()
        predictions.append(pred_val)
        
        # Roll window: drop oldest, append prediction
        current_seq = torch.roll(current_seq, shifts=-1, dims=1)
        current_seq[0, -1, 0] = pred_val

# Inverse transform back to mg/dL
predictions_inv = scaler.inverse_transform(np.array(predictions).reshape(-1, 1))

# ============================================================
# 7. PLOT & METRICS
# ============================================================
time_axis = np.arange(len(data))
visible_time = time_axis[:split_idx]
hidden_time  = time_axis[split_idx:]

plt.figure(figsize=(14, 6))

plt.plot(visible_time, data[:split_idx], color='steelblue', 
         label='Known History (train)', linewidth=1.0, alpha=0.9)
plt.plot(hidden_time, data[split_idx:], color='green', 
         label='Hidden True Future (actual)', linewidth=2.0)
plt.plot(hidden_time, predictions_inv, color='crimson', 
         label='LSTM Prediction', linewidth=2.0, linestyle='--')
plt.axvline(x=split_idx, color='black', linestyle=':', alpha=0.7, label='Prediction Start')
plt.axhspan(70, 180, alpha=0.05, color='green', label='Target Range (70-180)')
plt.axhline(70, color='orange', linestyle='--', alpha=0.5)
plt.axhline(180, color='orange', linestyle='--', alpha=0.5)

plt.title('LSTM Glucose Forecast: Prediction vs Hidden Reality')
plt.xlabel('Time Step (5-min intervals)')
plt.ylabel('Glucose (mg/dL)')
plt.legend(loc='upper left')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# Metrics
true_hidden = data[split_idx:]
rmse = np.sqrt(np.mean((true_hidden - predictions_inv) ** 2))
mae  = np.mean(np.abs(true_hidden - predictions_inv))
mape = np.mean(np.abs((true_hidden - predictions_inv) / true_hidden)) * 100

print(f"RMSE: {rmse:.2f} mg/dL")
print(f"MAE:  {mae:.2f} mg/dL")
print(f"MAPE: {mape:.2f}%")
print(f"Within ±15 mg/dL: {np.mean(np.abs(true_hidden - predictions_inv) <= 15)*100:.1f}%")