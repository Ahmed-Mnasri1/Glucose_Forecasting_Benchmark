import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# ============================================================
# 1. LOAD OR GENERATE YOUR TIME SERIES
# ============================================================
# Option A: Your real data
# df = pd.read_csv('your_data.csv')
# data = df['your_column'].values.reshape(-1, 1)

# Option B: Synthetic data for testing
np.random.seed(42)
t = np.linspace(0, 50, 2000)
signal = (0.05 * t + 
          2 * np.sin(0.5 * t) + 
          1.5 * np.sin(2.5 * t) + 
          0.5 * np.random.randn(len(t)))
data = signal.reshape(-1, 1)

# ============================================================
# 2. CONFIGURATION
# ============================================================
LOOKBACK = 60
HIDDEN_FRACTION = 0.2   # Last 20% is hidden from the model
EPOCHS = 50
BATCH_SIZE = 32
LEARNING_RATE = 0.001
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

split_idx = int(len(data) * (1 - HIDDEN_FRACTION))

# ============================================================
# 3. NORMALIZE (fit ONLY on visible history)
# ============================================================
scaler = MinMaxScaler(feature_range=(0, 1))
train_data = data[:split_idx]
scaler.fit(train_data)

scaled_full = scaler.transform(data)
scaled_train = scaled_full[:split_idx]

# ============================================================
# 4. CREATE SEQUENCES
# ============================================================
def create_sequences(dataset, lookback):
    X, y = [], []
    for i in range(lookback, len(dataset)):
        X.append(dataset[i-lookback:i, 0])
        y.append(dataset[i, 0])
    return np.array(X), np.array(y)

X_train_np, y_train_np = create_sequences(scaled_train, LOOKBACK)

# Convert to PyTorch tensors
X_train = torch.tensor(X_train_np, dtype=torch.float32).unsqueeze(-1)  # (samples, lookback, 1)
y_train = torch.tensor(y_train_np, dtype=torch.float32).unsqueeze(-1)  # (samples, 1)

train_dataset = TensorDataset(X_train, y_train)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

print(f"Training sequences: {X_train.shape}")
print(f"Hidden true future: {len(data) - split_idx} points")
print(f"Device: {DEVICE}")

# ============================================================
# 5. LSTM MODEL (PyTorch)
# ============================================================
class LSTMForecaster(nn.Module):
    def __init__(self, input_size=1, hidden_size=50, num_layers=2, dropout=0.2):
        super(LSTMForecaster, self).__init__()
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_size, 25)
        self.fc2 = nn.Linear(25, 1)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        # x: (batch, seq_len, input_size)
        out, _ = self.lstm(x)           # out: (batch, seq_len, hidden_size)
        out = out[:, -1, :]             # Take last timestep
        out = self.dropout(out)
        out = self.relu(self.fc1(out))
        out = self.fc2(out)
        return out

model = LSTMForecaster(input_size=1, hidden_size=50, num_layers=2, dropout=0.2).to(DEVICE)
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

print(model)

# ============================================================
# 6. TRAINING LOOP
# ============================================================
model.train()
for epoch in range(EPOCHS):
    epoch_losses = []
    for batch_X, batch_y in train_loader:
        batch_X = batch_X.to(DEVICE)
        batch_y = batch_y.to(DEVICE)
        
        optimizer.zero_grad()
        outputs = model(batch_X)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()
        
        epoch_losses.append(loss.item())
    
    avg_loss = np.mean(epoch_losses)
    if (epoch + 1) % 5 == 0 or epoch == 0:
        print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {avg_loss:.6f}")

# ============================================================
# 7. PREDICT THE HIDDEN FUTURE (recursive / autoregressive)
# ============================================================
model.eval()

# Start from the last known window
last_window = scaled_train[-LOOKBACK:].copy()
predictions = []

future_steps = len(data) - split_idx

with torch.no_grad():
    current_seq = torch.tensor(last_window, dtype=torch.float32).unsqueeze(0).unsqueeze(-1).to(DEVICE)
    
    for _ in range(future_steps):
        pred = model(current_seq)  # (1, 1)
        pred_val = pred.item()
        predictions.append(pred_val)
        
        # Roll window forward and insert prediction
        current_seq = torch.roll(current_seq, shifts=-1, dims=1)
        current_seq[0, -1, 0] = pred_val

# Inverse transform predictions
predictions = np.array(predictions).reshape(-1, 1)
predictions_inv = scaler.inverse_transform(predictions)

# ============================================================
# 8. VISUALIZATION
# ============================================================
time_axis = np.arange(len(data))
visible_time = time_axis[:split_idx]
hidden_time = time_axis[split_idx:]

plt.figure(figsize=(14, 6))

plt.plot(visible_time, data[:split_idx], color='steelblue', 
         label='Known History (given to model)', linewidth=1.5)
plt.plot(hidden_time, data[split_idx:], color='green', 
         label='Hidden True Future (actual)', linewidth=2, linestyle='-')
plt.plot(hidden_time, predictions_inv, color='crimson', 
         label='LSTM Prediction (PyTorch)', linewidth=2, linestyle='--')
plt.axvline(x=split_idx, color='black', linestyle=':', alpha=0.7, 
            label='Prediction Start')

plt.title('PyTorch LSTM Forecast: Prediction vs Hidden Reality', fontsize=14)
plt.xlabel('Time Step')
plt.ylabel('Value')
plt.legend(loc='upper left')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# ============================================================
# 9. ERROR METRICS
# ============================================================
true_hidden = data[split_idx:]
mse = np.mean((true_hidden - predictions_inv) ** 2)
rmse = np.sqrt(mse)
mae = np.mean(np.abs(true_hidden - predictions_inv))
mape = np.mean(np.abs((true_hidden - predictions_inv) / (true_hidden + 1e-8))) * 100

print(f"\n{'='*40}")
print(f"Prediction Horizon: {future_steps} steps")
print(f"RMSE: {rmse:.4f}")
print(f"MAE:  {mae:.4f}")
print(f"MAPE: {mape:.2f}%")
print(f"{'='*40}")