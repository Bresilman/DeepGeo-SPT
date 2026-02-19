import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np

# IMPORT DATA FROM OTHERS
from synthetic_data import dataset, world, GX, GZ
from standart_kriging import Y_kriging, X_train # Import the Kriging result for comparison

# Data Prep
X_x_torch = torch.tensor([d['x'] for d in dataset], dtype=torch.float32).unsqueeze(1)
X_z_start_torch = torch.tensor([d['z_start'] for d in dataset], dtype=torch.float32).unsqueeze(1)
X_z_end_torch = torch.tensor([d['z_end'] for d in dataset], dtype=torch.float32).unsqueeze(1)
y_torch = torch.tensor([d['N_value'] for d in dataset], dtype=torch.float32).unsqueeze(1)

x_scale, z_scale = 100.0, 20.0
X_x_norm = X_x_torch / x_scale
X_z_start_norm = X_z_start_torch / z_scale
X_z_end_norm = X_z_end_torch / z_scale

class SoilNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, 64), nn.ReLU(),
            nn.Linear(64, 64), nn.ReLU(),
            nn.Linear(64, 1), nn.Softplus()
        )
    def forward(self, x, z):
        return self.net(torch.cat([x, z], dim=1))

class AggregationLayer(nn.Module):
    def __init__(self, model, integration_steps=5):
        super().__init__()
        self.model = model
        self.k = integration_steps
        
    def forward(self, x, z_start, z_end):
        accumulated_resistance = 0
        steps = torch.linspace(0, 1, self.k)
        for step in steps:
            z_sample = z_start + (z_end - z_start) * step
            pred = self.model(x, z_sample)
            accumulated_resistance += pred
        return accumulated_resistance / self.k

# Train
base_model = SoilNetwork()
agg_model = AggregationLayer(base_model, integration_steps=5)
optimizer = optim.Adam(base_model.parameters(), lr=0.01)
criterion = nn.MSELoss()

print("[DeepGeo] Training Neural Network...")
for epoch in range(1001):
    optimizer.zero_grad()
    preds = agg_model(X_x_norm, X_z_start_norm, X_z_end_norm)
    loss = criterion(preds, y_torch)
    loss.backward()
    optimizer.step()
    if epoch % 200 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item():.4f}")

# Prediction
with torch.no_grad():
    gx_norm = torch.tensor(GX.ravel(), dtype=torch.float32).unsqueeze(1) / x_scale
    gz_norm = torch.tensor(GZ.ravel(), dtype=torch.float32).unsqueeze(1) / z_scale
    y_pred_nn = base_model(gx_norm, gz_norm).numpy().reshape(GX.shape)

# Plotting
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

im1 = axes[0].contourf(GX, GZ, world.true_resistance(GX, GZ), levels=20, cmap='viridis')
axes[0].set_title("Ground Truth")
axes[0].invert_yaxis()
plt.colorbar(im1, ax=axes[0])

im2 = axes[1].contourf(GX, GZ, Y_kriging, levels=20, cmap='viridis')
axes[1].scatter(X_train[:,0], X_train[:,1], c='red', s=10)
axes[1].set_title("Kriging Benchmark")
axes[1].invert_yaxis()
plt.colorbar(im2, ax=axes[1])

im3 = axes[2].contourf(GX, GZ, y_pred_nn, levels=20, cmap='viridis')
axes[2].set_title("DeepGeo (Aggregation Layer)")
axes[2].invert_yaxis()
plt.colorbar(im3, ax=axes[2])

plt.show()