import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import config

# --- A. The Core Neural Network (UPDATED for Spatial Consistency) ---
class SoilNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        # Standard MLP architecture
        self.fc1 = nn.Linear(2, config.HIDDEN_DIM)
        self.fc2 = nn.Linear(config.HIDDEN_DIM, config.HIDDEN_DIM)
        self.fc3 = nn.Linear(config.HIDDEN_DIM, 1)
        
    def forward(self, x, z, repeat_mask=False):
        """
        Args:
            x, z: Input coordinates.
            repeat_mask (bool): 
                If True, generates ONE dropout mask and applies it to the entire batch.
                This forces the network to capture spatial structure (covariance).
                If False, applies standard independent dropout (good for training).
        """
        inp = torch.cat([x, z], dim=1)
        
        # --- Layer 1 ---
        out = F.relu(self.fc1(inp))
        if self.training:
            if repeat_mask:
                # Generate a single mask (1, Hidden_Dim) and broadcast it to (Batch, Hidden_Dim)
                # This simulates 'freezing' the dropped neurons for the whole map
                mask = torch.bernoulli(torch.full((1, config.HIDDEN_DIM), 1 - config.DROPOUT_RATE)).to(x.device)
                out = out * mask / (1 - config.DROPOUT_RATE)
            else:
                # Standard independent dropout (random noise per pixel)
                out = F.dropout(out, p=config.DROPOUT_RATE, training=True)
        
        # --- Layer 2 ---
        out = F.relu(self.fc2(out))
        if self.training:
            if repeat_mask:
                mask = torch.bernoulli(torch.full((1, config.HIDDEN_DIM), 1 - config.DROPOUT_RATE)).to(x.device)
                out = out * mask / (1 - config.DROPOUT_RATE)
            else:
                out = F.dropout(out, p=config.DROPOUT_RATE, training=True)
                
        # --- Output Layer ---
        # Softplus ensures resistance is always positive (Physics constraint)
        return F.softplus(self.fc3(out))

# --- B. The Vectorized Aggregation Layer (Optimized) ---
class VectorizedAggregationLayer(nn.Module):
    def __init__(self, model, integration_steps=5):
        super().__init__()
        self.model = model
        self.k = integration_steps
        # Pre-calculate normalized steps (0.0 to 1.0)
        self.register_buffer('steps', torch.linspace(0, 1, integration_steps))

    def forward(self, x, z_start, z_end):
        """
        Performs numerical integration WITHOUT Python loops.
        """
        batch_size = x.shape[0]

        # 1. Expand X: (Batch, 1) -> (Batch, K)
        x_expanded = x.expand(batch_size, self.k)
        
        # 2. Calculate Z for all steps: z = start + (diff * step)
        z_diff = z_end - z_start
        # Broadcasting: (Batch, 1) + (Batch, 1) * (1, K) -> (Batch, K)
        z_expanded = z_start + z_diff * self.steps.unsqueeze(0)

        # 3. Flatten for the Base Model
        x_flat = x_expanded.reshape(-1, 1)
        z_flat = z_expanded.reshape(-1, 1)

        # 4. Predict Resistance at all sub-points
        # Note: We use standard independent dropout during training (repeat_mask=False)
        pred_flat = self.model(x_flat, z_flat, repeat_mask=False)

        # 5. Average back to interval level
        pred_grouped = pred_flat.view(batch_size, self.k)
        return pred_grouped.mean(dim=1, keepdim=True)

# --- C. Manager Class to Handle Training & Inference ---
class DeepGeoManager:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.base_model = SoilNetwork().to(self.device)
        # We wrap the base model with the aggregation logic for TRAINING
        self.agg_model = VectorizedAggregationLayer(self.base_model, config.INTEGRATION_STEPS).to(self.device)
        self.optimizer = optim.Adam(self.base_model.parameters(), lr=config.LEARNING_RATE)
        self.criterion = nn.MSELoss()

    def preprocess(self, dataset):
        """Converts dataset list to Normalized Tensors"""
        x = torch.tensor([d['x'] for d in dataset], dtype=torch.float32).unsqueeze(1)
        z_s = torch.tensor([d['z_start'] for d in dataset], dtype=torch.float32).unsqueeze(1)
        z_e = torch.tensor([d['z_end'] for d in dataset], dtype=torch.float32).unsqueeze(1)
        y = torch.tensor([d['N_value'] for d in dataset], dtype=torch.float32).unsqueeze(1)

        # Normalize to [0, 1] for stability
        return (x / config.X_MAX).to(self.device), \
               (z_s / config.Z_MAX).to(self.device), \
               (z_e / config.Z_MAX).to(self.device), \
               y.to(self.device)

    def train(self, dataset):
        X_norm, Zs_norm, Ze_norm, Y = self.preprocess(dataset)
        
        print(f"[DeepGeo] Training on {len(dataset)} samples for {config.EPOCHS} epochs...")
        self.base_model.train() # Enable Dropout
        
        for epoch in range(config.EPOCHS):
            self.optimizer.zero_grad()
            # Predict the AVERAGE (Aggregated) value
            # During training, we use standard dropout to prevent overfitting
            preds = self.agg_model(X_norm, Zs_norm, Ze_norm)
            loss = self.criterion(preds, Y)
            loss.backward()
            self.optimizer.step()
            
            if epoch % 200 == 0:
                print(f"Epoch {epoch}: Loss {loss.item():.4f}")

    def predict_mc_dropout(self, GX, GZ):
        """
        Performs Monte Carlo Dropout to get Mean and Uncertainty.
        Uses repeat_mask=True to ensure spatial consistency.
        """
        # Prepare Grid Tensors (Normalized)
        gx_flat = torch.tensor(GX.ravel(), dtype=torch.float32).unsqueeze(1) / config.X_MAX
        gz_flat = torch.tensor(GZ.ravel(), dtype=torch.float32).unsqueeze(1) / config.Z_MAX
        gx_flat = gx_flat.to(self.device)
        gz_flat = gz_flat.to(self.device)

        # CRITICAL: Set model to TRAIN mode to keep Dropout active during inference
        self.base_model.train() 
        
        predictions = []
        with torch.no_grad():
            for _ in range(config.MC_SAMPLES):
                # CRITICAL CHANGE: repeat_mask=True
                # This forces the whole map to wobble TOGETHER
                pred = self.base_model(gx_flat, gz_flat, repeat_mask=True)
                predictions.append(pred.cpu().numpy())

        # Stack predictions: (Samples, N_pixels, 1)
        stack = np.array(predictions)
        
        # Calculate Statistics
        mean_pred = np.mean(stack, axis=0).reshape(GX.shape)
        std_pred = np.std(stack, axis=0).reshape(GX.shape) # This is the Uncertainty
        
        return mean_pred, std_pred

    def get_spatial_covariance(self, GX, GZ, probe_x, probe_z):
        """
        Calculates Pearson Correlation Map relative to a probe point.
        """
        gx_flat = torch.tensor(GX.ravel(), dtype=torch.float32).unsqueeze(1) / config.X_MAX
        gz_flat = torch.tensor(GZ.ravel(), dtype=torch.float32).unsqueeze(1) / config.Z_MAX
        gx_flat, gz_flat = gx_flat.to(self.device), gz_flat.to(self.device)

        self.base_model.train()
        
        predictions = []
        with torch.no_grad():
            for _ in range(config.MC_SAMPLES):
                # CRITICAL CHANGE: repeat_mask=True
                # Without this, covariance is destroyed by independent pixel noise
                pred = self.base_model(gx_flat, gz_flat, repeat_mask=True)
                predictions.append(pred.cpu().numpy().flatten())

        # Stack: Shape (50, N_pixels)
        stack = np.array(predictions)
        
        # 1. Find index of the Probe Point
        dist = np.sqrt((GX.ravel() - probe_x)**2 + (GZ.ravel() - probe_z)**2)
        probe_idx = np.argmin(dist)
        
        # 2. Extract the 50 predictions for the probe
        probe_values = stack[:, probe_idx]
        
        # 3. Calculate Correlation of Probe vs All Pixels
        # Center the data (subtract mean)
        stack_centered = stack - stack.mean(axis=0)
        probe_centered = probe_values - probe_values.mean()
        
        # Covariance (numerator)
        covariance = np.mean(stack_centered * probe_centered[:, None], axis=0)
        
        # Standard Deviations (denominator)
        std_stack = stack.std(axis=0)
        std_probe = probe_values.std()
        
        # Avoid division by zero
        epsilon = 1e-8
        correlation_map = covariance / (std_stack * std_probe + epsilon)
        
        return correlation_map.reshape(GX.shape)

    def predict_realizations(self, GX, GZ, n_samples=3):
        """
        Returns individual MC Dropout samples (Realizations) to visualize 'Structure'.
        Crucial for the 'Spaghetti Plot' to prove the model learns geological layers.
        """
        gx_flat = torch.tensor(GX.ravel(), dtype=torch.float32).unsqueeze(1) / config.X_MAX
        gz_flat = torch.tensor(GZ.ravel(), dtype=torch.float32).unsqueeze(1) / config.Z_MAX
        gx_flat, gz_flat = gx_flat.to(self.device), gz_flat.to(self.device)

        self.base_model.train() # Enable Dropout
        
        realizations = []
        with torch.no_grad():
            for _ in range(n_samples):
                # repeat_mask=True ensures the realization is 'Coherent' (Layer-like)
                pred = self.base_model(gx_flat, gz_flat, repeat_mask=True)
                realizations.append(pred.cpu().numpy().reshape(GX.shape))
        
        return realizations