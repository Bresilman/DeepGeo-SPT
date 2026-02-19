import numpy as np
import config

class SyntheticSoilModel:
    def __init__(self):
        np.random.seed(config.SEED)
        self.x_max = config.X_MAX
        self.z_max = config.Z_MAX

    def true_resistance_function(self, x, z):
        """
        The 'Ground Truth' Physics:
        - Base: Clay (linear increase with depth)
        - Anomaly: Bedrock Step (Sigmoid transition)
        """
        # Base resistance (e.g., clay)
        base = 5 + 0.5 * z
        
        # Bedrock Interface (Step function)
        # Left side (x < 50): Deep bedrock (12m)
        # Right side (x >= 50): Shallow bedrock (8m) - The "Fault"
        bedrock_depth = np.where(x < 50, 12, 8)
        
        # Sigmoid transition for differentiability
        transition_sharpness = 10 
        rock_factor = 1 / (1 + np.exp(-transition_sharpness * (z - bedrock_depth)))
        
        return base + (rock_factor * 50)

    def generate_ground_truth_grid(self):
        """Returns the high-res 2D grid of the true soil for plotting."""
        gx = np.linspace(0, self.x_max, config.GRID_RES_X)
        gz = np.linspace(0, self.z_max, config.GRID_RES_Z)
        GX, GZ = np.meshgrid(gx, gz)
        TRUE_GRID = self.true_resistance_function(GX, GZ)
        return GX, GZ, TRUE_GRID

    def drill_boreholes(self, locations):
        """
        Simulates the SPT process.
        Returns a list of intervals: [{'x', 'z_start', 'z_end', 'N_value'}, ...]
        """
        dataset = []
        for x_loc in locations:
            z_current = 0
            while z_current < self.z_max:
                z_start = z_current
                z_end = z_current + config.SAMPLING_INTERVAL
                
                # INTEGRATION SIMULATION:
                # We sample 10 points inside the interval to get the physical average
                z_micro = np.linspace(z_start, z_end, 10)
                resistance_micro = self.true_resistance_function(np.full_like(z_micro, x_loc), z_micro)
                
                # The SPT N-value is the average + noise
                n_val_true = np.mean(resistance_micro)
                n_val_observed = n_val_true + np.random.normal(0, config.NOISE_LEVEL)
                
                dataset.append({
                    'x': x_loc,
                    'z_start': z_start,
                    'z_end': z_end,
                    'z_mid': (z_start + z_end) / 2, # For Kriging
                    'N_value': max(0, n_val_observed) # Physics constraint: Resistance >= 0
                })
                z_current += config.SAMPLING_INTERVAL
        return dataset