import numpy as np

# Reproducibility
np.random.seed(42)

class SyntheticSoilModel:
    def __init__(self, x_max=100, z_max=20):
        self.x_max = x_max
        self.z_max = z_max

    def true_resistance(self, x, z):
        base = 5 + 0.5 * z
        bedrock_depth = np.where(x < 50, 12, 8)
        transition_sharpness = 10 
        rock_factor = 1 / (1 + np.exp(-transition_sharpness * (z - bedrock_depth)))
        return base + (rock_factor * 50)

    def drill_borehole(self, x_loc, interval=1.0, noise_std=1.0):
        measurements = []
        z_current = 0
        while z_current < self.z_max:
            z_start = z_current
            z_end = z_current + interval
            z_micro = np.linspace(z_start, z_end, 10)
            resistance_micro = self.true_resistance(np.full_like(z_micro, x_loc), z_micro)
            n_val_true = np.mean(resistance_micro)
            n_val_observed = n_val_true + np.random.normal(0, noise_std)
            measurements.append({
                'x': x_loc,
                'z_start': z_start,
                'z_end': z_end,
                'z_mid': (z_start + z_end) / 2,
                'N_value': max(0, n_val_observed)
            })
            z_current += interval
        return measurements

# --- EXECUTION & EXPORTS ---
world = SyntheticSoilModel()
borehole_locs = [20, 50, 80]
dataset = []
for x in borehole_locs:
    dataset.extend(world.drill_borehole(x))

# Generate Grids for Plotting (Exported to other files)
grid_x = np.linspace(0, 100, 100)
grid_z = np.linspace(0, 20, 100)
GX, GZ = np.meshgrid(grid_x, grid_z)

print(f"[Data] Drilled {len(borehole_locs)} boreholes. Total samples: {len(dataset)}")