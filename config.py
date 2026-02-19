# DeepGeo/config.py

# --- WORLD SETTINGS ---
X_MAX = 100.0  # Width of the soil slice (m)
Z_MAX = 20.0   # Depth of the soil slice (m)
GRID_RES_X = 100 # Resolution for plotting
GRID_RES_Z = 100

# --- SIMULATION SETTINGS ---
SEED = 42
BOREHOLE_LOCATIONS = [20, 50, 80] # Sparse data scenario
NOISE_LEVEL = 1.0 # Standard deviation of sensor noise
SAMPLING_INTERVAL = 1.0 # Vertical resolution of SPT (1m intervals for this MVP)

# --- DEEP LEARNING SETTINGS ---
LEARNING_RATE = 0.01
EPOCHS = 1000
HIDDEN_DIM = 64
INTEGRATION_STEPS = 5  # K steps for the aggregation layer
DROPOUT_RATE = 0.3     # Probability of dropping a neuron (Uncertainty)
MC_SAMPLES = 200        # How many times to sample for uncertainty map