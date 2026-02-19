import torch
import numpy as np
import random
from controllers.experiment_runner import ExperimentController
import config

if __name__ == "__main__":
    # --- LOCK ALL RANDOM SEEDS ---
    # This guarantees that Run #1 is identical to Run #2
    torch.manual_seed(config.SEED)
    np.random.seed(config.SEED)
    random.seed(config.SEED)
    
    # Initialize and run
    app = ExperimentController()
    app.run()