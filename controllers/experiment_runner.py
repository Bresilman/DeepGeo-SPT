from models.soil_physics import SyntheticSoilModel
from models.benchmarks import KrigingEstimator
from models.deep_geo import DeepGeoManager
try:
    from models.data_loader import RealDataLoader
except ImportError:
    print("[Controller] Warning: 'models.data_loader' not found. Real data loading disabled.")
    RealDataLoader = None

from views.plotter import plot_results
import config
import os

class ExperimentController:
    def __init__(self):
        self.physics = SyntheticSoilModel()
        self.kriging = KrigingEstimator()
        self.deep_geo = DeepGeoManager()

    def run(self):
        print("--- Starting DeepGeo Experiment ---")

        # 1. Generate Data (The World)
        # Check if we should use real data or synthetic
        # Added check for RealDataLoader availability
        if os.path.exists('field_data.csv') and RealDataLoader is not None:
            print("[Controller] Loading real data from field_data.csv...")
            loader = RealDataLoader('field_data.csv')
            dataset = loader.load_data()
            # We need to define bounds if using real data, but for now assuming config matches
            GX, GZ, true_grid = self.physics.generate_ground_truth_grid() # Still needed for plotting comparison if available
        else:
            if os.path.exists('field_data.csv') and RealDataLoader is None:
                print("[Controller] 'field_data.csv' found but RealDataLoader missing. Using synthetic data.")
            
            GX, GZ, true_grid = self.physics.generate_ground_truth_grid()
            dataset = self.physics.drill_boreholes(config.BOREHOLE_LOCATIONS)
            print(f"[Controller] Generated {len(dataset)} borehole samples.")

        # 2. Run Benchmark (Kriging)
        kriging_grid = self.kriging.fit_and_predict(dataset, GX, GZ)

        # 3. Run Deep Learning (DeepGeo)
        self.deep_geo.train(dataset)
        
        # A. Get Mean & Uncertainty
        deep_mean, deep_std = self.deep_geo.predict_mc_dropout(GX, GZ)

        # B. Get Spatial Covariance (The "Blob" Test)
        probe_x = 35.0 
        probe_z = 10.0
        cov_map = self.deep_geo.get_spatial_covariance(GX, GZ, probe_x, probe_z)
        print(f"[Controller] Calculated Spatial Covariance for probe at x={probe_x}, z={probe_z}")

        # C. Get Realizations (The "Spaghetti" Test - NEW)
        # We fetch 3 individual samples to show the "Texture" of the model
        realizations = self.deep_geo.predict_realizations(GX, GZ, n_samples=3)
        print(f"[Controller] Generated {len(realizations)} individual MC realizations.")

        # 4. Visualize
        plot_results(GX, GZ, true_grid, kriging_grid, deep_mean, deep_std, cov_map, config.BOREHOLE_LOCATIONS, realizations)
        print("--- Experiment Complete ---")