import pandas as pd
import numpy as np

class RealDataLoader:
    def __init__(self, filepath):
        self.filepath = filepath

    def load_data(self):
        """
        Reads CSV and converts to the DeepGeo dictionary format.
        Expects columns: x, z_start, z_end, N_value
        """
        try:
            df = pd.read_csv(self.filepath)
            
            # Validate columns
            required_cols = ['x', 'z_start', 'z_end', 'N_value']
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                print(f"[DataLoader] Error: Missing columns in CSV: {missing_cols}")
                return []

            # Calculate mid-point for Kriging if not present
            if 'z_mid' not in df.columns:
                df['z_mid'] = (df['z_start'] + df['z_end']) / 2
            
            # Ensure data types are correct (float)
            for col in required_cols:
                df[col] = pd.to_numeric(df[col], errors='coerce')
            
            # Drop rows with bad data
            df = df.dropna(subset=required_cols)

            # Convert to list of dicts (standard Python format for our pipeline)
            dataset = df.to_dict('records')
            
            print(f"[DataLoader] Successfully loaded {len(dataset)} samples from {self.filepath}")
            return dataset
            
        except FileNotFoundError:
            print(f"[DataLoader] Error: File {self.filepath} not found.")
            return []
        except Exception as e:
            print(f"[DataLoader] Unexpected error: {e}")
            return []

    def get_bounds(self):
        """
        Auto-detects site dimensions for plotting based on the data.
        Returns: (x_max, z_max)
        """
        try:
            df = pd.read_csv(self.filepath)
            x_max = df['x'].max()
            z_max = df['z_end'].max()
            # Add a small buffer (e.g., 5%) for visualization
            return x_max * 1.05, z_max * 1.05
        except:
            return 100.0, 20.0 # Fallback to config defaults