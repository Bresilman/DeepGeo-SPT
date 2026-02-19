import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
import config

class KrigingEstimator:
    def __init__(self):
        # RBF Kernel (Squared Exponential) is standard for smooth soil
        #self.kernel = C(1.0, (1e-3, 1e5)) * RBF([10, 10], (1e-2, 1e2))
        self.kernel = C(1.0, constant_value_bounds="fixed") * RBF([20, 5], length_scale_bounds="fixed")
        self.model = GaussianProcessRegressor(kernel=self.kernel, n_restarts_optimizer=10)

    def fit_and_predict(self, dataset, GX, GZ):
        """
        1. Extracts mid-points from dataset.
        2. Fits Gaussian Process.
        3. Predicts on the provided meshgrid.
        """
        # Prepare Data (Treating intervals as points)
        X_train = np.array([[d['x'], d['z_mid']] for d in dataset])
        y_train = np.array([d['N_value'] for d in dataset])

        # Fit
        print(f"[Kriging] Fitting model on {len(X_train)} samples...")
        self.model.fit(X_train, y_train)

        # Predict
        # Flatten grid for sklearn
        X_flat = np.column_stack([GX.ravel(), GZ.ravel()])
        y_pred, _ = self.model.predict(X_flat, return_std=True)
        
        # Reshape back to 2D
        return y_pred.reshape(GX.shape)