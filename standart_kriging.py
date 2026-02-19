import numpy as np
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C
# IMPORT DATA FROM FILE 1
from synthetic_data import dataset, GX, GZ 

# 1. Prepare Data
X_train = np.array([[d['x'], d['z_mid']] for d in dataset])
y_train = np.array([d['N_value'] for d in dataset])

# 2. Fit Kriging
kernel = C(1.0, (1e-3, 1e3)) * RBF([10, 10], (1e-2, 1e2))
gp = GaussianProcessRegressor(kernel=kernel, alpha=1.0, n_restarts_optimizer=10)
gp.fit(X_train, y_train)

# 3. Predict on Grid
X_flat = np.column_stack([GX.ravel(), GZ.ravel()])
y_pred_kriging, sigma = gp.predict(X_flat, return_std=True)
Y_kriging = y_pred_kriging.reshape(GX.shape)

print(f"[Kriging] Model Fitted. Kernel: {gp.kernel_}")