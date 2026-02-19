DeepGeo-SPT: Physics-Informed Geotechnical Site Characterization

DeepGeo-SPT is a Python-based research framework that utilizes Bayesian Deep Learning to solve the Geotechnical Inverse Problem. It deconvolves aggregated Standard Penetration Test (SPT) data into high-resolution, non-stationary stratigraphic profiles with quantified uncertainty.

The Innovation: The Aggregation Layer

Standard spatial interpolation methods (like Kriging) treat SPT N-values as point measurements. In reality, an SPT test measures the average resistance over a 30cm-45cm vertical interval.

DeepGeo-SPT introduces a custom Physics-Informed Aggregation Layer in PyTorch. Instead of predicting the average directly, the Base Neural Network predicts point-wise soil resistance $f(x, z)$. During the forward pass, the Aggregation Layer numerically integrates these point-predictions to calculate the loss against the physical field measurement:

$$\hat{N}_{pred} \approx \frac{1}{K} \sum_{i=1}^{K} f(x, z_i)$$

Key Features

Physics-Informed Deconvolution: Recovers sharp geological features (e.g., fault lines, bedrock steps) from aggregated, sparse borehole logs.

Spatially Consistent MC Dropout: Utilizes repeat_mask=True during Monte Carlo Dropout to ensure spatial structure is maintained across the domain, capturing flow-dependent cross-covariance.

Ensemble Realizations: Generates distinct, coherent geological "realizations" (Random Fields) that can be fed directly into Random Finite Element Method (RFEM) or Limit Equilibrium (LEM) solvers.

Kriging Benchmark: Includes a scikit-learn Gaussian Process implementation to objectively compare Deep Learning against the industry standard.

Architecture (MVC Pattern)

The project is strictly structured using the Model-View-Controller pattern:

models/soil_physics.py: The Synthetic World (Ground Truth Generator)

models/benchmarks.py: Baseline Kriging implementation

models/deep_geo.py: The PyTorch Neural Network and Aggregation Layer

views/plotter.py: Matplotlib visualization of Covariance, Mean, and Uncertainty

controllers/experiment_runner.py: Orchestrates data flow between models and views.

Installation & Usage

1. Clone the repository

git clone [https://github.com/YOUR-USERNAME/DeepGeo-SPT.git](https://github.com/YOUR-USERNAME/DeepGeo-SPT.git)
cd DeepGeo-SPT


2. Install dependencies
Requires Python 3.8+ and PyTorch.

pip install torch numpy scipy scikit-learn matplotlib pandas


3. Run the simulation

python main.py


This will generate the synthetic boreholes, run the Kriging benchmark, train the DeepGeo neural network, and pop up a Matplotlib window displaying the comparative results and spatial correlation map.

Visual Outputs

The visualization module automatically generates:

Ground Truth vs. Benchmark: Comparing the actual simulated physics to standard interpolation.

Predictive Mean & Risk Maps: The DeepGeo ensemble average and standard deviation (spatial uncertainty).

Cross-Covariance Map: Proving the network learns non-stationary geological anisotropy (e.g., correlation stretching along stratigraphic layers).

Individual Realizations: Single-sample Monte Carlo snapshots proving the preservation of sharp interfaces despite mean-smoothing.
