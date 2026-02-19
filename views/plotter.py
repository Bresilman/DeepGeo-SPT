import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter
import config

def plot_results(gx, gz, truth, kriging, deep_mean, deep_std, cov_map, boreholes, realizations=None):
    """
    Plots the comparison of methods + Covariance + Individual Realizations.
    Layout: 3 Rows x 3 Columns.
    """
    fig, axes = plt.subplots(3, 3, figsize=(18, 15))
    axes = axes.flatten()
    
    def plot_bh(ax):
        for bh in boreholes:
            ax.axvline(x=bh, color='white', linestyle='--', alpha=0.3)

    # --- ROW 1: Baselines ---
    
    # 1. Ground Truth
    im1 = axes[0].contourf(gx, gz, truth, levels=20, cmap='viridis')
    axes[0].set_title("Ground Truth")
    axes[0].invert_yaxis()
    plot_bh(axes[0])
    plt.colorbar(im1, ax=axes[0])

    # 2. Kriging
    im2 = axes[1].contourf(gx, gz, kriging, levels=20, cmap='viridis')
    axes[1].set_title("Kriging")
    axes[1].invert_yaxis()
    plot_bh(axes[1])
    plt.colorbar(im2, ax=axes[1])

    # 3. DeepGeo Mean
    im3 = axes[2].contourf(gx, gz, deep_mean, levels=20, cmap='viridis')
    axes[2].set_title("DeepGeo Mean (Average)")
    axes[2].invert_yaxis()
    plot_bh(axes[2])
    plt.colorbar(im3, ax=axes[2])

    # --- ROW 2: Statistics ---

    # 4. DeepGeo Uncertainty
    im4 = axes[3].contourf(gx, gz, deep_std, levels=20, cmap='inferno')
    axes[3].set_title("Uncertainty (Sigma)")
    axes[3].invert_yaxis()
    plot_bh(axes[3])
    plt.colorbar(im4, ax=axes[3])

    # 5. Spatial Correlation (Covariance)
    # Using the auto-scaling logic we built earlier
    print(f"[Plotter] Covariance Stats -> Min: {cov_map.min():.4f}, Max: {cov_map.max():.4f}")
    cov_map_smooth = gaussian_filter(cov_map, sigma=1.0)
    
    temp_map = cov_map_smooth.copy()
    field_signals = temp_map[temp_map < 0.99]
    if len(field_signals) > 0:
        ambient_max = np.percentile(field_signals, 99)
    else:
        ambient_max = 0.05
    plot_max = max(0.1, ambient_max * 1.2)
    print(f"[Plotter] Scaling Covariance to +/-{plot_max:.4f}")

    im5 = axes[4].contourf(gx, gz, cov_map_smooth, levels=np.linspace(-plot_max, plot_max, 41), cmap='coolwarm')
    contour_levels = np.linspace(0.2 * plot_max, plot_max * 0.9, 5)
    axes[4].contour(gx, gz, cov_map_smooth, levels=contour_levels, colors='black', linewidths=0.5, alpha=0.5)
    
    axes[4].set_title(f"Spatial Correlation (Probe @ 35,10)")
    axes[4].invert_yaxis()
    axes[4].scatter([35], [10], c='lime', marker='x', s=150, linewidth=2, label='Probe', zorder=10)
    plt.colorbar(im5, ax=axes[4])

    # 6. Empty or Legend? Let's leave it blank or put text
    axes[5].axis('off')
    axes[5].text(0.5, 0.5, "Row 3 shows individual\nMonte Carlo Realizations.\n\nNotice how they are sharper\nthan the Mean (Plot 3).", 
                 ha='center', va='center', fontsize=12)

    # --- ROW 3: Realizations (The Spaghetti) ---
    if realizations:
        for i, sample in enumerate(realizations):
            ax_idx = 6 + i
            if ax_idx < 9:
                im = axes[ax_idx].contourf(gx, gz, sample, levels=20, cmap='viridis')
                axes[ax_idx].set_title(f"Realization #{i+1} (Possible Reality)")
                axes[ax_idx].invert_yaxis()
                plot_bh(axes[ax_idx])
                plt.colorbar(im, ax=axes[ax_idx])

    plt.tight_layout()
    plt.show()