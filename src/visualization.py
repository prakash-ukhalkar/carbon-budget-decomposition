import os
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import shap

# Set publication quality plotting defaults
CB_PALETTE = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#F0E442", "#D55E00", "#999999"]
mpl.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "savefig.dpi": 300,
    "axes.prop_cycle": mpl.cycler(color=CB_PALETTE)
})

def plot_lmdi_summary(df_lmdi: pd.DataFrame, save_path: str):
    """
    Plots the cumulative LMDI effects for top emitters or global aggregates.
    """
    # Group by year and calculate average effects across all countries
    annual_avg = df_lmdi.groupby("year")[["dC_P", "dC_g", "dC_e", "dC_f", "delta_C"]].sum().reset_index()
    
    fig, ax = plt.subplots(figsize=(10, 5))
    
    # Cumulative effects
    for col, label, color in [
        ("dC_P", "Population Effect", "#56B4E9"),
        ("dC_g", "Economic Growth (GDP/capita) Effect", "#E69F00"),
        ("dC_e", "Energy Intensity Effect", "#009E73"),
        ("dC_f", "Carbon Intensity Effect", "#D55E00")
    ]:
        ax.plot(annual_avg["year"], annual_avg[col].cumsum() / 1000.0, label=label, linewidth=2, color=color) # Convert to Gt
        
    ax.plot(annual_avg["year"], annual_avg["delta_C"].cumsum() / 1000.0, label="Net Emissions Change", linewidth=2.5, color="black", linestyle="--")
    
    ax.axhline(0, color="gray", linestyle="-", linewidth=0.5, alpha=0.5)
    ax.set_xlabel("Year")
    ax.set_ylabel("Cumulative Change in Emissions (Gt CO2)")
    ax.set_title("Global Cumulative LMDI Decomposition (1996–2024)", fontsize=13, fontweight="bold")
    ax.legend(loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    
    plt.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {save_path}")

def plot_ml_vs_ols(results_ml: dict, results_ols: dict, save_path: str):
    """
    Plots R2 and RMSE comparison bar chart.
    """
    fig, ax = plt.subplots(figsize=(6, 4))
    
    methods = ["OLS (Fixed Effects)", "XGBoost (Cross-Validated)"]
    r2_vals = [results_ols["r2"], results_ml["test_r2"]]
    
    bars = ax.bar(methods, r2_vals, color=["#999999", "#0072B2"], width=0.5, alpha=0.85)
    ax.set_ylabel("Out-of-Sample R2 Score")
    ax.set_title("Model Explanatory Power Comparison", fontsize=12, fontweight="bold")
    ax.set_ylim(0, 1.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f"{height:.3f}",
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),  # 3 points vertical offset
                    textcoords="offset points",
                    ha="center", va="bottom", fontsize=10, fontweight="bold")
        
    plt.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Saved: {save_path}")

def generate_shap_summary(results_ml: dict, save_path_png: str, save_path_pdf: str):
    """
    Generates the SHAP summary plot.
    """
    model = results_ml["split_model"]
    X = results_ml["X_test"]
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    
    # We will use matplotlib to capture the SHAP plot
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(shap_values, X, show=False, color_bar=True)
    
    # Set labels
    ax = plt.gca()
    ax.set_title("SHAP Driver Importance & Impact on Emissions Growth", fontsize=13, fontweight="bold", pad=15)
    
    plt.tight_layout()
    plt.savefig(save_path_png, dpi=300, bbox_inches="tight")
    plt.savefig(save_path_pdf, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved SHAP summaries: {save_path_png}, {save_path_pdf}")

def plot_shap_interaction(results_ml: dict, feat1: str, feat2: str, save_path: str):
    """
    Plots a SHAP dependence plot showing interaction between two features.
    """
    model = results_ml["split_model"]
    X = results_ml["X_test"]
    
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    
    fig, ax = plt.subplots(figsize=(7, 5))
    shap.dependence_plot(feat1, shap_values, X, interaction_index=feat2, ax=ax, show=False)
    
    ax.set_title(f"SHAP Interaction: {feat1} vs. {feat2}", fontsize=12, fontweight="bold", pad=15)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    
    plt.tight_layout()
    fig.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved SHAP interaction: {save_path}")

def plot_rolling_drivers(rolling_results: dict, save_path: str):
    """
    Plots the temporal changes in feature importances.
    """
    fig, ax = plt.subplots(figsize=(9, 5))
    
    periods = list(rolling_results.keys())
    features = list(rolling_results[periods[0]].keys())
    
    # Keep only top 5 features for clarity
    top_features = sorted(features, key=lambda f: np.mean([rolling_results[p][f] for p in periods]), reverse=True)[:5]
    
    for f in top_features:
        importances = [rolling_results[p][f] for p in periods]
        ax.plot(periods, importances, marker="o", label=f, linewidth=2)
        
    ax.set_xlabel("Time Window")
    ax.set_ylabel("Mean |SHAP Value| (Feature Importance)")
    ax.set_title("Evolution of Key Emissions Drivers Over Time", fontsize=13, fontweight="bold")
    ax.legend(loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    
    plt.tight_layout()
    fig.savefig(save_path, dpi=300)
    plt.close(fig)
    print(f"Saved rolling drivers: {save_path}")
