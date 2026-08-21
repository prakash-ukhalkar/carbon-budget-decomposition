import logging
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

def compute_kaya_components(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute Kaya Identity components:
      C = P * g * e * f
    where:
      C: co2 emissions (million tonnes)
      P: population
      g: GDP per capita (gdp / population)
      e: Energy intensity of GDP (primary_energy_consumption / gdp)
      f: Carbon intensity of energy (co2 / primary_energy_consumption)
    """
    df = df.copy()
    
    # Check for presence of required columns
    required = ["co2", "population", "gdp", "primary_energy_consumption"]
    for col in required:
        if col not in df.columns:
            raise KeyError(f"Required Kaya column missing: {col}")

    # Compute ratios safely
    df["g"] = df["gdp"] / df["population"].replace(0, np.nan)
    df["e"] = df["primary_energy_consumption"] / df["gdp"].replace(0, np.nan)
    df["f"] = df["co2"] / df["primary_energy_consumption"].replace(0, np.nan)
    
    # Compute log values. The clip floor only needs to guard against true zeros/negatives
    # (to avoid log(0) = -inf) -- it must NOT be large enough to bind on real data, or it
    # silently flattens genuine variation. `e` (energy/GDP, raw $) is legitimately ~1e-9;
    # a floor of 1e-5 (as in an earlier version of this function) clipped essentially
    # every row to the same value and zeroed out all growth-rate variation in `e`.
    EPS = 1e-12
    df["log_C"] = np.log(df["co2"].clip(lower=EPS))
    df["log_P"] = np.log(df["population"].clip(lower=EPS))
    df["log_g"] = np.log(df["g"].clip(lower=EPS))
    df["log_e"] = np.log(df["e"].clip(lower=EPS))
    df["log_f"] = np.log(df["f"].clip(lower=EPS))
    
    return df

def compute_panel_growth_rates(df: pd.DataFrame, group_col: str = "iso3", time_col: str = "year") -> pd.DataFrame:
    """
    Compute log differences (growth rates) and first differences for key panel variables.
    """
    df = df.sort_values([group_col, time_col]).copy()
    
    # Kaya log-differences
    for col in ["C", "P", "g", "e", "f"]:
        if f"log_{col}" in df.columns:
            df[f"d_log_{col}"] = df.groupby(group_col)[f"log_{col}"].diff()
            
    # Other log growth rates
    if "primary_energy_consumption" in df.columns:
        df["log_E"] = np.log(df["primary_energy_consumption"].clip(lower=1e-5))
        df["d_log_E"] = df.groupby(group_col)["log_E"].diff()
        
    # First differences for shares and indicators
    diff_cols = [
        "renewables_share_energy", "fossil_share_energy", "nuclear_share_energy",
        "renewables_share_elec", "fossil_share_elec", "solar_share_elec",
        "wind_share_elec", "hydro_share_elec", "nuclear_share_elec",
        "urban_pct", "trade_pct_gdp", "industry_pct_gdp",
        "regulatory_quality", "rule_of_law", "govt_effectiveness", "control_corruption"
    ]
    
    for col in diff_cols:
        if col in df.columns:
            df[f"d_{col}"] = df.groupby(group_col)[col].diff()
            
    return df

def add_lagged_features(df: pd.DataFrame, group_col: str = "iso3", time_col: str = "year") -> pd.DataFrame:
    """
    Add lagged versions of core variables.
    """
    df = df.sort_values([group_col, time_col]).copy()
    
    lag_cols = [
        "d_log_C", "d_log_g", "d_log_P", "d_log_E",
        "renewables_share_energy", "fossil_share_energy",
        "regulatory_quality", "govt_effectiveness"
    ]
    
    for col in lag_cols:
        if col in df.columns:
            df[f"{col}_lag1"] = df.groupby(group_col)[col].shift(1)
            
    return df

def build_decomposition_panel(
    co2_df: pd.DataFrame,
    energy_df: pd.DataFrame,
    wb_df: pd.DataFrame = None,
    wgi_df: pd.DataFrame = None
) -> pd.DataFrame:
    """
    Merge all cleaned dataframes into a single panel and apply feature engineering.
    """
    # Merge CO2 and Energy
    panel = pd.merge(
        co2_df,
        energy_df[["iso3", "year", "renewables_share_energy", "fossil_share_energy", "nuclear_share_energy",
                   "coal_share_energy", "gas_share_energy", "oil_share_energy", "low_carbon_share_energy"]],
        on=["iso3", "year"],
        how="inner"
    )
    
    # Merge World Bank Indicators
    if wb_df is not None:
        wb_cols = ["iso3", "year", "urban_pct", "trade_pct_gdp", "industry_pct_gdp"]
        wb_cols_to_use = [c for c in wb_cols if c in wb_df.columns]
        panel = pd.merge(panel, wb_df[wb_cols_to_use], on=["iso3", "year"], how="left")
        
    # Merge WGI Governance
    if wgi_df is not None:
        panel = pd.merge(panel, wgi_df, on=["iso3", "year"], how="left")
        
    # Basic sorting
    panel = panel.sort_values(["iso3", "year"]).reset_index(drop=True)
    
    # Compute Kaya Components
    panel = compute_kaya_components(panel)
    
    # Compute Panel Growth Rates
    panel = compute_panel_growth_rates(panel)
    
    # Add Lags
    panel = add_lagged_features(panel)
    
    # Drop rows with NaNs in core target
    panel = panel.dropna(subset=["d_log_C"]).reset_index(drop=True)
    
    logger.info(f"Built master panel: {panel.shape[0]} rows, {panel['iso3'].nunique()} countries.")
    return panel
