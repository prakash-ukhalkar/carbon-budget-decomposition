import numpy as np
import pandas as pd

EPSILON = 1e-10

def log_mean(a: float, b: float) -> float:
    """
    Logarithmic mean function L(a, b) used in LMDI.
    Handles boundary cases (zeros and negatives) by substituting with a small epsilon.
    """
    # Substitute zero or negative values with EPSILON (Ang, 2004)
    a_adj = max(a, EPSILON)
    b_adj = max(b, EPSILON)
    
    if abs(a_adj - b_adj) < 1e-9:
        return float(a_adj)
    return (a_adj - b_adj) / (np.log(a_adj) - np.log(b_adj))

def run_lmdi_step(row_t1: pd.Series, row_t: pd.Series) -> dict:
    """
    Computes the additive LMDI decomposition for a single year step t-1 -> t.
    Kaya Identity: C = P * g * e * f
    """
    c1, c2 = float(row_t1["co2"]), float(row_t["co2"])
    p1, p2 = float(row_t1["population"]), float(row_t["population"])
    g1, g2 = float(row_t1["g"]), float(row_t["g"])
    e1, e2 = float(row_t1["e"]), float(row_t["e"])
    f1, f2 = float(row_t1["f"]), float(row_t["f"])
    
    delta_C = c2 - c1
    
    # Log mean weight
    w = log_mean(c2, c1)
    
    # Attribute changes (use EPSILON substitution for inputs)
    def _effect(x1, x2):
        x1_adj = max(x1, EPSILON)
        x2_adj = max(x2, EPSILON)
        return w * np.log(x2_adj / x1_adj)
    
    dC_P = _effect(p1, p2)
    dC_g = _effect(g1, g2)
    dC_e = _effect(e1, e2)
    dC_f = _effect(f1, f2)
    
    # Sum of effects
    sum_effects = dC_P + dC_g + dC_e + dC_f
    residual = delta_C - sum_effects
    
    return {
        "iso3": row_t["iso3"],
        "year": row_t["year"],
        "delta_C": delta_C,
        "dC_P": dC_P,
        "dC_g": dC_g,
        "dC_e": dC_e,
        "dC_f": dC_f,
        "sum_effects": sum_effects,
        "residual": residual
    }

def run_spatial_lmdi_step(row_target: pd.Series, row_ref: pd.Series) -> dict:
    """
    Computes the additive Spatial LMDI decomposition between a target region and a reference region at time t.
    Kaya Identity: C = P * g * e * f
    """
    c1, c2 = float(row_ref["co2"]), float(row_target["co2"])
    p1, p2 = float(row_ref["population"]), float(row_target["population"])
    g1, g2 = float(row_ref["g"]), float(row_target["g"])
    e1, e2 = float(row_ref["e"]), float(row_target["e"])
    f1, f2 = float(row_ref["f"]), float(row_target["f"])
    
    delta_C = c2 - c1
    w = log_mean(c2, c1)
    
    def _effect(x1, x2):
        x1_adj = max(x1, EPSILON)
        x2_adj = max(x2, EPSILON)
        return w * np.log(x2_adj / x1_adj)
    
    dC_P = _effect(p1, p2)
    dC_g = _effect(g1, g2)
    dC_e = _effect(e1, e2)
    dC_f = _effect(f1, f2)
    
    sum_effects = dC_P + dC_g + dC_e + dC_f
    
    return {
        "iso3_target": row_target["iso3"],
        "iso3_ref": row_ref["iso3"],
        "year": row_target["year"],
        "delta_C_spatial": delta_C,
        "dC_P_spatial": dC_P,
        "dC_g_spatial": dC_g,
        "dC_e_spatial": dC_e,
        "dC_f_spatial": dC_f,
        "sum_effects_spatial": sum_effects,
        "residual_spatial": delta_C - sum_effects
    }

def run_panel_lmdi(df: pd.DataFrame, group_col: str = "iso3", time_col: str = "year") -> pd.DataFrame:
    """
    Run additive LMDI decomposition across the entire panel.
    """
    df = df.sort_values([group_col, time_col]).copy()
    
    # Pre-calculate Kaya variables if not present
    required_cols = ["co2", "population", "g", "e", "f"]
    for col in required_cols:
        if col not in df.columns:
            raise KeyError(f"Kaya column missing for LMDI: {col}")
            
    results = []
    
    for iso3, group in df.groupby(group_col):
        group = group.sort_values(time_col)
        rows = [row for _, row in group.iterrows()]
        
        for i in range(1, len(rows)):
            step_res = run_lmdi_step(rows[i-1], rows[i])
            results.append(step_res)
            
    return pd.DataFrame(results)

def run_st_lmdi_panel(df: pd.DataFrame, group_col: str = "iso3", time_col: str = "year", ref_region: str = "USA") -> pd.DataFrame:
    """
    Run spatial-temporal LMDI decomposition across the entire panel against a reference region.
    """
    df = df.copy()
    
    # First, calculate temporal LMDI
    temporal_df = run_panel_lmdi(df, group_col, time_col)
    
    # Second, calculate spatial LMDI
    spatial_results = []
    years = df[time_col].unique()
    
    for y in years:
        df_year = df[df[time_col] == y]
        if ref_region in df_year[group_col].values:
            row_ref = df_year[df_year[group_col] == ref_region].iloc[0]
            for _, row_target in df_year.iterrows():
                if row_target[group_col] != ref_region:
                    spatial_res = run_spatial_lmdi_step(row_target, row_ref)
                    spatial_results.append(spatial_res)
                    
    spatial_df = pd.DataFrame(spatial_results)
    return temporal_df, spatial_df
