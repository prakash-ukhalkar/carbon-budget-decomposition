"""
Heterogeneous treatment effects of carbon pricing on energy-intensity growth,
using EconML's CausalForestDML (Wager & Athey, 2018; Oprescu et al., 2019 orthogonal
random forest DML). This is a complementary, exploratory layer on top of the
staggered Callaway-Sant'Anna DiD in notebook 06 (the actual identification strategy):
here we ask how the treatment effect varies with institutional quality, using
double machine learning to flexibly partial out observed confounders rather than
assuming a linear interaction, and report honest (out-of-bag) confidence intervals
on the CATE rather than a plain descriptive SHAP interaction magnitude.
"""
import numpy as np
import pandas as pd
from econml.dml import CausalForestDML
from sklearn.ensemble import RandomForestRegressor

CONTROL_COLS = [
    "gdp_per_capita", "industry_pct_gdp", "urban_pct", "trade_pct_gdp",
    "renewables_share_energy", "population_wdi",
]
EFFECT_MODIFIER = "regulatory_quality"
OUTCOME = "d_log_e"
TREATMENT = "any_carbon_price"


def prepare_cf_frame(panel: pd.DataFrame) -> pd.DataFrame:
    cols = [OUTCOME, TREATMENT, EFFECT_MODIFIER, "year"] + CONTROL_COLS
    df = panel.dropna(subset=cols).copy()
    year_dummies = pd.get_dummies(df["year"], prefix="year", drop_first=True)
    df = pd.concat([df, year_dummies], axis=1)
    df["_year_dummy_cols"] = [list(year_dummies.columns)] * len(df)
    return df


def fit_causal_forest(df: pd.DataFrame, n_estimators: int = 2000, random_state: int = 42):
    year_cols = df["_year_dummy_cols"].iloc[0]
    W = df[CONTROL_COLS + year_cols].to_numpy(dtype=float)
    X = df[[EFFECT_MODIFIER]].to_numpy(dtype=float)
    T = df[TREATMENT].to_numpy(dtype=float)
    Y = df[OUTCOME].to_numpy(dtype=float)

    est = CausalForestDML(
        model_y=RandomForestRegressor(n_estimators=200, min_samples_leaf=10, random_state=random_state),
        model_t=RandomForestRegressor(n_estimators=200, min_samples_leaf=10, random_state=random_state),
        discrete_treatment=True,
        n_estimators=n_estimators,
        min_samples_leaf=20,
        max_depth=5,
        random_state=random_state,
        cv=3,
    )
    est.fit(Y, T, X=X, W=W)
    return est, X


def cate_by_regulatory_quality(est, x_grid: np.ndarray):
    effect = est.effect(x_grid.reshape(-1, 1))
    lb, ub = est.effect_interval(x_grid.reshape(-1, 1), alpha=0.05)
    return pd.DataFrame({"regulatory_quality": x_grid, "cate": effect, "ci_lower": lb, "ci_upper": ub})
