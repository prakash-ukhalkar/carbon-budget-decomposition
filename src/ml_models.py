"""
Machine learning models for the Carbon Budget Decomposition project.

Provides:
- DecompositionEstimate: structured container for model results
- OLS fixed-effects baseline with clustered standard errors
- XGBoost with RandomizedSearchCV and temporal split
- SHAP interaction value computation
- compare_models: side-by-side performance table generation
"""

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, root_mean_squared_error
import xgboost as xgb
import statsmodels.api as sm
from statsmodels.formula.api import ols

logger = logging.getLogger(__name__)


@dataclass
class DecompositionEstimate:
    """Container for a model performance estimate."""
    method: str
    r2_train: float
    r2_test: float
    rmse_train: float
    rmse_test: float
    n_train: int = 0
    n_test: int = 0
    n_features: int = 0
    additional_info: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        """Convert to dictionary for tabulation."""
        return {
            "Method": self.method,
            "Train R²": f"{self.r2_train:.4f}",
            "Test R²": f"{self.r2_test:.4f}",
            "Train RMSE": f"{self.rmse_train:.6f}",
            "Test RMSE": f"{self.rmse_test:.6f}",
            "N (Train)": self.n_train,
            "N (Test)": self.n_test,
            "Features": self.n_features,
        }


def compare_models(estimates: list) -> pd.DataFrame:
    """
    Create a comparison table of model estimates.

    Parameters
    ----------
    estimates : list of DecompositionEstimate
        Estimates to compare.

    Returns
    -------
    pd.DataFrame
        Comparison table.
    """
    rows = [e.to_dict() for e in estimates]
    return pd.DataFrame(rows)

def get_ml_features() -> list:
    """
    List of features for the Machine Learning model.
    """
    return [
        "d_log_g", "d_log_P", "d_log_E",
        "renewables_share_energy", "fossil_share_energy",
        "d_renewables_share_energy", "d_fossil_share_energy",
        "urban_pct", "trade_pct_gdp", "industry_pct_gdp",
        "regulatory_quality", "govt_effectiveness",
        "d_log_g_lag1"
    ]

def train_ols_baseline(df: pd.DataFrame, target: str, features: list) -> dict:
    """
    Train OLS model with Fixed Effects (dummies for country and year) and Clustered Standard Errors.
    """
    df_clean = df.dropna(subset=[target] + features + ['iso3', 'year']).copy()
    
    # We include country (iso3) and year dummies to capture fixed effects
    formula = f"{target} ~ " + " + ".join(features) + " + C(iso3) + C(year)"
    try:
        model = ols(formula, data=df_clean).fit(cov_type='cluster', cov_kwds={'groups': df_clean['iso3']})
        preds = model.predict(df_clean)
        r2 = r2_score(df_clean[target], preds)
        rmse = root_mean_squared_error(df_clean[target], preds)
        
        return {
            "model": model,
            "r2": r2,
            "rmse": rmse,
            "n_obs": len(df_clean),
            "predictions": preds,
            "actuals": df_clean[target].values
        }
    except Exception as e:
        # Fallback to simple OLS if dummy matrix is singular
        formula_simple = f"{target} ~ " + " + ".join(features)
        model = ols(formula_simple, data=df_clean).fit(cov_type='cluster', cov_kwds={'groups': df_clean['iso3']})
        preds = model.predict(df_clean)
        r2 = r2_score(df_clean[target], preds)
        rmse = root_mean_squared_error(df_clean[target], preds)
        return {
            "model": model,
            "r2": r2,
            "rmse": rmse,
            "n_obs": len(df_clean),
            "predictions": preds,
            "actuals": df_clean[target].values
        }

def train_xgboost(
    df: pd.DataFrame,
    target: str,
    features: list,
    test_year_start: int = 2018,
    random_state: int = 42
) -> dict:
    """
    Train XGBoost Regressor with RandomizedSearchCV using TimeSeriesSplit.
    Calculates out-of-sample metrics.
    """
    from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
    from scipy.stats import uniform, randint
    
    df_clean = df.dropna(subset=[target] + features).copy()
    # Ensure data is sorted by year to avoid data leakage in time series split
    df_clean = df_clean.sort_values(['year', 'iso3']).reset_index(drop=True)
    
    # Chronological Split
    train_df = df_clean[df_clean["year"] < test_year_start]
    test_df = df_clean[df_clean["year"] >= test_year_start]
    
    X_train, y_train = train_df[features], train_df[target]
    X_test, y_test = test_df[features], test_df[target]
    
    # If test set is empty, fallback to 80/20 train/test split (not ideal, but useful for small data)
    if len(test_df) == 0:
        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            df_clean[features], df_clean[target], test_size=0.2, shuffle=False
        )
        
    # Hyperparameter search space
    param_dist = {
        'n_estimators': randint(50, 200),
        'max_depth': randint(3, 8),
        'learning_rate': uniform(0.01, 0.1),
        'subsample': uniform(0.6, 0.4),
        'colsample_bytree': uniform(0.6, 0.4)
    }
    
    # Cross-validation setup (3 splits)
    tscv = TimeSeriesSplit(n_splits=3)
    
    base_model = xgb.XGBRegressor(random_state=random_state, n_jobs=-1)
    
    random_search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=param_dist,
        n_iter=10,  # Keeping iterations relatively low for speed, can increase for better tuning
        cv=tscv,
        scoring='neg_root_mean_squared_error',
        random_state=random_state,
        n_jobs=-1
    )
    
    random_search.fit(X_train, y_train)
    
    # Best model found by search
    model = random_search.best_estimator_
    
    train_preds = model.predict(X_train)
    test_preds = model.predict(X_test)
    
    train_r2 = r2_score(y_train, train_preds)
    test_r2 = r2_score(y_test, test_preds)
    
    train_rmse = root_mean_squared_error(y_train, train_preds)
    test_rmse = root_mean_squared_error(y_test, test_preds)
    
    # We DO NOT train on the full dataset for SHAP to avoid data leakage.
    # The split model (trained only on X_train) will be used for SHAP on X_test.
    return {
        "model": model, # This is now the split_model
        "split_model": model,
        "features": features,
        "train_r2": train_r2,
        "test_r2": test_r2,
        "train_rmse": train_rmse,
        "test_rmse": test_rmse,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_full": df_clean[features],
        "y_full": df_clean[target],
        "full_df": df_clean
    }

def compute_shap_interactions(model, X: pd.DataFrame) -> dict:
    """
    Compute SHAP interaction values for a trained tree-based model (e.g. XGBoost).
    Returns a dictionary containing the explainer and the interaction values matrix.
    """
    import shap
    explainer = shap.TreeExplainer(model)
    # SHAP interaction values shape: (n_samples, n_features, n_features)
    interaction_values = explainer.shap_interaction_values(X)
    
    return {
        "explainer": explainer,
        "interaction_values": interaction_values,
        "features": X.columns.tolist()
    }
