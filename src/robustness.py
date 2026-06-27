"""
Robustness checks and sensitivity analyses for the Carbon Budget Decomposition project.

Implements:
- Placebo tests (temporal and outcome)
- Leave-one-out stability analysis
- Alternative covariate specification tests
- Spatial (country-level) cross-validation
- Permutation feature importance
"""

import logging
from typing import Callable, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, root_mean_squared_error
import xgboost as xgb

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. Placebo Test — Temporal
# ---------------------------------------------------------------------------

def placebo_test_temporal(
    df: pd.DataFrame,
    target: str,
    features: list,
    treatment_feature: str,
    placebo_shifts: list = None,
    test_year_start: int = 2018,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Temporal placebo test: artificially shift a treatment-like feature
    backward in time and re-train the model.

    If the model's performance relies on a genuine signal, pseudo-treatments
    in pre-treatment periods should yield degraded R² scores and SHAP
    importances near zero for the shifted feature.

    Parameters
    ----------
    df : pd.DataFrame
        Analysis panel.
    target : str
        Target variable column.
    features : list
        Feature columns.
    treatment_feature : str
        Feature to shift as placebo treatment (e.g., 'renewables_share_energy').
    placebo_shifts : list
        Year shifts backward (e.g., [-5, -3, -1]).
    test_year_start : int
        Chronological split year for out-of-sample evaluation.

    Returns
    -------
    pd.DataFrame
        Placebo estimates: shift, label, test_r2, treatment_importance.
    """
    if placebo_shifts is None:
        placebo_shifts = [-5, -4, -3, -2, -1, 0]

    results = []

    for shift in placebo_shifts:
        df_placebo = df.copy()

        if shift != 0:
            label = f"Placebo (t{shift:+d})"
            # Shift the treatment feature backward within each country
            df_placebo[treatment_feature] = (
                df_placebo.groupby("iso3")[treatment_feature]
                .shift(-shift)
            )
            df_placebo = df_placebo.dropna(subset=[treatment_feature])
        else:
            label = "Actual"

        df_clean = df_placebo.dropna(subset=[target] + features).copy()
        df_clean = df_clean.sort_values(["year", "iso3"]).reset_index(drop=True)

        train_df = df_clean[df_clean["year"] < test_year_start]
        test_df = df_clean[df_clean["year"] >= test_year_start]

        if len(train_df) < 50 or len(test_df) < 20:
            logger.warning(f"Placebo shift={shift}: insufficient data")
            continue

        X_train, y_train = train_df[features], train_df[target]
        X_test, y_test = test_df[features], test_df[target]

        model = xgb.XGBRegressor(
            random_state=random_state, n_jobs=-1,
            max_depth=5, learning_rate=0.05, n_estimators=100
        )
        model.fit(X_train, y_train)

        test_preds = model.predict(X_test)
        test_r2 = r2_score(y_test, test_preds)

        # Feature importance for the treatment feature
        importances = dict(zip(features, model.feature_importances_))
        treat_importance = importances.get(treatment_feature, 0.0)

        results.append({
            "shift": shift,
            "label": label,
            "test_r2": test_r2,
            "treatment_importance": treat_importance,
            "n_train": len(train_df),
            "n_test": len(test_df),
        })

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# 2. Placebo Test — Outcome
# ---------------------------------------------------------------------------

def placebo_test_outcome(
    df: pd.DataFrame,
    features: list,
    placebo_outcomes: list,
    real_target: str = "d_log_C",
    test_year_start: int = 2018,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Outcome placebo test: train the model on unrelated outcomes.

    If the model captures genuine emissions drivers, it should NOT
    perform well on placebo outcomes like population growth or trade
    share changes.

    Parameters
    ----------
    df : pd.DataFrame
        Analysis panel.
    features : list
        Feature columns.
    placebo_outcomes : list
        Column names of placebo outcomes (e.g., 'd_log_P', 'd_trade_pct_gdp').
    real_target : str
        The actual target for comparison.

    Returns
    -------
    pd.DataFrame
        R² scores for each placebo outcome vs. real target.
    """
    results = []

    all_targets = [real_target] + placebo_outcomes

    for outcome in all_targets:
        if outcome not in df.columns:
            logger.warning(f"Placebo outcome '{outcome}' not found in data")
            continue

        df_clean = df.dropna(subset=[outcome] + features).copy()
        df_clean = df_clean.sort_values(["year", "iso3"]).reset_index(drop=True)

        train_df = df_clean[df_clean["year"] < test_year_start]
        test_df = df_clean[df_clean["year"] >= test_year_start]

        if len(train_df) < 50 or len(test_df) < 20:
            continue

        X_train, y_train = train_df[features], train_df[outcome]
        X_test, y_test = test_df[features], test_df[outcome]

        model = xgb.XGBRegressor(
            random_state=random_state, n_jobs=-1,
            max_depth=5, learning_rate=0.05, n_estimators=100
        )
        model.fit(X_train, y_train)

        test_preds = model.predict(X_test)
        test_r2 = r2_score(y_test, test_preds)
        test_rmse = root_mean_squared_error(y_test, test_preds)

        results.append({
            "outcome": outcome,
            "is_real": outcome == real_target,
            "test_r2": test_r2,
            "test_rmse": test_rmse,
            "n_test": len(test_df),
        })

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# 3. Leave-One-Out Country Analysis
# ---------------------------------------------------------------------------

def leave_one_out_analysis(
    df: pd.DataFrame,
    target: str,
    features: list,
    group_col: str = "iso3",
    top_n: int = 10,
    test_year_start: int = 2018,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Leave-one-out stability: re-estimate after dropping one country at a time.

    Checks if results are driven by any single influential country
    (e.g., China or USA dominating the signal).

    Parameters
    ----------
    df : pd.DataFrame
        Analysis panel.
    target : str
        Target variable.
    features : list
        Feature columns.
    group_col : str
        Column to iterate over (typically 'iso3').
    top_n : int
        Number of largest groups to test (by row count).

    Returns
    -------
    pd.DataFrame
        Estimates for each leave-one-out iteration.
    """
    df_clean = df.dropna(subset=[target] + features + [group_col]).copy()
    df_clean = df_clean.sort_values(["year", "iso3"]).reset_index(drop=True)

    # Identify largest groups
    group_sizes = df_clean.groupby(group_col).size().sort_values(ascending=False)
    groups_to_test = group_sizes.head(top_n).index.tolist()

    results = []

    # Full sample estimate
    train_full = df_clean[df_clean["year"] < test_year_start]
    test_full = df_clean[df_clean["year"] >= test_year_start]

    model_full = xgb.XGBRegressor(
        random_state=random_state, n_jobs=-1,
        max_depth=5, learning_rate=0.05, n_estimators=100
    )
    model_full.fit(train_full[features], train_full[target])
    full_r2 = r2_score(test_full[target], model_full.predict(test_full[features]))

    results.append({
        "dropped": "None (Full Sample)",
        "test_r2": full_r2,
        "n_train": len(train_full),
        "n_test": len(test_full),
        "r2_change": 0.0,
    })

    # Leave-one-out
    for group in groups_to_test:
        df_loo = df_clean[df_clean[group_col] != group]

        train_loo = df_loo[df_loo["year"] < test_year_start]
        test_loo = df_loo[df_loo["year"] >= test_year_start]

        if len(train_loo) < 50 or len(test_loo) < 10:
            continue

        model_loo = xgb.XGBRegressor(
            random_state=random_state, n_jobs=-1,
            max_depth=5, learning_rate=0.05, n_estimators=100
        )
        model_loo.fit(train_loo[features], train_loo[target])
        loo_r2 = r2_score(test_loo[target], model_loo.predict(test_loo[features]))

        results.append({
            "dropped": group,
            "test_r2": loo_r2,
            "n_train": len(train_loo),
            "n_test": len(test_loo),
            "r2_change": loo_r2 - full_r2,
        })

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# 4. Alternative Covariate Specifications
# ---------------------------------------------------------------------------

def alternative_specifications(
    df: pd.DataFrame,
    target: str,
    covariate_specs: dict,
    test_year_start: int = 2018,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Test alternative covariate specifications.

    Checks whether the model's conclusions are robust to different
    variable inclusion choices.

    Parameters
    ----------
    covariate_specs : dict
        Named covariate specifications, e.g.:
        {
            "Minimal": ["d_log_g", "d_log_P", "d_log_E"],
            "Baseline": ["d_log_g", "d_log_P", "d_log_E", "renewables_share_energy"],
            "Extended": [...full feature list...],
        }

    Returns
    -------
    pd.DataFrame
        Estimates for each specification.
    """
    results = []

    for spec_name, covariates in covariate_specs.items():
        available = [c for c in covariates if c in df.columns]
        if len(available) < len(covariates):
            missing = set(covariates) - set(available)
            logger.warning(f"Spec '{spec_name}' missing columns: {missing}")

        if not available:
            continue

        df_clean = df.dropna(subset=[target] + available).copy()
        df_clean = df_clean.sort_values(["year", "iso3"]).reset_index(drop=True)

        train_df = df_clean[df_clean["year"] < test_year_start]
        test_df = df_clean[df_clean["year"] >= test_year_start]

        if len(train_df) < 50 or len(test_df) < 20:
            continue

        model = xgb.XGBRegressor(
            random_state=random_state, n_jobs=-1,
            max_depth=5, learning_rate=0.05, n_estimators=100
        )
        model.fit(train_df[available], train_df[target])

        test_preds = model.predict(test_df[available])
        test_r2 = r2_score(test_df[target], test_preds)
        test_rmse = root_mean_squared_error(test_df[target], test_preds)

        results.append({
            "specification": spec_name,
            "n_features": len(available),
            "test_r2": test_r2,
            "test_rmse": test_rmse,
            "n_train": len(train_df),
            "n_test": len(test_df),
        })

    return pd.DataFrame(results)


# ---------------------------------------------------------------------------
# 5. Spatial Cross-Validation
# ---------------------------------------------------------------------------

def run_spatial_cross_validation(
    df: pd.DataFrame,
    target: str,
    features: list,
    n_splits: int = 5,
    random_state: int = 42,
) -> dict:
    """
    Perform spatial (country-level) cross-validation to test model
    generalizability to unseen regions.

    Unlike temporal splits, this evaluates whether the model can
    predict emissions dynamics for countries it has never seen.
    """
    df_clean = df.dropna(subset=[target] + features + ['iso3']).copy()
    countries = df_clean['iso3'].unique()

    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    results = {
        'fold': [],
        'train_r2': [],
        'test_r2': [],
        'train_rmse': [],
        'test_rmse': [],
        'n_train_countries': [],
        'n_test_countries': [],
    }

    for fold_idx, (train_idx, test_idx) in enumerate(kf.split(countries)):
        train_countries = countries[train_idx]
        test_countries = countries[test_idx]

        train_df = df_clean[df_clean['iso3'].isin(train_countries)]
        test_df = df_clean[df_clean['iso3'].isin(test_countries)]

        X_train, y_train = train_df[features], train_df[target]
        X_test, y_test = test_df[features], test_df[target]

        model = xgb.XGBRegressor(
            random_state=random_state, n_jobs=-1,
            max_depth=5, learning_rate=0.05, n_estimators=100
        )
        model.fit(X_train, y_train)

        train_preds = model.predict(X_train)
        test_preds = model.predict(X_test)

        results['fold'].append(fold_idx + 1)
        results['train_r2'].append(r2_score(y_train, train_preds))
        results['test_r2'].append(r2_score(y_test, test_preds))
        results['train_rmse'].append(root_mean_squared_error(y_train, train_preds))
        results['test_rmse'].append(root_mean_squared_error(y_test, test_preds))
        results['n_train_countries'].append(len(train_countries))
        results['n_test_countries'].append(len(test_countries))

    summary = {
        'mean_test_r2': np.mean(results['test_r2']),
        'std_test_r2': np.std(results['test_r2']),
        'mean_test_rmse': np.mean(results['test_rmse']),
        'std_test_rmse': np.std(results['test_rmse']),
        'fold_details': pd.DataFrame(results),
    }
    return summary


# ---------------------------------------------------------------------------
# 6. Permutation Feature Importance
# ---------------------------------------------------------------------------

def permutation_feature_importance(
    model,
    X_test: pd.DataFrame,
    y_test,
    metric: str = 'r2',
    n_repeats: int = 10,
    random_state: int = 42,
) -> pd.DataFrame:
    """
    Compute permutation feature importance.

    Unlike Gini/split-based importance, permutation importance measures
    the actual performance degradation when a feature is randomly shuffled.
    """
    from sklearn.inspection import permutation_importance

    scoring = 'r2' if metric == 'r2' else 'neg_root_mean_squared_error'

    r = permutation_importance(
        model, X_test, y_test,
        n_repeats=n_repeats,
        random_state=random_state,
        scoring=scoring,
        n_jobs=-1,
    )

    importance_df = pd.DataFrame({
        'feature': X_test.columns,
        'importance_mean': r.importances_mean,
        'importance_std': r.importances_std,
    }).sort_values(by='importance_mean', ascending=False)

    return importance_df
