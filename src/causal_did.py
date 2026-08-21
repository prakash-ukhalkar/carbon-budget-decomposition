"""
Staggered-adoption difference-in-differences on Kaya/LMDI channels using the
Callaway & Sant'Anna (2021, J. Econometrics) group-time ATT estimator, as
implemented by the `csdid` package (a faithful port of R's `did`).

Convention (matches R `did`): the group column ("first treatment year") is 0 for
never-treated units, matching csdid.att_gt.ATTgt's `gname` contract.
"""
import numpy as np
import pandas as pd
from csdid.att_gt import ATTgt


DEFAULT_COVARIATES = ["gdp_per_capita", "industry_pct_gdp", "urban_pct", "trade_pct_gdp"]


def prepare_did_frame(panel: pd.DataFrame, outcome_col: str, covariates: list | None = None) -> pd.DataFrame:
    """
    Build a balanced-ish long frame with a numeric unit id, integer year, an
    outcome column, and a `gname` column (0 = never treated) for csdid. If
    `covariates` is given, they're included (and jointly dropna'd) for a
    conditional-parallel-trends specification via `run_callaway_santanna(..., xformla=...)`.
    """
    covariates = covariates or []
    df = panel.dropna(subset=[outcome_col, "year", "iso3"] + covariates).copy()
    df["unit_id"] = df["iso3"].astype("category").cat.codes
    df["gname"] = df["first_treated_year"].fillna(0).astype(int)
    df["year"] = df["year"].astype(int)
    return df[["unit_id", "iso3", "year", "gname", outcome_col] + covariates].dropna()


def run_callaway_santanna(panel: pd.DataFrame, outcome_col: str, control_group: str = "notyettreated",
                           anticipation: int = 0, base_period: str = "varying", covariates: list | None = None):
    """
    Fit group-time ATTs for a given outcome, then aggregate to an overall ATT and
    an event-study (dynamic) profile. Returns (att_gt_result, overall_agg, event_agg).

    If `covariates` is given, fits under the (weaker, more defensible when unconditional
    parallel trends fails) conditional-parallel-trends assumption: ATT(g,t) is identified
    after conditioning on these observable pre-treatment characteristics, via csdid's
    doubly-robust `xformla` argument, rather than assuming adopters and non-adopters would
    have trended identically unconditionally.
    """
    df = prepare_did_frame(panel, outcome_col, covariates=covariates)
    xformla = f"{outcome_col} ~ " + " + ".join(covariates) if covariates else None
    model = ATTgt(
        yname=outcome_col, tname="year", idname="unit_id", gname="gname",
        data=df, control_group=control_group, anticipation=anticipation, xformla=xformla,
    )
    att_gt_result = model.fit(base_period=base_period)
    overall = att_gt_result.aggte(typec="simple", na_rm=True).atte
    dynamic = att_gt_result.aggte(typec="dynamic", na_rm=True).atte
    return att_gt_result, overall, dynamic


def summarize_dynamic_overall(dynamic: dict) -> dict:
    """The dynamic-aggregation overall ATT (average of att_egt across event times),
    which can differ materially from the 'simple' aggregation's overall ATT since it
    weights event-time cells differently -- report both, don't silently pick one."""
    se = dynamic["overall_se"]
    se = float(se[0]) if hasattr(se, "__len__") else float(se)
    return {"att": float(dynamic["overall_att"]), "se": se}


def summarize_overall(overall: dict) -> dict:
    return {
        "att": float(overall["overall_att"]),
        "se": float(overall["overall_se"][0]) if hasattr(overall["overall_se"], "__len__") else float(overall["overall_se"]),
    }


def dynamic_to_frame(dynamic: dict) -> pd.DataFrame:
    se = dynamic["se_egt"]
    se = se[0] if len(se) == 1 else se  # csdid nests the per-event-time SE vector
    return pd.DataFrame({
        "event_time": dynamic["egt"],
        "att": dynamic["att_egt"],
        "se": se,
    })


def run_placebo_test(panel: pd.DataFrame, outcome_col: str, n_permutations: int = 200, seed: int = 42):
    """
    Randomization-inference placebo test: randomly reassign the observed adoption
    years among the ever-treated units (keeping the same cohort sizes and never-treated
    pool), and re-estimate the overall Callaway-Sant'Anna ATT each time. Under the null
    of no real treatment effect, the true ATT should sit inside the resulting placebo
    distribution rather than out in its tail.
    """
    rng = np.random.default_rng(seed)
    df = prepare_did_frame(panel, outcome_col)
    real_gnames = df.groupby("unit_id")["gname"].first()
    treated_units = real_gnames[real_gnames != 0].index.to_numpy()
    observed_cohort_years = real_gnames[real_gnames != 0].to_numpy()

    placebo_atts = []
    for _ in range(n_permutations):
        shuffled_years = rng.permutation(observed_cohort_years)
        fake_gname_map = dict(zip(treated_units, shuffled_years))
        df_p = df.copy()
        df_p["gname"] = df_p["unit_id"].map(lambda u: fake_gname_map.get(u, 0))
        try:
            model = ATTgt(yname=outcome_col, tname="year", idname="unit_id", gname="gname",
                          data=df_p, control_group="notyettreated")
            fit = model.fit(base_period="varying")
            att = fit.aggte(typec="simple", na_rm=True).atte["overall_att"]
            placebo_atts.append(float(att))
        except Exception:
            continue
    return np.array(placebo_atts)


def pretrend_wald_test(dynamic_frame: pd.DataFrame) -> dict:
    """
    Joint Wald test that all pre-treatment event-study coefficients (event_time < 0,
    up to `max_lag`) are zero -- the standard parallel-trends diagnostic. Uses the
    coefficients' own reported SEs under an (conservative) independence assumption
    since the full joint covariance matrix isn't exposed by csdid's aggte output.
    """
    pre = dynamic_frame[dynamic_frame["event_time"] < 0].dropna(subset=["att", "se"])
    pre = pre[pre["se"] > 0]
    z = pre["att"] / pre["se"]
    wald_stat = float((z ** 2).sum())
    dof = len(pre)
    from scipy import stats
    pval = float(1 - stats.chi2.cdf(wald_stat, dof)) if dof > 0 else np.nan
    n_sig = int((pre["att"].abs() > 1.96 * pre["se"]).sum())
    return {"wald_stat": wald_stat, "dof": dof, "pvalue": pval, "n_pretrend_coefs": dof, "n_significant_at_5pct": n_sig}


def run_naive_twfe(panel: pd.DataFrame, outcome_col: str):
    """
    Naive static two-way-fixed-effects regression of outcome on a post-treatment
    indicator, shown purely as a biased-comparison baseline (Goodman-Bacon /
    de Chaisemartin & D'Haultfoeuille critique of TWFE under staggered timing).

    Implemented as demeaned-by-entity-and-year OLS with entity-clustered SEs
    (equivalent to a two-way-FE panel regression) rather than `linearmodels.PanelOLS`,
    which raises a ZeroDivisionError computing its pooled F-statistic on this panel's
    entity/year dimensions.
    """
    import statsmodels.api as sm

    df = panel.dropna(subset=[outcome_col, "year", "iso3"]).copy()
    df["treated_post"] = ((df["first_treated_year"].notna()) & (df["year"] >= df["first_treated_year"])).astype(int)

    # within-transform: subtract entity mean and year mean, add back grand mean (two-way demeaning)
    for col in [outcome_col, "treated_post"]:
        entity_mean = df.groupby("iso3")[col].transform("mean")
        year_mean = df.groupby("year")[col].transform("mean")
        grand_mean = df[col].mean()
        df[f"{col}__demeaned"] = df[col] - entity_mean - year_mean + grand_mean

    X = sm.add_constant(df["treated_post__demeaned"])
    y = df[f"{outcome_col}__demeaned"]
    model = sm.OLS(y, X).fit(cov_type="cluster", cov_kwds={"groups": df["iso3"]})
    return model
