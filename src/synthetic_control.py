"""
Classic Synthetic Control Method (Abadie, Diamond & Hainmueller 2010, 2015) case
studies, as a triangulating causal design alongside the staggered DiD (notebook 06)
and mechanism analysis (notebook 11). SCM is the design used by the two closest
comparable papers in this literature (Rafaty, Dolphin & Pretis 2025; Mideksa 2024),
so matching it directly makes our panel-DiD result commensurable with theirs rather
than resting on a single method.
"""
import pandas as pd
from pysyncon import Dataprep, Synth

PREDICTORS = ["gdp_per_capita", "industry_pct_gdp", "urban_pct", "trade_pct_gdp"]


def build_donor_pool(panel: pd.DataFrame, treated_iso3: str, treatment_year: int,
                      outcome_col: str, predictors: list = PREDICTORS,
                      max_donors: int | None = None) -> list:
    """
    Never-treated-by-treatment_year countries with complete data across the full window.

    If `max_donors` is set, the pool is restricted to the `max_donors` candidates whose
    pre-treatment average GDP per capita is closest to the treated unit's -- both a
    computational necessity (SCM's per-iteration QP cost scales with donor-pool size,
    and the Nelder-Mead outer loop over predictor weights calls it repeatedly) and
    methodologically defensible/standard practice: Abadie's own guidance is to restrict
    donor pools to genuinely comparable units rather than including implausible
    comparators purely because data exists for them.
    """
    candidates = panel[
        (panel["iso3"] != treated_iso3) &
        ((panel["first_treated_year"].isna()) | (panel["first_treated_year"] > treatment_year))
    ]["iso3"].unique()
    donors = []
    for iso in candidates:
        sub = panel[panel["iso3"] == iso]
        if sub[[outcome_col] + predictors].isna().any().any():
            continue
        if sub["year"].nunique() < panel["year"].nunique() * 0.9:
            continue
        donors.append(iso)

    if max_donors is not None and len(donors) > max_donors:
        pre = panel[(panel["iso3"].isin(donors + [treated_iso3])) & (panel["year"] < treatment_year)]
        gdp_by_iso = pre.groupby("iso3")["gdp_per_capita"].mean()
        target = gdp_by_iso.get(treated_iso3)
        dist = (gdp_by_iso.drop(treated_iso3) - target).abs().sort_values()
        donors = dist.index[:max_donors].tolist()

    return donors


def run_scm_case_study(panel: pd.DataFrame, treated_iso3: str, treatment_year: int,
                        outcome_col: str = "log_e", predictors: list = PREDICTORS,
                        max_donors: int | None = 20, donors: list | None = None):
    if donors is None:
        donors = build_donor_pool(panel, treated_iso3, treatment_year, outcome_col, predictors, max_donors=max_donors)
    years = sorted(panel["year"].unique())
    pre_years = [y for y in years if y < treatment_year]

    df = panel[panel["iso3"].isin([treated_iso3] + donors)].copy()

    dataprep = Dataprep(
        foo=df,
        predictors=predictors,
        predictors_op="mean",
        dependent=outcome_col,
        unit_variable="iso3",
        time_variable="year",
        treatment_identifier=treated_iso3,
        controls_identifier=donors,
        time_predictors_prior=pre_years,
        time_optimize_ssr=pre_years,
    )
    synth = Synth()
    synth.fit(dataprep=dataprep)

    Z0, Z1 = dataprep.make_outcome_mats(time_period=years)
    gaps = synth._gaps(Z0=Z0, Z1=Z1)  # actual - synthetic, indexed by year
    result = pd.DataFrame({"year": gaps.index, "gap": gaps.values})
    result["actual"] = Z1.values
    result["synthetic"] = result["actual"] - result["gap"]

    post_years = [y for y in years if y >= treatment_year]
    att_summary = synth.att(time_period=post_years, Z0=Z0, Z1=Z1)
    pre_rmspe = float((result.loc[result["year"] < treatment_year, "gap"] ** 2).mean() ** 0.5)
    post_rmspe = float((result.loc[result["year"] >= treatment_year, "gap"] ** 2).mean() ** 0.5)
    return result, att_summary, pre_rmspe, post_rmspe, donors


def run_placebo_in_space(panel: pd.DataFrame, treated_iso3: str, treatment_year: int,
                          outcome_col: str = "log_e", predictors: list = PREDICTORS,
                          max_donors: int = 20):
    """
    Abadie-Diamond-Hainmueller (2010) in-space placebo test: re-run SCM once per donor,
    treating that donor as if it were the treated unit (against the remaining donors as
    its own donor pool), and compare the real unit's post/pre RMSPE ratio to the resulting
    placebo distribution. A real effect should produce an unusually large ratio relative
    to the placebo distribution -- this is the field-standard SCM inference procedure,
    used in lieu of a parametric SE.
    """
    donors = build_donor_pool(panel, treated_iso3, treatment_year, outcome_col, predictors, max_donors=max_donors)

    _, _, real_pre, real_post, _ = run_scm_case_study(
        panel, treated_iso3, treatment_year, outcome_col, predictors, donors=donors
    )
    real_ratio = real_post / real_pre if real_pre > 0 else float("nan")

    placebo_ratios = {}
    for donor in donors:
        placebo_pool = [d for d in donors if d != donor] + [treated_iso3]
        try:
            _, _, p_pre, p_post, _ = run_scm_case_study(
                panel, donor, treatment_year, outcome_col, predictors, donors=placebo_pool
            )
            if p_pre > 0:
                placebo_ratios[donor] = p_post / p_pre
        except Exception:
            continue

    ratios = list(placebo_ratios.values())
    rank = sum(1 for r in ratios if r >= real_ratio) + 1
    pvalue = rank / (len(ratios) + 1)
    return {
        "real_ratio": real_ratio, "placebo_ratios": placebo_ratios,
        "pvalue": pvalue, "n_placebo": len(ratios),
    }
