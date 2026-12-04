"""
v2 analysis driver: Causal Kaya decomposition of carbon pricing.

  python -m src.fetch_wdi_long          # once: long WDI series
  python -m src.v2_panel                # build data/processed/v2_panel.csv
  python scripts/v2_run_analysis.py     # tables -> outputs/v2/tables
  python scripts/v2_make_figures.py     # figures -> outputs/v2/figures

PRIMARY SPECIFICATION (fixed before inspecting heterogeneity/robustness results):
  outcome      annual log growth of each Kaya factor (raw, un-winsorised: exact additivity)
  estimator    Callaway & Sant'Anna (2021) group-time ATT, not-yet-treated comparisons,
               unconditional parallel trends in growth rates
  base         average growth over the 5 pre-adoption years (g-5..g-1) -- a trend-adjusted
               DiD; single-year bases are shown to be fragile (Table 3b)
  estimand     event-time average over e = 0..8 on cohorts observed throughout (balance_e)
  inference    country-cluster bootstrap B = 999 (draws shared across outcomes),
               randomisation inference (1,000 permutations), relative-magnitudes bounds
Negative-control logic: carbon prices should not move population, and the macro
literature (Metcalf & Stock 2023) finds no detectable effect on GDP growth; an "effect"
in the P or g channels therefore flags comparison-group bias. The energy-system effect
is identified on emissions per unit of GDP, C/Y = e * s * phi.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.v2_did import StaggeredDiD           # noqa: E402
from src.v2_panel import KAYA5                # noqa: E402
from src import v2_scm                        # noqa: E402

OUT_T = ROOT / "outputs" / "v2" / "tables"
OUT_T.mkdir(parents=True, exist_ok=True)
import os  # noqa: E402
QUICK = os.environ.get("REPL_QUICK") == "1"
B, N_PERM, BW = (99, 49, 5) if QUICK else (999, 1000, 5)
COVS = ["log_gdp_pc", "urban_pct", "trade_pct_gdp", "resource_rents_pct_gdp"]
LABEL = {"d_log_C": "Emissions, C", "d_log_P": "Population, P", "d_log_g": "Affluence, Y/P",
         "d_log_CY": "Emissions intensity of GDP, C/Y", "d_log_e": "Energy intensity, E/Y",
         "d_log_s": "Fossil share of energy, Ef/E", "d_log_phi": "Fossil carbon intensity, C/Ef",
         "d_log_f": "Carbon intensity of energy, C/E",
         "d_log_e_pec": "Energy intensity (PEC method)", "d_log_s_pec": "Fossil share (PEC method)"}
DECOMP = ["d_log_C", "d_log_P", "d_log_g", "d_log_CY", "d_log_e", "d_log_s", "d_log_phi"]
CORE = ["d_log_C", "d_log_g", "d_log_CY"]
MECH = {"d_low_carbon_share_elec": "Low-carbon share of electricity (pp/yr)",
        "d_coal_share_elec": "Coal share of electricity (pp/yr)",
        "d_renewables_share_energy": "Renewables share of primary energy (pp/yr)",
        "d_nuclear_share_energy": "Nuclear share of primary energy (pp/yr)",
        "d_coal_share_fossil": "Coal share of fossil energy (pp/yr)",
        "d_log_ci_elec": "Carbon intensity of electricity (log/yr)",
        "d_industry_pct_gdp": "Industry share of GDP (pp/yr; leakage/deindustrialisation check)"}
LOG = {}


def raw(v):
    return f"{v}_raw"


def est(d, outcome, covs=None, **kw):
    return d.fit(raw(outcome) if not outcome.endswith("_raw") else outcome, covariates=covs, base="universal", **kw)


def row(r, d, extra=None):
    out = {"outcome": r.outcome.replace("_raw", "")}
    for a in ["balanced", "simple", "dynamic"]:
        if a in r.agg and r.agg[a][1] is not None:
            s = r.summary(a)
            out.update({f"att_{a}": s["att"], f"se_{a}": s["se"], f"p_{a}": s["p"]})
            if a == "balanced":
                out.update({"ci90_lo": s["att"] - 1.645 * s["se"], "ci90_hi": s["att"] + 1.645 * s["se"],
                            "ci95_lo": s["ci_lo"], "ci95_hi": s["ci_hi"]})
    pt = d.pretrend_test(r, min_e=-12)
    out.update({"pretrend_p": pt["p"], "pretrend_df": pt["df"],
                "n_cohorts_balanced": r.agg.get("balanced_cohorts", (np.nan,))[0],
                "n_adopters": int(r.cells.groupby("g")["n_treat"].max().sum())})
    out.update(extra or {})
    return out


def SD(df, **kw):
    kw.setdefault("base_window", BW)
    return StaggeredDiD(df, B=B, **kw)


# ============================================================================ data
panel = pd.read_csv(ROOT / "data" / "processed" / "v2_panel.csv")
kraw = [raw(k) for k in KAYA5]
dec = panel[panel[kraw + [raw("d_log_C")]].notna().all(axis=1)].copy()
adopt_iso = sorted(dec.loc[dec.first_treated_year.notna(), "iso3"].unique())
base9000 = dec[(dec.year >= 1990) & (dec.year <= 2000)].groupby("iso3").gdp_per_capita.mean()
HI = set(base9000[base9000 >= base9000[base9000.index.isin(adopt_iso)].quantile(0.25)].index) | set(adopt_iso)
LOG["decomposition_sample"] = {
    "countries": int(dec.iso3.nunique()), "obs": int(len(dec)), "years": [int(dec.year.min()), int(dec.year.max())],
    "adopters": len(adopt_iso), "never_treated": int(dec.iso3.nunique() - len(adopt_iso)),
    "high_income_comparison_units": int(len(HI - set(adopt_iso))),
    "max_identity_residual": float((dec[raw("d_log_C")] - dec[kraw].sum(1)).abs().max())}
print(LOG["decomposition_sample"])

# ----------------------------------------------------------------- Table 1: adopters
first5 = dec[(dec.year >= dec.first_treated_year) & (dec.year < dec.first_treated_year + 5)]
adopt = (dec.groupby("iso3").agg(country=("country", "first"), first_year=("first_treated_year", "first"),
                                 instrument=("first_instrument", "first"), eu=("eu_ever", "max"))
         .dropna(subset=["first_year"]))
adopt = adopt.join(first5.groupby("iso3")[["ecp", "coverage"]].mean().rename(
    columns={"ecp": "ecp_first5_usd2015", "coverage": "coverage_first5"}))
adopt = adopt.join(dec[dec.year == 2022].set_index("iso3")[["ecp", "coverage"]].rename(
    columns={"ecp": "ecp_2022", "coverage": "coverage_2022"}))
adopt.sort_values(["first_year", "country"]).to_csv(OUT_T / "T1_adopters.csv")
DOSE = adopt["ecp_first5_usd2015"]

# ------------------------------------------------------------ Table 2: descriptives
dd = dec.copy()
dd["e_kwh"] = dd["e"] * 1e9
desc = {"C": "CO2 from fossil fuels (Mt)", "gdp_per_capita": "GDP per capita (2015 USD)",
        "e_kwh": "Energy intensity (kWh per 2015 USD)", "s": "Fossil share of primary energy",
        "phi": "CO2 per unit of fossil energy (Mt/TWh)", "low_carbon_share_elec": "Low-carbon share of electricity (%)",
        "coal_share_elec": "Coal share of electricity (%)", "ecp": "Emissions-weighted carbon price (2015 USD/t)",
        "coverage": "Emissions-weighted coverage (0-1)"}
for k in DECOMP:
    desc[raw(k)] = f"Annual log growth: {LABEL[k]}"
rows = []
for c, lab in desc.items():
    for grp, sub in [("Adopters", dd[dd.first_treated_year.notna()]), ("Never-adopters", dd[dd.first_treated_year.isna()])]:
        x = sub[c].dropna()
        rows.append({"variable": lab, "group": grp, "N": len(x), "mean": x.mean(), "sd": x.std(),
                     "p10": x.quantile(.1), "median": x.median(), "p90": x.quantile(.9)})
pd.DataFrame(rows).to_csv(OUT_T / "T2_descriptives.csv", index=False)
print("T1-T2 done")

# ======================================================= Table 3: causal Kaya decomposition
d = SD(dec)
main = {k: est(d, k) for k in DECOMP + ["d_log_f"]}
LOG["additivity_check"] = float(sum(main[k].agg["balanced"][0] for k in KAYA5) - main["d_log_C"].agg["balanced"][0])
LOG["additivity_check_CY"] = float(sum(main[k].agg["balanced"][0] for k in ["d_log_e", "d_log_s", "d_log_phi"])
                                   - main["d_log_CY"].agg["balanced"][0])
pd.DataFrame([row(main[k], d, {"label": LABEL[k]}) for k in DECOMP + ["d_log_f"]]).to_csv(
    OUT_T / "T3_causal_kaya_decomposition.csv", index=False)
for k in DECOMP:
    main[k].event.assign(outcome=k).to_csv(OUT_T / f"event_{k}.csv", index=False)

# Table 3b: identification diagnostics: base window, comparison group, covariates
SPECS = [("Primary: 5-yr base, not-yet-treated", dec, {}, None),
         ("Single-year base (g-1)", dec, {"base_window": 1}, None),
         ("3-yr base", dec, {"base_window": 3}, None),
         ("Never-treated comparisons", dec, {"control": "never"}, None),
         ("Comparisons restricted to high-income countries", dec[dec.iso3.isin(HI)], {}, None),
         ("Conditional PT: outcome regression on covariates", dec, {}, COVS),
         ("High-income comparisons + covariates", dec[dec.iso3.isin(HI)], {}, COVS)]
rows = []
for name, df_, kw, covs in SPECS:
    dsp = SD(df_, **kw)
    for k in DECOMP:
        rows.append(row(est(dsp, k, covs), dsp, {"spec": name, "label": LABEL[k]}))
pd.DataFrame(rows).to_csv(OUT_T / "T3b_identification.csv", index=False)
print("T3 done")

# ======================================================= Table 4: energy accounting convention
dpec = panel[panel[[raw(k) for k in ["d_log_e", "d_log_e_pec", "d_log_s", "d_log_s_pec"]]].notna().all(1)]
dp = SD(dpec)
pd.DataFrame([row(est(dp, k), dp, {"label": LABEL[k]}) for k in ["d_log_e", "d_log_e_pec", "d_log_s", "d_log_s_pec"]]
             ).to_csv(OUT_T / "T4_energy_accounting.csv", index=False)

# ======================================================= Table 5: mechanisms (with robustness)
rows = []
for name, df_, kw, covs in [("Primary", panel, {}, None),
                            ("High-income comparisons", panel[panel.iso3.isin(HI)], {}, None),
                            ("Conditional PT (covariates)", panel, {}, COVS),
                            ("Drop 2005 EU ETS cohort", panel[panel.first_treated_year != 2005], {}, None),
                            ("Never-treated comparisons", panel, {"control": "never"}, None)]:
    dm = SD(df_, **kw)
    for k, lab in MECH.items():
        r = est(dm, k, covs)
        rows.append(row(r, dm, {"spec": name, "label": lab}))
        if name == "Primary":
            r.event.assign(outcome=k).to_csv(OUT_T / f"event_{k}.csv", index=False)
pd.DataFrame(rows).to_csv(OUT_T / "T5_mechanisms.csv", index=False)
print("T5 done")


# ======================================================= Table 6: heterogeneity & dose-response
def keep_adopters(df, keep):
    return df[~df.iso3.isin(set(adopt.index) - set(keep))]


med = DOSE.median()
GROUPS = {"High price (ECP above median)": DOSE[DOSE > med].index,
          "Low price (ECP at/below median)": DOSE[DOSE <= med].index,
          "Carbon tax first": adopt[adopt.instrument == "tax"].index,
          "ETS first": adopt[adopt.instrument == "ets"].index,
          "EU members": adopt[adopt.eu == 1].index,
          "Non-EU adopters": adopt[adopt.eu == 0].index}
rows = []
for gname, iso in GROUPS.items():
    for comp, base_df in [("All comparisons", dec), ("High-income comparisons", dec[dec.iso3.isin(HI)])]:
        dh = SD(keep_adopters(base_df, iso))
        for k in DECOMP:
            rows.append(row(est(dh, k), dh, {"group": gname, "comparison": comp, "label": LABEL[k], "n_group": len(iso)}))
    dh = SD(keep_adopters(panel, iso))
    for k in ["d_low_carbon_share_elec", "d_coal_share_elec", "d_renewables_share_energy"]:
        rows.append(row(est(dh, k), dh, {"group": gname, "comparison": "All comparisons", "label": MECH[k], "n_group": len(iso)}))
pd.DataFrame(rows).to_csv(OUT_T / "T6_heterogeneity.csv", index=False)


def unit_effects(df, outcome, E=8, bw=BW):
    """Unit-level ATT_i = mean_{e=0..E} [(y_it - ybar_i,pre) - mean over clean comparisons]."""
    wide = df.pivot_table(index="iso3", columns="year", values=outcome)
    G = df.groupby("iso3")["first_treated_year"].first()
    out = {}
    for iso, g in G.dropna().items():
        g = int(g)
        pre = [y for y in range(g - bw, g) if y in wide.columns]
        if len(pre) < 3:
            continue
        ybar = wide[pre].mean(axis=1, skipna=True).where(wide[pre].notna().sum(1) >= 3)
        vals = []
        for e in range(0, E + 1):
            t = g + e
            if t not in wide.columns or pd.isna(wide.at[iso, t]) or pd.isna(ybar.get(iso)):
                continue
            ctrl = [u for u in wide.index if pd.isna(G[u]) or G[u] > t]
            dy = wide[t] - ybar
            vals.append(dy[iso] - dy[ctrl].mean())
        if len(vals) >= 3:
            out[iso] = np.mean(vals)
    return pd.Series(out)


rows, frames = [], {}
for k, src in [("d_log_C", dec), ("d_log_g", dec), ("d_log_CY", dec), ("d_log_e", dec), ("d_log_s", dec),
               ("d_log_phi", dec), ("d_low_carbon_share_elec", panel), ("d_coal_share_elec", panel)]:
    ue = unit_effects(src, raw(k)).rename("att_i").to_frame().join(DOSE.rename("ecp")).dropna()
    frames[k] = ue
    fit = sm.OLS(ue["att_i"], sm.add_constant(np.log1p(ue[["ecp"]]))).fit(cov_type="HC3")
    rho, prho = spearmanr(ue["ecp"], ue["att_i"])
    rows.append({"outcome": k, "label": LABEL.get(k, MECH.get(k)), "n_units": len(ue),
                 "slope_per_log1p_usd": fit.params["ecp"], "se_hc3": fit.bse["ecp"], "p": fit.pvalues["ecp"],
                 "spearman_rho": rho, "spearman_p": prho})
pd.DataFrame(rows).to_csv(OUT_T / "T6b_dose_response.csv", index=False)
pd.concat(frames, names=["outcome", "iso3"]).to_csv(OUT_T / "T6c_unit_effects.csv")
print("T6 done")

# ======================================================= Table 7: robustness
thr = panel.copy()
thr["first_treated_year"] = thr.iso3.map(thr[thr.coverage >= 0.10].groupby("iso3").year.min())
ROB = [("Primary", dec, {}, None, False),
       ("Anticipation = 1 year", dec, {"anticipation": 1}, None, False),
       ("Drop 2005 EU ETS cohort", dec[dec.first_treated_year != 2005], {}, None, False),
       ("Drop CAN & USA (sub-national pricing)", dec[~dec.iso3.isin(["CAN", "USA"])], {}, None, False),
       ("Post-1995 data only (drop transition years)", dec[dec.year >= 1996], {}, None, False),
       ("Drop China", dec[dec.iso3 != "CHN"], {}, None, False),
       ("Trim country-years with extreme growth (>p99.5)",
        dec[~(dec[kraw].abs() > dec[kraw].abs().quantile(0.995)).any(axis=1)], {}, None, False),
       ("Treatment: coverage >= 10% of emissions", thr[thr[kraw + [raw("d_log_C")]].notna().all(1)], {}, None, False),
       ("Winsorised outcomes (1/99)", dec, {}, None, True),
       ("Event window e = 0..5", dec, {}, None, False),
       ("Covariates incl. industry share (1990+)", dec[dec.year >= 1990], {}, COVS + ["industry_pct_gdp"], False)]
rows = []
for name, df_, kw, covs, wins in ROB:
    dr = SD(df_, **kw)
    for k in CORE + ["d_log_e", "d_log_s", "d_log_phi"]:
        y = k if wins else raw(k)
        r = dr.fit(y, covariates=covs, base="universal")
        if name == "Event window e = 0..5":
            dr._aggregate(r, balance_e=5)
        rows.append(row(r, dr, {"check": name, "label": LABEL[k]}))
pd.DataFrame(rows).to_csv(OUT_T / "T7_robustness.csv", index=False)

try:  # Gardner (2022) two-stage DiD, static, as an alternative heterogeneity-robust estimator
    import pyfixest as pf
    g2 = dec.copy()
    g2["treat"] = ((g2.first_treated_year.notna()) & (g2.year >= g2.first_treated_year)).astype(int)
    g2 = g2[g2.groupby("iso3").treat.transform("min") == 0]   # unit FE need untreated years
    rows = []
    for samp, df_ in [("All comparisons", g2), ("High-income comparisons", g2[g2.iso3.isin(HI)])]:
        for k in DECOMP:
            dk = df_[["iso3", "year", "treat", raw(k)]].dropna().reset_index(drop=True)
            f = pf.did2s(dk, yname=raw(k), first_stage="~ 0 | iso3 + year", second_stage="~ treat",
                         treatment="treat", cluster="iso3")
            tb = f.tidy().loc["treat"]
            rows.append({"sample": samp, "outcome": k, "label": LABEL[k], "att": tb["Estimate"],
                         "se": tb["Std. Error"], "p": tb["Pr(>|t|)"]})
    pd.DataFrame(rows).to_csv(OUT_T / "T7b_gardner_did2s.csv", index=False)
except Exception as ex:  # pragma: no cover
    LOG["did2s_error"] = repr(ex)
print("T7 done")

# ======================================================= Table 8: RI + sensitivity
rows, draws = [], {}
for k, src in [("d_log_C", dec), ("d_log_g", dec), ("d_log_CY", dec),
               ("d_low_carbon_share_elec", panel), ("d_renewables_share_energy", panel), ("d_coal_share_elec", panel)]:
    dk = SD(src)
    ri = dk.randomization_inference(raw(k), n_perm=N_PERM, agg="balanced")
    draws[k] = ri["draws"]
    hon = dk.honest_rm(est(dk, k))
    hon.assign(outcome=k).to_csv(OUT_T / f"T8b_honest_{k}.csv", index=False)
    rows.append({"outcome": k, "label": LABEL.get(k, MECH.get(k)), "att_balanced": ri["att"], "ri_p": ri["ri_p"],
                 "n_perm": ri["n_perm"], "breakdown_Mbar": hon.attrs["breakdown_Mbar"],
                 "ci_Mbar0.5": f"[{hon.loc[hon.Mbar == 0.5, 'lo'].iat[0]:.4f}, {hon.loc[hon.Mbar == 0.5, 'hi'].iat[0]:.4f}]",
                 "ci_Mbar1": f"[{hon.loc[hon.Mbar == 1.0, 'lo'].iat[0]:.4f}, {hon.loc[hon.Mbar == 1.0, 'hi'].iat[0]:.4f}]"})
    print("RI", k, round(ri["ri_p"], 3))
pd.DataFrame(rows).to_csv(OUT_T / "T8_inference.csv", index=False)
np.savez(OUT_T / "ri_draws.npz", **draws)

# ======================================================= Table 9: synthetic control, all adopters
rows, gaps_all = [], []
for v, src in [("log_CY", dec), ("log_C", dec), ("log_g", dec), ("log_P", dec), ("low_carbon_share_elec", panel)]:
    cases, pooled, gaps = v2_scm.run_all(src, v)
    cases.assign(outcome=v).to_csv(OUT_T / f"T9b_scm_cases_{v}.csv", index=False)
    if not gaps.empty:
        gaps_all.append(gaps.merge(cases[["iso3", "good_fit"]], on="iso3").assign(outcome=v))
    for lab, pr in pooled.items():
        rows.append({"outcome": v, "cases": lab, **pr})
pd.DataFrame(rows).to_csv(OUT_T / "T9_scm_pooled.csv", index=False)
if gaps_all:
    pd.concat(gaps_all, ignore_index=True).to_csv(OUT_T / "scm_gaps.csv", index=False)

(OUT_T / "run_log.json").write_text(json.dumps(LOG, indent=2, default=float))
print("done", LOG)
