"""
Build the master country-year analysis panel used throughout the pipeline:
OWID CO2 + energy, World Bank WDI, Worldwide Governance Indicators, and the
World Carbon Pricing Database treatment-timing panel, all merged on (iso3, year).
"""
import pandas as pd

from src.data_loader import load_raw_co2, load_raw_energy, load_raw_wb, load_raw_wgi
from src.preprocessing import harmonize_countries, COUNTRY_NAME_OVERRIDES, resolve_country_iso3
from src.carbon_pricing import build_jurisdiction_year_panel, add_treatment_timing

ANALYSIS_START_YEAR = 1990
ANALYSIS_END_YEAR = 2022  # last year with carbon-pricing treatment coverage

ENERGY_COLS = [
    "iso3", "year", "renewables_share_energy", "fossil_share_energy", "nuclear_share_energy",
    "coal_share_energy", "gas_share_energy", "oil_share_energy", "low_carbon_share_energy",
]

CO2_COLS = [
    "iso3", "year", "country", "co2", "population", "gdp", "primary_energy_consumption",
]


def _harmonize_wcpd_jurisdiction(name: str) -> str | None:
    """WCPD jurisdiction names use underscores instead of spaces (e.g. 'Cabo_Verde')."""
    clean = name.replace("_", " ")
    if clean in COUNTRY_NAME_OVERRIDES:
        return COUNTRY_NAME_OVERRIDES[clean]
    return resolve_country_iso3(clean)


def load_carbon_pricing_panel() -> pd.DataFrame:
    panel = build_jurisdiction_year_panel()
    panel = add_treatment_timing(panel)
    panel["iso3"] = panel["jurisdiction"].map(_harmonize_wcpd_jurisdiction)
    panel = panel.dropna(subset=["iso3"]).drop(columns=["jurisdiction"])
    return panel


def build_master_panel() -> pd.DataFrame:
    co2 = harmonize_countries(load_raw_co2(), country_col="country")
    energy = harmonize_countries(load_raw_energy(), country_col="country")
    wb = load_raw_wb()
    wgi = load_raw_wgi()
    cp = load_carbon_pricing_panel()

    co2 = co2[[c for c in CO2_COLS if c in co2.columns]]
    energy = energy[[c for c in ENERGY_COLS if c in energy.columns]]

    panel = pd.merge(co2, energy, on=["iso3", "year"], how="inner")
    panel = pd.merge(panel, wb, on=["iso3", "year"], how="left", suffixes=("", "_wdi"))
    panel = pd.merge(panel, wgi, on=["iso3", "year"], how="left")
    panel = pd.merge(
        panel,
        cp[["iso3", "year", "any_tax", "any_ets", "any_carbon_price",
            "coverage_share_tax", "coverage_share_ets", "tax_rate_mean", "ets_price_mean",
            "first_treated_year", "event_time"]],
        on=["iso3", "year"], how="left",
    )

    # jurisdictions never appearing in the WCPD file at all (not just untreated) are
    # true never-treated controls, not missing data -> fill treatment flags with 0/NaN group
    treated_isos = cp["iso3"].unique()
    never_in_wcpd = ~panel["iso3"].isin(treated_isos)
    for col in ["any_tax", "any_ets", "any_carbon_price"]:
        panel.loc[never_in_wcpd, col] = 0
    panel.loc[never_in_wcpd, ["coverage_share_tax", "coverage_share_ets"]] = 0.0

    # OWID gdp (constant-intl-$) has ~20% missingness; backfill with WDI gdp_per_capita x
    # population where OWID is missing, so the Kaya decomposition retains more country-years
    wdi_gdp = panel["gdp_per_capita"] * panel["population_wdi"]
    panel["gdp"] = panel["gdp"].fillna(wdi_gdp)

    panel = panel[(panel["year"] >= ANALYSIS_START_YEAR) & (panel["year"] <= ANALYSIS_END_YEAR)]
    panel = panel.sort_values(["iso3", "year"]).reset_index(drop=True)
    return panel
