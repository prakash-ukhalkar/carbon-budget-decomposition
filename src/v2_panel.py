"""
v2 analysis panel: long-horizon (1971-2022) country-year panel with a five-factor
Kaya identity, two primary-energy accounting conventions, and a continuous
fuel-emissions-weighted carbon-price treatment intensity.

Five-factor Kaya identity (fossil-fuel combustion CO2, C):

    C = P * (Y/P) * (E/Y) * (E_f/E) * (C/E_f)
        P   population
        g   affluence (GDP per capita, constant 2015 USD)
        e   energy intensity of GDP          -- efficiency / structure channel
        s   fossil share of primary energy   -- decarbonisation of the energy mix
        phi CO2 per unit of fossil energy    -- inter-fossil switching (coal -> gas/oil)

so that d log C = d log P + d log g + d log e + d log s + d log phi holds exactly.
The usual four-factor carbon intensity f = C/E factorises as f = s * phi, which lets the
fuel-mix shift (s) be separated from coal-to-gas switching (phi).

Energy is measured under two conventions:
  * substitution method (OWID/Energy Institute default): non-fossil electricity is
    grossed up to the fossil input that would have produced it;
  * physical energy content (PEC, IEA/Eurostat convention): hydro, wind and solar
    electricity counted 1:1, nuclear at 33% thermal efficiency.
Under PEC, replacing thermal generation with wind/solar mechanically lowers measured
primary energy (conversion losses vanish), so a renewables shift shows up partly as
an "energy-intensity" improvement. Comparing the two conventions isolates how much of
any measured efficiency effect is an accounting artefact of the fuel-mix shift.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pycountry

from src.carbon_pricing import get_carbon_pricing_dir
from src.preprocessing import COUNTRY_NAME_OVERRIDES, resolve_country_iso3

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
START, END = 1971, 2022
MIN_POP = 1_000_000          # mean population threshold (excludes micro-states)
WINSOR = (0.01, 0.99)

# EU accession years (membership in force on 1 Jan of the year, or year of accession)
EU_ACCESSION = {
    "BEL": 1958, "FRA": 1958, "DEU": 1958, "ITA": 1958, "LUX": 1958, "NLD": 1958,
    "DNK": 1973, "IRL": 1973, "GBR": 1973, "GRC": 1981, "PRT": 1986, "ESP": 1986,
    "AUT": 1995, "FIN": 1995, "SWE": 1995,
    "CYP": 2004, "CZE": 2004, "EST": 2004, "HUN": 2004, "LVA": 2004, "LTU": 2004,
    "MLT": 2004, "POL": 2004, "SVK": 2004, "SVN": 2004,
    "BGR": 2007, "ROU": 2007, "HRV": 2013,
}
EU_EXIT = {"GBR": 2020}
# EEA states inside the EU ETS without EU membership
EEA_ETS = {"NOR": 2008, "ISL": 2008, "LIE": 2008}

CURRENCY_COUNTRY = {
    "AUD": "AUS", "CHF": "CHE", "CNY": "CHN", "COP": "COL", "DKK": "DNK", "GBP": "GBR",
    "ISK": "ISL", "JPY": "JPN", "KRW": "KOR", "KZT": "KAZ", "MXN": "MEX", "NOK": "NOR",
    "NZD": "NZL", "PLN": "POL", "SEK": "SWE", "SGD": "SGP", "UAH": "UKR", "ZAR": "ZAF",
}
DEM_PER_EUR = 1.95583  # irrevocable conversion rate, used for EUR before 1999

KAYA5 = ["d_log_P", "d_log_g", "d_log_e", "d_log_s", "d_log_phi"]


# --------------------------------------------------------------------------- loaders
def _sovereign_iso3() -> set:
    return {c.alpha_3 for c in pycountry.countries} | {"XKX"}


def load_owid() -> pd.DataFrame:
    co2 = pd.read_csv(RAW / "owid" / "owid-co2-data.csv",
                      usecols=["iso_code", "country", "year", "co2", "coal_co2", "oil_co2",
                               "gas_co2", "flaring_co2", "gdp", "population"])
    en = pd.read_csv(RAW / "owid" / "owid-energy-data.csv")
    keep = ["iso_code", "year", "primary_energy_consumption", "fossil_fuel_consumption",
            "coal_consumption", "oil_consumption", "gas_consumption",
            "nuclear_electricity", "hydro_electricity", "wind_electricity", "solar_electricity",
            "other_renewable_exc_biofuel_electricity", "biofuel_consumption",
            "renewables_share_energy", "fossil_share_energy", "nuclear_share_energy",
            "coal_share_energy", "gas_share_energy", "oil_share_energy",
            "low_carbon_share_elec", "fossil_share_elec", "renewables_share_elec",
            "coal_share_elec", "carbon_intensity_elec", "electricity_generation"]
    en = en[[c for c in keep if c in en.columns]]
    df = co2.merge(en, on=["iso_code", "year"], how="left")
    df = df[df["iso_code"].notna() & ~df["iso_code"].astype(str).str.startswith("OWID")]
    return df.rename(columns={"iso_code": "iso3", "gdp": "gdp_maddison", "population": "population_owid"})


def load_wdi() -> pd.DataFrame:
    return pd.read_csv(RAW / "world_bank" / "wdi_long.csv")


def load_wgi() -> pd.DataFrame:
    from src.data_loader import load_raw_wgi
    return load_raw_wgi()


# --------------------------------------------------------------------- carbon price
def _fx_table(wdi: pd.DataFrame) -> pd.DataFrame:
    """LCU-per-USD by (currency, year), plus US GDP deflator (2015=100) for deflating."""
    rows = []
    for cur, iso in CURRENCY_COUNTRY.items():
        s = wdi.loc[wdi["iso3"] == iso, ["year", "fx_lcu_per_usd"]].assign(curr=cur)
        rows.append(s)
    emu = wdi.loc[wdi["iso3"] == "EMU", ["year", "fx_lcu_per_usd"]].dropna()
    deu = wdi.loc[(wdi["iso3"] == "DEU") & (wdi["year"] < 1999), ["year", "fx_lcu_per_usd"]].copy()
    deu["fx_lcu_per_usd"] = deu["fx_lcu_per_usd"] / DEM_PER_EUR
    rows.append(pd.concat([deu, emu]).assign(curr="EUR"))
    rows.append(pd.DataFrame({"year": range(START, END + 1), "fx_lcu_per_usd": 1.0, "curr": "USD"}))
    fx = pd.concat(rows).dropna()
    defl = wdi.loc[wdi["iso3"] == "USA", ["year", "gdp_deflator"]].set_index("year")["gdp_deflator"]
    defl = defl / defl.loc[2015]
    fx["usd2015_per_lcu"] = 1.0 / fx["fx_lcu_per_usd"] / fx["year"].map(defl)
    return fx[["curr", "year", "usd2015_per_lcu"]]


def build_carbon_price_panel(wdi: pd.DataFrame) -> pd.DataFrame:
    """
    Jurisdiction-year treatment panel from the WCPD sector-fuel files, restricted to
    fuel-combustion lines (IPCC 1A*). For each fuel (coal, oil, gas) it records
      cov_f   share of 1A sector lines carrying any explicit carbon price
      price_f mean real price (2015 USD/tCO2) over all 1A lines (0 where uncovered),
    summing tax and ETS prices where schemes overlap. Fuel aggregates are weighted
    with fuel-specific CO2 weights downstream (build_panel).
    """
    fx = _fx_table(wdi)
    out = []
    for f in sorted(get_carbon_pricing_dir().glob("wcpd_co2_*.csv")):
        d = pd.read_csv(f, na_values=["NA"], low_memory=False)
        d = d[d["ipcc_code"].astype(str).str.startswith("1A")]
        if d.empty:
            continue
        price = np.zeros(len(d))
        for flag, p, cur in [("tax", "tax_rate_incl_ex_clcu", "tax_curr_code"),
                             ("ets", "ets_price", "ets_curr_code"),
                             (None, "ets_2_price", "ets_2_curr_code")]:
            conv = d[[cur, "year"]].astype({cur: str}).merge(fx, left_on=[cur, "year"], right_on=["curr", "year"],
                                          how="left")["usd2015_per_lcu"].to_numpy()
            on = (d[flag].fillna(0) > 0).to_numpy() if flag else d[p].notna().to_numpy()
            price += np.where(on, np.nan_to_num(d[p].to_numpy(dtype=float) * conv), 0.0)
        d = d.assign(price_usd=price,
                     covered=((d["tax"].fillna(0) > 0) | (d["ets"].fillna(0) > 0)).astype(float),
                     is_tax=(d["tax"].fillna(0) > 0).astype(float),
                     is_ets=(d["ets"].fillna(0) > 0).astype(float))
        d["Product"] = d["Product"].fillna("Other")
        sec = d["ipcc_code"].astype(str).str[:3].map(
            {"1A1": "power", "1A2": "industry", "1A3": "transport"}).fillna("buildings")
        d = d.assign(sector=sec)
        g = (d.groupby(["jurisdiction", "year", "sector"])
               .agg(cov=("covered", "mean"), price=("price_usd", "mean"),
                    tax=("is_tax", "max"), ets=("is_ets", "max"))
               .reset_index())
        # tax- and ETS-specific coverage by sector (instrument split)
        g2 = (d.groupby(["jurisdiction", "year", "sector"])
                .agg(covtax=("is_tax", "mean"), covets=("is_ets", "mean")).reset_index())
        out.append(g.merge(g2, on=["jurisdiction", "year", "sector"]))
    cp = pd.concat(out, ignore_index=True)
    wide = cp.pivot_table(index=["jurisdiction", "year"], columns="sector",
                          values=["cov", "price", "covtax", "covets"]).fillna(0.0)
    wide.columns = [f"{v}_{p}" for v, p in wide.columns]
    inst = cp.groupby(["jurisdiction", "year"])[["tax", "ets"]].max()
    wide = wide.join(inst).reset_index()

    wb_names = {"Bahamas_The": "BHS", "Congo_Dem_Rep": "COD", "Congo_Rep": "COG",
                "Egypt_Arab_Rep": "EGY", "Gambia_The": "GMB", "Hong_Kong_SAR_China": "HKG",
                "Iran_Islamic_Rep": "IRN", "Korea_Dem_Rep": "PRK", "Korea_Rep": "KOR",
                "Lao_PDR": "LAO", "Macao_SAR_China": "MAC", "St_Kitts_and_Nevis": "KNA",
                "St_Lucia": "LCA", "St_Vincent_and_the_Grenadines": "VCT", "Swaziland": "SWZ",
                "Taiwan_China": "TWN", "Venezuela_RB": "VEN", "West_Bank_and_Gaza": "PSE",
                "Yemen_Rep": "YEM"}

    def _iso(name):
        import re
        key = re.sub(r"[^A-Za-z]+", "_", name).strip("_")
        if key in wb_names:
            return wb_names[key]
        clean = name.replace("_", " ")
        return COUNTRY_NAME_OVERRIDES.get(clean) or resolve_country_iso3(clean)
    wide["iso3"] = wide["jurisdiction"].map(_iso)
    return wide.dropna(subset=["iso3"]).drop(columns="jurisdiction")


# ---------------------------------------------------------------------- main panel
def _winsorize(s: pd.Series, lo=WINSOR[0], hi=WINSOR[1]) -> pd.Series:
    ql, qh = s.quantile([lo, hi])
    return s.clip(ql, qh)


def build_panel(save: bool = True) -> pd.DataFrame:
    owid, wdi = load_owid(), load_wdi()
    df = owid.merge(wdi, on=["iso3", "year"], how="left")
    df = df.merge(load_wgi(), on=["iso3", "year"], how="left")
    df = df[(df["year"] >= START - 1) & (df["year"] <= END)]

    # ---- sample: sovereign states, >= 1m mean population, WDI GDP available
    df = df[df["iso3"].isin(_sovereign_iso3())]
    pop = df.groupby("iso3")["population_wdi"].mean()
    df = df[df["iso3"].isin(pop[pop >= MIN_POP].index)]

    # ---- Kaya factors
    df["C"] = df[["coal_co2", "oil_co2", "gas_co2"]].sum(axis=1, min_count=1)     # MtCO2
    df.loc[df["co2"].isna(), "C"] = np.nan
    df["P"] = df["population_wdi"]
    df["Y"] = df["gdp_per_capita"] * df["P"]                                        # 2015 USD
    df["E"] = df["primary_energy_consumption"]                                      # TWh, substitution
    df["Ef"] = df["fossil_fuel_consumption"]
    nonfossil_pec = (df["nuclear_electricity"].fillna(0) / 0.33
                     + df[["hydro_electricity", "wind_electricity", "solar_electricity",
                           "other_renewable_exc_biofuel_electricity", "biofuel_consumption"]]
                     .fillna(0).sum(axis=1))
    df["E_pec"] = df["Ef"] + nonfossil_pec
    for c in ["C", "P", "Y", "E", "Ef", "E_pec"]:
        df.loc[df[c] <= 0, c] = np.nan

    df["g"] = df["Y"] / df["P"]
    df["e"] = df["E"] / df["Y"]
    df["s"] = df["Ef"] / df["E"]
    df["phi"] = df["C"] / df["Ef"]
    df["f"] = df["C"] / df["E"]
    df["e_pec"] = df["E_pec"] / df["Y"]
    df["s_pec"] = df["Ef"] / df["E_pec"]
    df["coal_share_fossil"] = df["coal_consumption"] / df["Ef"] * 100

    df = df.sort_values(["iso3", "year"]).reset_index(drop=True)
    grp = df.groupby("iso3")
    consecutive = grp["year"].diff() == 1
    for v in ["C", "P", "g", "e", "s", "phi", "f", "e_pec", "s_pec", "E", "Y"]:
        df[f"log_{v}"] = np.log(df[v])
        df[f"d_log_{v}"] = grp[f"log_{v}"].diff().where(consecutive)
    for v in ["renewables_share_energy", "fossil_share_energy", "nuclear_share_energy",
              "coal_share_fossil", "low_carbon_share_elec", "coal_share_elec",
              "industry_pct_gdp"]:
        df[f"d_{v}"] = grp[v].diff().where(consecutive)
    df["d_log_ci_elec"] = grp["carbon_intensity_elec"].transform(
        lambda s: np.log(s.where(s > 0))).groupby(df["iso3"]).diff().where(consecutive)

    # emissions intensity of GDP: C/Y = e * s * phi (energy-system channels only)
    df["log_CY"] = df["log_e"] + df["log_s"] + df["log_phi"]
    df["d_log_CY"] = df["d_log_e"] + df["d_log_s"] + df["d_log_phi"]

    # exactness check of the five-factor identity on raw (un-winsorised) data
    resid = df["d_log_C"] - df[KAYA5].sum(axis=1, min_count=5)
    df.attrs["kaya_max_abs_residual"] = float(resid.abs().max())

    # winsorise growth outcomes (pooled 1/99 percentiles); keep raw copies
    growth = [c for c in df.columns if c.startswith("d_")]
    for c in growth:
        df[f"{c}_raw"] = df[c]
        df[c] = _winsorize(df[c])

    # ---- treatment
    cp = build_carbon_price_panel(wdi)
    df = df.merge(cp, on=["iso3", "year"], how="left")
    for c in [c for c in cp.columns if c not in ("iso3", "year")]:
        df[c] = df[c].fillna(0.0)
    # emissions-weighted coverage and carbon price (Dolphin, Pollitt & Newbery 2020 style):
    # sector weights = sector share of fuel-combustion CO2 (WDI/CAIT sector emissions),
    # buildings/other = residual; weights carried forward/backward within country.
    sec = pd.read_csv(RAW / "wdi" / "wdi_sector_emissions.csv")
    df = df.merge(sec[["iso3", "year", "co2_power", "co2_transport", "co2_industry"]],
                  on=["iso3", "year"], how="left")
    for c in ["co2_power", "co2_transport", "co2_industry"]:
        df[c] = df.groupby("iso3")[c].transform(lambda s: s.ffill().bfill())
    df["co2_buildings"] = (df["C"] - df[["co2_power", "co2_transport", "co2_industry"]].sum(axis=1)).clip(lower=0)
    S = df[["co2_power", "co2_industry", "co2_transport", "co2_buildings"]].to_numpy(float)
    tot = np.nansum(S, axis=1, keepdims=True)
    Wsec = np.where(tot > 0, np.nan_to_num(S) / np.where(tot > 0, tot, 1), 0.25)
    secs = ["power", "industry", "transport", "buildings"]
    for k, name in enumerate(secs):
        df[f"w_{name}"] = Wsec[:, k]
    df["coverage"] = sum(df[f"w_{n}"] * df.get(f"cov_{n}", 0) for n in secs)
    df["coverage_tax"] = sum(df[f"w_{n}"] * df.get(f"covtax_{n}", 0) for n in secs)
    df["coverage_ets"] = sum(df[f"w_{n}"] * df.get(f"covets_{n}", 0) for n in secs)
    df["ecp"] = sum(df[f"w_{n}"] * df.get(f"price_{n}", 0) for n in secs)   # 2015 USD/tCO2
    df["treated"] = (df["coverage"] > 0).astype(int)
    first = df[df["treated"] == 1].groupby("iso3")["year"].min()
    df["first_treated_year"] = df["iso3"].map(first)
    first_tax = df[df["tax"] > 0].groupby("iso3")["year"].min()
    first_ets = df[df["ets"] > 0].groupby("iso3")["year"].min()
    df["first_tax_year"] = df["iso3"].map(first_tax)
    df["first_ets_year"] = df["iso3"].map(first_ets)
    df["first_instrument"] = np.select(
        [df["first_tax_year"].notna() & (df["first_tax_year"] <= df["first_ets_year"].fillna(9999)),
         df["first_ets_year"].notna()], ["tax", "ets"], default="none")

    # ---- EU / EU-ETS membership (confounder: RES & efficiency directives)
    df["eu_member"] = [int(EU_ACCESSION.get(i, 9999) <= y < EU_EXIT.get(i, 9999))
                       for i, y in zip(df["iso3"], df["year"])]
    df["eu_ever"] = df["iso3"].isin(EU_ACCESSION.keys()).astype(int)
    df["eu_ets_2005_cohort"] = ((df["first_treated_year"] == 2005)).astype(int)

    # ---- baseline (pre-1990 or first-available) covariates for selection
    df["log_gdp_pc"] = np.log(df["gdp_per_capita"])
    df = df[(df["year"] >= START) & (df["year"] <= END)].reset_index(drop=True)
    if save:
        out = ROOT / "data" / "processed" / "v2_panel.csv"
        df.to_csv(out, index=False)
    return df


if __name__ == "__main__":
    p = build_panel()
    print("countries", p["iso3"].nunique(), "rows", len(p))
    print("treated", p.groupby("iso3")["treated"].max().sum())
    print("kaya residual", p.attrs.get("kaya_max_abs_residual"))
    print(p.groupby("iso3")["first_treated_year"].first().dropna().sort_values().to_string())
