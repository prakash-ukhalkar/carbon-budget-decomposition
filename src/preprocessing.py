import logging
import numpy as np
import pandas as pd
import pycountry

logger = logging.getLogger(__name__)

# Manual overrides for country names that pycountry can't resolve
COUNTRY_NAME_OVERRIDES = {
    "Bolivia": "BOL",
    "Brunei": "BRN",
    "Cape Verde": "CPV",
    "Congo": "COG",
    "Cote d'Ivoire": "CIV",
    "Czechia": "CZE",
    "Czech Republic": "CZE",
    "Democratic Republic of Congo": "COD",
    "East Timor": "TLS",
    "Eswatini": "SWZ",
    "Falkland Islands": "FLK",
    "Hong Kong": "HKG",
    "Iran": "IRN",
    "Kosovo": "XKX",
    "Laos": "LAO",
    "Macao": "MAC",
    "Moldova": "MDA",
    "North Korea": "PRK",
    "North Macedonia": "MKD",
    "Palestine": "PSE",
    "Russia": "RUS",
    "South Korea": "KOR",
    "Syria": "SYR",
    "Taiwan": "TWN",
    "Tanzania": "TZA",
    "Turkey": "TUR",
    "Turkiye": "TUR",
    "United Kingdom": "GBR",
    "United States": "USA",
    "Venezuela": "VEN",
    "Vietnam": "VNM",
}

NON_COUNTRY_ENTITIES = {
    "World", "Africa", "Asia", "Europe", "European Union (27)",
    "European Union (28)", "High-income countries", "Low-income countries",
    "Lower-middle-income countries", "Upper-middle-income countries",
    "North America", "Oceania", "South America", "Asia (excl. China and India)",
    "Europe (excl. EU-27)", "Europe (excl. EU-28)",
    "International transport", "Kuwaiti Oil Fires",
}

def resolve_country_iso3(name: str) -> str | None:
    if name in NON_COUNTRY_ENTITIES:
        return None
    if name in COUNTRY_NAME_OVERRIDES:
        return COUNTRY_NAME_OVERRIDES[name]
    try:
        country = pycountry.countries.lookup(name)
        return country.alpha_3
    except LookupError:
        try:
            results = pycountry.countries.search_fuzzy(name)
            if results:
                return results[0].alpha_3
        except Exception:
            pass
    return None

def harmonize_countries(df: pd.DataFrame, country_col: str = "country") -> pd.DataFrame:
    df = df.copy()
    if "iso_code" in df.columns:
        df["iso3"] = df["iso_code"]
    elif "iso3" in df.columns:
        # already has iso3
        pass
    elif df[country_col].str.len().mode().iloc[0] == 3 and df[country_col].str.isupper().all():
        df["iso3"] = df[country_col]
    else:
        df["iso3"] = df[country_col].map(resolve_country_iso3)
    
    df = df.dropna(subset=["iso3"])
    # Clean up any non-country codes or region codes
    df = df[df["iso3"].str.len() == 3]
    return df

def interpolate_panel_gaps(
    df: pd.DataFrame,
    group_col: str = "iso3",
    time_col: str = "year",
    value_cols: list = None,
    method: str = "linear",
    max_gap: int = 3,
) -> pd.DataFrame:
    df = df.copy()
    if value_cols is None:
        value_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        value_cols = [c for c in value_cols if c != time_col]

    def _interpolate_group(group):
        for col in value_cols:
            if col in group.columns:
                group[col] = group[col].interpolate(
                    method=method, limit=max_gap
                )
        return group

    df = df.sort_values([group_col, time_col])
    df = df.groupby(group_col, group_keys=False).apply(_interpolate_group)
    return df.reset_index(drop=True)
