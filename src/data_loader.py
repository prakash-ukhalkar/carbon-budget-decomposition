"""Loader for the World Bank Worldwide Governance Indicators (descriptive covariates only)."""
import pandas as pd
from pathlib import Path


def get_data_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "data"


def load_raw_wgi() -> pd.DataFrame:
    """Return WGI governance estimates as a long iso3-year panel."""
    p = get_data_dir() / "raw" / "world_bank" / "wgidataset_with_sourcedata-2025.xlsx"
    if not p.exists():
        raise FileNotFoundError(f"Raw WGI data not found at {p}")

    wgi_map = {
        'rq': 'regulatory_quality',
        'rl': 'rule_of_law',
        'ge': 'govt_effectiveness',
        'cc': 'control_corruption',
    }
    dfs = []
    for sheet, col_name in wgi_map.items():
        tmp = pd.read_excel(p, sheet_name=sheet)
        tmp = tmp[['Economy (code)', 'Year', 'Governance estimate (approx. -2.5 to +2.5)']]
        tmp.columns = ['iso3', 'year', col_name]
        dfs.append(tmp)

    df_wgi = dfs[0]
    for df in dfs[1:]:
        df_wgi = pd.merge(df_wgi, df, on=['iso3', 'year'], how='outer')

    df_wgi = df_wgi.dropna(subset=list(wgi_map.values()), how='all')
    return df_wgi
