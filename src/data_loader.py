import pandas as pd
from pathlib import Path

def get_project_root() -> Path:
    return Path(__file__).resolve().parent.parent

def get_data_dir() -> Path:
    return get_project_root() / "data"

def check_raw_files() -> bool:
    raw_dir = get_data_dir() / "raw"
    files = [
        raw_dir / "owid" / "owid-co2-data.csv",
        raw_dir / "owid" / "owid-energy-data.csv",
        raw_dir / "world_bank" / "wb_indicators.csv",
        raw_dir / "world_bank" / "wgidataset_with_sourcedata-2025.xlsx",
        raw_dir / "carbon_pricing" / "_dataset" / "data" / "CO2" / "national",
    ]
    all_exist = True
    for f in files:
        if not f.exists():
            print(f"Missing raw file/dir: {f}")
            all_exist = False
    return all_exist

def load_raw_co2() -> pd.DataFrame:
    p = get_data_dir() / "raw" / "owid" / "owid-co2-data.csv"
    if not p.exists():
        raise FileNotFoundError(f"Raw CO2 data not found at {p}")
    return pd.read_csv(p)

def load_raw_energy() -> pd.DataFrame:
    p = get_data_dir() / "raw" / "owid" / "owid-energy-data.csv"
    if not p.exists():
        raise FileNotFoundError(f"Raw Energy data not found at {p}")
    return pd.read_csv(p)

def load_raw_wb() -> pd.DataFrame:
    p = get_data_dir() / "raw" / "world_bank" / "wb_indicators.csv"
    if not p.exists():
        raise FileNotFoundError(f"Raw WB indicators not found at {p}")
    return pd.read_csv(p)

def load_raw_wgi() -> pd.DataFrame:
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
