"""
Fetch the long-horizon (1970-2023) World Development Indicators needed by the v2
design directly from the World Bank API v2, and save them to
data/raw/world_bank/wdi_long.csv. Run once:  python -m src.fetch_wdi_long

Extends the original 1990-onward WDI extract so that the earliest carbon-pricing
adopters (Finland/Poland 1990, Norway/Sweden 1991, Denmark 1992) have a genuine
pre-treatment window, and adds the series used to convert WCPD carbon prices to
constant US dollars and to model selection into treatment.
"""
import json
import time
import urllib.request
from pathlib import Path

import pandas as pd

INDICATORS = {
    "NY.GDP.PCAP.KD": "gdp_per_capita",          # constant 2015 USD
    "NV.IND.TOTL.ZS": "industry_pct_gdp",
    "SP.URB.TOTL.IN.ZS": "urban_pct",
    "NE.TRD.GNFS.ZS": "trade_pct_gdp",
    "SP.POP.TOTL": "population_wdi",
    "NY.GDP.TOTL.RT.ZS": "resource_rents_pct_gdp",  # total natural resource rents
    "NY.GDP.PETR.RT.ZS": "oil_rents_pct_gdp",
    "EG.IMP.CONS.ZS": "energy_imports_pct",         # net energy imports, % of energy use
    "PA.NUS.FCRF": "fx_lcu_per_usd",                # official exchange rate
    "NY.GDP.DEFL.ZS": "gdp_deflator",
}
OUT = Path(__file__).resolve().parent.parent / "data" / "raw" / "world_bank" / "wdi_long.csv"


def _fetch(indicator: str, start: int = 1970, end: int = 2023) -> pd.DataFrame:
    url = (f"https://api.worldbank.org/v2/country/all/indicator/{indicator}"
           f"?format=json&per_page=20000&date={start}:{end}")
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                payload = json.loads(r.read().decode())
            break
        except Exception:
            time.sleep(3 * (attempt + 1))
    else:
        raise RuntimeError(f"failed to fetch {indicator}")
    rows = [{"iso3": d["countryiso3code"], "year": int(d["date"]), "value": d["value"]}
            for d in payload[1] if d["countryiso3code"]]
    return pd.DataFrame(rows)


def fetch_all() -> pd.DataFrame:
    frames = []
    for code, name in INDICATORS.items():
        df = _fetch(code).rename(columns={"value": name})
        frames.append(df.set_index(["iso3", "year"]))
        print(f"  {code:20s} -> {name:24s} {df[name].notna().sum():6d} obs")
    out = pd.concat(frames, axis=1).reset_index()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False)
    return out


if __name__ == "__main__":
    fetch_all()
    print(f"saved {OUT}")
