"""
Consolidate the World Carbon Pricing Database (Dolphin & Xiahou, 2022, Sci Data;
https://github.com/g-dolphin/WorldCarbonPricingDatabase, CC BY-NC-SA 4.0) national
sector-fuel level CSVs into a single jurisdiction-year treatment panel.

Raw files are one CSV per jurisdiction, at the (year x IPCC sector-fuel) level, with
0/1 `tax` and `ets` coverage flags. The IPCC code "0" row is a placeholder (always 0)
in the source data, not a genuine whole-economy aggregate, so whole-economy coverage
must be derived from the disaggregated sector-fuel rows.
"""
import pandas as pd
from pathlib import Path

def get_carbon_pricing_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "data" / "raw" / "carbon_pricing" / "_dataset" / "data" / "CO2" / "national"

def build_jurisdiction_year_panel() -> pd.DataFrame:
    """
    Collapse every national sector-fuel CSV into one row per (jurisdiction, year) with:
      - any_tax, any_ets: 1 if ANY sector-fuel line was covered by a tax/ETS that year
      - coverage_share_tax/ets: share of recorded sector-fuel lines covered (0-1)
      - tax_rate_mean, ets_price_mean: mean price among covered lines (USD/currency as reported)
    """
    src_dir = get_carbon_pricing_dir()
    files = sorted(src_dir.glob("wcpd_co2_*.csv"))
    if not files:
        raise FileNotFoundError(f"No WCPD national CSVs found in {src_dir}")

    rows = []
    for f in files:
        df = pd.read_csv(f, na_values=["NA"])
        # drop the placeholder economy-wide rows (ipcc_code == "0"); keep disaggregated lines only
        df = df[df["ipcc_code"].astype(str) != "0"]
        if df.empty:
            continue
        g = df.groupby(["jurisdiction", "year"]).agg(
            any_tax=("tax", lambda s: int((s.fillna(0) > 0).any())),
            any_ets=("ets", lambda s: int((s.fillna(0) > 0).any())),
            coverage_share_tax=("tax", lambda s: float((s.fillna(0) > 0).mean())),
            coverage_share_ets=("ets", lambda s: float((s.fillna(0) > 0).mean())),
            tax_rate_mean=("tax_rate_incl_ex_clcu", "mean"),
            ets_price_mean=("ets_price", "mean"),
        ).reset_index()
        rows.append(g)

    panel = pd.concat(rows, ignore_index=True)
    panel["any_carbon_price"] = ((panel["any_tax"] == 1) | (panel["any_ets"] == 1)).astype(int)
    return panel

def add_treatment_timing(panel: pd.DataFrame) -> pd.DataFrame:
    """
    Add first-adoption year (the Callaway-Sant'Anna 'group' variable) per jurisdiction.
    Jurisdictions never observed with any_carbon_price==1 get first_treated_year = NaN
    (never-treated / control group).
    """
    panel = panel.sort_values(["jurisdiction", "year"]).copy()
    adopted = panel[panel["any_carbon_price"] == 1].groupby("jurisdiction")["year"].min()
    panel["first_treated_year"] = panel["jurisdiction"].map(adopted)
    panel["event_time"] = panel["year"] - panel["first_treated_year"]
    return panel

if __name__ == "__main__":
    panel = build_jurisdiction_year_panel()
    panel = add_treatment_timing(panel)
    n_adopters = panel.loc[panel["any_carbon_price"] == 1, "jurisdiction"].nunique()
    n_total = panel["jurisdiction"].nunique()
    print(f"Jurisdictions: {n_total}, adopters (ever-treated): {n_adopters}")
    print(panel.groupby("jurisdiction")["first_treated_year"].first().dropna().sort_values().head(15))
