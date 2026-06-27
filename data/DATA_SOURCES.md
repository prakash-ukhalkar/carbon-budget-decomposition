# Official Data Sources and Registry

This document lists the official datasets compiled and harmonized for the **Carbon Budget Decomposition** project, including their variables, official portals, and direct download links.

---

## 1. Emissions and Economic Baseline
*   **Source**: Our World in Data (OWID) CO₂ Database
*   **Provider**: Global Carbon Project / Our World in Data
*   **Official URL**: [https://github.com/owid/co2-data](https://github.com/owid/co2-data)
*   **Variables Extracted**:
    *   `co2`: Annual production-based CO₂ emissions (million tonnes)
    *   `population`: National population
    *   `gdp`: Gross Domestic Product (constant 2015 inflation-adjusted USD)
    *   `co2_per_capita`: CO₂ emissions per person
*   **Format**: CSV (`owid-co2-data.csv`)

---

## 2. Energy System and Fuel Shares
*   **Source**: Our World in Data (OWID) Energy Database
*   **Provider**: Energy Institute (Statistical Review of World Energy) / Our World in Data
*   **Official URL**: [https://github.com/owid/energy-data](https://github.com/owid/energy-data)
*   **Variables Extracted**:
    *   `primary_energy_consumption`: Total primary energy consumption (TWh)
    *   `renewables_share_energy`: Share of primary energy from renewable sources (%)
    *   `fossil_share_energy`: Share of primary energy from fossil fuels (%)
    *   `coal_share_energy`: Share of primary energy from coal (%)
    *   `gas_share_energy`: Share of primary energy from natural gas (%)
    *   `oil_share_energy`: Share of primary energy from crude oil (%)
    *   `low_carbon_share_energy`: Share of primary energy from low-carbon sources (renewables + nuclear) (%)
*   **Format**: CSV (`owid-energy-data.csv`)

---

## 3. Socioeconomic Structuring
*   **Source**: World Development Indicators (WDI)
*   **Provider**: The World Bank Group
*   **Official URL**: [https://datatopics.worldbank.org/world-development-indicators/](https://datatopics.worldbank.org/world-development-indicators/)
*   **Variables Extracted**:
    *   `urban_pct`: Urban population as a percentage of total population (`SP.URB.TOTL.IN.ZS`)
    *   `trade_pct_gdp`: Sum of exports and imports of goods and services as a percentage of GDP (`NE.TRD.GNFS.ZS`)
    *   `industry_pct_gdp`: Industry (including construction) value added as a percentage of GDP (`NV.IND.TOTL.ZS`)
*   **Format**: CSV (`wb_indicators.csv`)

---

## 4. Institutional Governance Capacity
*   **Source**: Worldwide Governance Indicators (WGI)
*   **Provider**: The World Bank Group (Kaufmann, Kraay & Mastruzzi)
*   **Official URL**: [https://info.worldbank.org/governance/wgi/](https://info.worldbank.org/governance/wgi/)
*   **Variables Extracted**:
    *   `regulatory_quality`: Perception of the ability of the government to formulate and implement sound policies (`rq`)
    *   `rule_of_law`: Perceptions of the extent to which agents have confidence in and abide by the rules of society (`rl`)
    *   `govt_effectiveness`: Quality of public services and the degree of its independence from political pressures (`ge`)
    *   `control_corruption`: Extent to which public power is exercised for private gain (`cc`)
*   **Format**: Excel Spreadsheet (`wgidataset_with_sourcedata-2025.xlsx`)

---

## Data Integrity and Verification

To verify that local raw files match the official versions, see the SHA-256 hashes registered in [data_manifest.json](file:///f:/Nexus_Projects/carbon-budget-decomposition/data/raw/data_manifest.json) or run the validation checks inside the first pipeline notebook [01_data_acquisition.ipynb](file:///f:/Nexus_Projects/carbon-budget-decomposition/notebooks/01_data_acquisition.ipynb).
