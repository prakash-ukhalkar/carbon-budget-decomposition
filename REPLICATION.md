# Replication package

**Study:** *Carbon pricing and the Kaya channels: A causal decomposition with negative-control outcomes*

**Archived package:** Zenodo, https://doi.org/10.5281/zenodo.24826004 (v1.0.0)  
**Source code:** https://github.com/prakash-ukhalkar/carbon-pricing-kaya-channels

This package reproduces every table, figure and number in the study
with a single command. No interactive software is used. All code is plain Python scripts.

---

## 1. Quick start

```bash
python -m venv venv && venv/Scripts/activate      # (Linux/macOS: source venv/bin/activate)
python -m pip install -r requirements.txt
python replicate.py                               # full replication, ~20-30 minutes on a laptop
```

| Command | What it does | Runtime |
|---|---|---|
| `python replicate.py` | Full replication from the archived raw data (default) | ~20-30 min |
| `python replicate.py --quick` | Smoke test (99 bootstrap draws, 49 permutations). Every table and figure is produced; p-values are coarse | ~8 min |
| `python replicate.py --fetch` | Also re-downloads the World Bank series from the live API. Inputs may have been revised, and the script warns if checksums differ | +2 min |

`replicate.py` runs these steps in order:
1. Verify the raw-data checksums against `data/raw/data_manifest_v2.json`.
2. Build the analysis panel.
3. Run the validation tests.
4. Estimate everything.
5. Draw all figures.
6. Write `outputs/v2/output_manifest.json` (SHA-256 of every output, plus the Python version and runtime).

All randomness (bootstrap, permutations, synthetic-control pooling) uses fixed seeds, so repeated runs give identical output.

## 2. Software

- **Python 3.10.0** (tested on Windows 11). No proprietary software.
- Exact package versions are pinned in `requirements.txt`: numpy 2.2.6, pandas 2.3.3, scipy 1.15.3,
  statsmodels 0.15.0, matplotlib 3.10.9, pycountry 26.2.16, openpyxl 3.1.5, csdid 0.4.5, pyfixest 0.60.0.
- `csdid` is used only to *validate* the study's estimator (step 2). `pyfixest` is used only for the Butts and Gardner (2022)
  robustness table.

## 3. Data sources

Every input is public and archived in `data/raw/`. Checksums are listed in `data/raw/data_manifest_v2.json`.

| File | Source | Content | Licence | Access |
|---|---|---|---|---|
| `owid/owid-co2-data.csv` | Our World in Data CO2 dataset (Global Carbon Project) | CO2 by fuel (coal, oil, gas), population | CC BY 4.0 | github.com/owid/co2-data |
| `owid/owid-energy-data.csv` | Our World in Data energy dataset (Energy Institute *Statistical Review*, Ember) | Primary energy by source, electricity mix | CC BY 4.0 | github.com/owid/energy-data |
| `world_bank/wdi_long.csv` | World Bank *World Development Indicators*, API v2, 1970-2023 | GDP pc (2015 USD), urbanization, trade, resource rents, FX, US GDP deflator | CC BY 4.0 | `python -m src.fetch_wdi_long` |
| `world_bank/wgidataset_with_sourcedata-2025.xlsx` | World Bank *Worldwide Governance Indicators* 2025 | Governance indicators (descriptive only) | CC BY 4.0 | worldbank.org/wgi |
| `wdi/wdi_sector_emissions.csv` | WDI / CAIT sectoral CO2 | CO2 from power, industry and transport (carbon-price weights) | CC BY 4.0 | WDI EN.CO2.* series |
| `carbon_pricing/_dataset/data/CO2/national/*.csv` (201 files) | World Carbon Pricing Database (Dolphin and Xiahou, 2022) | Carbon tax and ETS coverage and prices by IPCC sector and fuel, 1990-2022 | CC BY-NC-SA 4.0 | github.com/g-dolphin/WorldCarbonPricingDatabase |

The OWID files are the snapshot downloaded in August 2026. The World Bank series were retrieved on 4 December 2026.
Live versions of these sources are revised from time to time. Replication uses the archived snapshot by default.

## 4. Code

| File | Role |
|---|---|
| `replicate.py` | Master script (one command) |
| `src/fetch_wdi_long.py` | Downloads the WDI series (optional, `--fetch`) |
| `src/v2_panel.py` | Builds the panel: sample rules, five-factor Kaya identity, PEC energy accounting, emissions-weighted carbon price, treatment timing, EU membership |
| `src/v2_did.py` | Callaway and Sant'Anna (2021) estimator with multi-year base window, cluster bootstrap, joint pre-trend test, randomization inference, relative-magnitudes sensitivity |
| `src/v2_scm.py` | Synthetic control for every adopter with Cavallo et al. (2013) pooled inference |
| `src/preprocessing.py`, `src/carbon_pricing.py`, `src/data_loader.py` | Country-name harmonization, paths to the World Carbon Pricing Database (WCPD), governance-data loader |
| `scripts/v2_run_analysis.py` | All estimates, writing `outputs/v2/tables/*.csv` |
| `scripts/v2_supplement.py` | Base-window by anticipation fragility table (T3c) |
| `scripts/v2_make_figures.py` | All figures, writing `outputs/v2/figures/*.png` and `*.pdf` |
| `tests/test_v2_did.py` | (i) estimator equals `csdid` to 1e-10; (ii) channel ATTs sum exactly to the emissions ATT |

## 5. Map of results to code and output

Every reported number is read from these files.

| Result | Output file(s) in `outputs/v2/` | Produced by (section of `scripts/v2_run_analysis.py`) |
|---|---|---|
| Descriptive statistics | `tables/T2_descriptives.csv` | "Table 2: descriptives" |
| Causal Kaya decomposition | `tables/T3_causal_kaya_decomposition.csv` | "Table 3: causal Kaya decomposition" |
| Identification diagnostics (base window, comparison group, covariates) | `tables/T3b_identification.csv`, `tables/T3c_base_window_fragility.csv` | "Table 3b"; `scripts/v2_supplement.py` |
| Power-sector and fuel-mix mechanisms | `tables/T5_mechanisms.csv` | "Table 5: mechanisms" |
| Heterogeneity and dose-response | `tables/T6_heterogeneity.csv`, `tables/T6b_dose_response.csv` | "Table 6" |
| Design-based inference and synthetic control | `tables/T8_inference.csv`, `tables/T9_scm_pooled.csv` | "Table 8", "Table 9" |
| Adoption and treatment intensity | `figures/fig1_adoption_and_price.*` | `v2_make_figures.py` |
| Causal Kaya decomposition | `figures/fig2_causal_kaya_decomposition.*` | `v2_make_figures.py` |
| Event studies | `figures/fig3_event_studies.*` (data: `tables/event_*.csv`) | `v2_make_figures.py` |
| Mechanisms across specifications | `figures/fig4_mechanisms.*` | `v2_make_figures.py` |
| Dose-response | `figures/fig5_dose_response.*` (data: `tables/T6c_unit_effects.csv`) | `v2_make_figures.py` |
| Pooled synthetic control | `figures/fig8_scm_pooled.*` (data: `tables/scm_gaps.csv`) | `v2_make_figures.py` |
| Adopters, instruments, prices | `tables/T1_adopters.csv` | "Table 1: adopters" |
| Energy-accounting convention | `tables/T4_energy_accounting.csv` | "Table 4" |
| Robustness | `tables/T7_robustness.csv` | "Table 7" |
| Gardner two-stage DiD | `tables/T7b_gardner_did2s.csv` | "Table 7b" |
| Synthetic control by country | `tables/T9b_scm_cases_*.csv` | "Table 9" |
| Sensitivity bounds | `tables/T8b_honest_*.csv` | "Table 8" |
| Robustness forest | `figures/fig6_robustness.*` | `v2_make_figures.py` |
| Randomization inference | `figures/fig7_randomisation_inference.*` (data: `tables/ri_draws.npz`) | `v2_make_figures.py` |
| Sample sizes and identity checks | `tables/run_log.json` | header of `v2_run_analysis.py` |

## 6. Notes for replicators

- **Primary specification.** It is fixed in the docstring of `scripts/v2_run_analysis.py`:
  - annual log-growth outcomes;
  - not-yet-treated comparisons;
  - a 5-year pre-adoption base;
  - estimand = average ATT over event times 0-8 on cohorts observed throughout;
  - country-cluster bootstrap with 999 draws.
- **Validation.** Step 2 aborts the run if the estimator deviates from `csdid` or if additivity fails.
- **Licence of this code.** See `LICENSE`. WCPD data keep their original CC BY-NC-SA 4.0 licence.
