# Carbon Pricing and the Kaya Channels

[![Author](https://img.shields.io/badge/Author-Prakash%20Ukhalkar-blue?style=flat-square&logo=github)](https://github.com/prakash-ukhalkar)
[![Python Version](https://img.shields.io/badge/Python-3.10-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Method](https://img.shields.io/badge/Method-Staggered%20DiD%20%7C%20Kaya%20%7C%20SCM-brightgreen?style=flat-square)](REPLICATION.md)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24826004.svg)](https://doi.org/10.5281/zenodo.24826004)

**Carbon pricing and the Kaya channels: A causal decomposition with negative-control outcomes**

> **Replication:** `python replicate.py` reproduces every result. See **[REPLICATION.md](REPLICATION.md)**.

## What the study does

Carbon pricing can lower emissions through four routes: less energy per unit of output, a lower fossil share of energy, cleaner fossil fuels, or simply lower output. Cross-country evaluations usually look only at total emissions, so they cannot tell these routes apart.

This study estimates the effect of carbon-tax and ETS adoption on every factor of a five-factor Kaya identity:

C = P · (Y/P) · (E/Y) · (E_f/E) · (C/E_f)

It uses a staggered-adoption difference-in-differences design for 74 countries over 1971-2022, with 40 adopters. Because the identity holds exactly in log growth rates, the channel-level treatment effects sum exactly to the effect on emissions. This yields a *causal* Kaya decomposition with joint inference.

The population and affluence channels also serve as **negative-control outcomes**. A carbon price should not move them noticeably, so an "effect" there reveals comparison-group bias.

## Main results

1. **No detectable effect on emissions per unit of GDP:** −0.16%/yr, 95% CI [−1.1, +0.8]. The estimate is stable across identification strategies and robustness checks.
2. **The apparent emissions reduction loads onto the affluence channel.** It disappears with comparable high-income comparisons or covariate adjustment. Synthetic control and imputation estimators show the same negative-control failure.
3. **Adoption is followed by a rising renewables share** (+0.45 pp/yr; randomization-inference p = 0.003) and shifts in the power mix. These shifts do not scale with the carbon price.

## Repository layout

| Path | Content |
|---|---|
| `replicate.py` | One-command replication |
| `src/v2_*.py` | Panel construction, estimator, synthetic control |
| `src/fetch_wdi_long.py` | Downloads the World Bank series (optional) |
| `src/preprocessing.py`, `src/carbon_pricing.py`, `src/data_loader.py` | Country-name harmonization, carbon-pricing data paths, governance-data loader |
| `scripts/` | Estimation and figure scripts |
| `tests/test_v2_did.py` | Estimator validation and additivity tests |
| `data/raw/` | Archived public inputs (with checksums) |
| `outputs/v2/` | All tables (CSV) and figures (PNG/PDF) |

## How to cite

> Ukhalkar, P., Hingane, S. (2026). *Carbon pricing and the Kaya channels: Replication package* (v1.0.0) [Software]. Zenodo. https://doi.org/10.5281/zenodo.24826004

Archived replication package (all versions): https://doi.org/10.5281/zenodo.24826003  
Source code: https://github.com/prakash-ukhalkar/carbon-pricing-kaya-channels

## Licence

Code: see `LICENSE`. Input data keep their original licences (see REPLICATION.md §3).
