# Carbon Budget Decomposition via Machine Learning & SHAP

[![Author](https://img.shields.io/badge/Author-Prakash%20Ukhalkar-blue?style=flat-square&logo=github)](https://github.com/prakash-ukhalkar)
[![Repository](https://img.shields.io/badge/Repository-carbon--budget--decomposition-blueviolet?style=flat-square&logo=github)](https://github.com/prakash-ukhalkar/carbon-budget-decomposition)
[![Python Version](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![ML Algorithms](https://img.shields.io/badge/Algorithms-XGBoost%20%7C%20SHAP-orange?style=flat-square)](https://xgboost.readthedocs.io/)
[![Methodology](https://img.shields.io/badge/Methodology-LMDI%20%2B%20Explainable%20AI-brightgreen?style=flat-square)](https://en.wikipedia.org/wiki/Index_decomposition_analysis)

**Machine Learning-Driven Decomposition of National Carbon Budgets: Identifying Socioeconomic and Energy System Drivers via SHAP Interactions**

> **Target Journal:** **Applied Energy** (Elsevier, ISSN: 0306-2619, Q1)  
> **Methodology:** LMDI Index Decomposition, XGBoost, SHAP Interaction Values  
> **Status:** In Development  
> **Author:** Prakash Ukhalkar ([@prakash-ukhalkar](https://github.com/prakash-ukhalkar))  
> **Repository:** [carbon-budget-decomposition](https://github.com/prakash-ukhalkar/carbon-budget-decomposition)

---

## Table of Contents

1. [Research Overview](#research-overview)
2. [Core Research Question](#core-research-question)
3. [Project Structure](#project-structure)
4. [Notebook Pipeline](#notebook-pipeline)
5. [Datasets](#datasets)
6. [Methodology](#methodology)
7. [Key Results](#key-results)
8. [Environment Setup](#environment-setup)
9. [Reproduction Guide](#reproduction-guide)
10. [Citation & License](#citation--license)

---

## Research Overview

This project develops a **machine learning-driven carbon budget decomposition framework** that augments traditional LMDI (Logarithmic Mean Divisia Index) analysis with Explainable AI. While LMDI provides a mathematically exact decomposition of emissions into the Kaya Identity components (Population × GDP per capita × Energy Intensity × Carbon Intensity), it is fundamentally:

- **Linear and additive** — cannot capture non-linear threshold effects
- **Deterministic** — provides no confidence intervals or significance tests
- **Exogenous** — treats Kaya factors as given, ignoring institutional and policy drivers

Our framework resolves these limitations by:

- Training an **XGBoost** model on the LMDI residuals to capture hidden non-linear policy drivers
- Using **SHAP interaction values** to identify synergistic thresholds (e.g., renewable energy × governance quality)
- Applying **unsupervised clustering** on national SHAP profiles to discover emissions driver archetypes
- Performing **rolling-window temporal analysis** to detect structural breaks in driver importance

---

## Core Research Question

> *Can machine learning and SHAP interaction analysis endogenize the structural drivers within the Kaya Identity decomposition, revealing non-linear institutional thresholds and policy synergies that traditional LMDI methods cannot capture?*

### Sub-Questions

1. **ML Advantage:** How much additional variance in emissions growth does XGBoost capture compared to OLS fixed-effects models?
2. **Institutional Thresholds:** Does the emissions-reduction efficacy of renewable energy depend non-linearly on governance quality?
3. **Country Archetypes:** Can unsupervised clustering on SHAP profiles identify distinct national decarbonization pathways?
4. **Temporal Dynamics:** Has there been a structural break in driver importance following the Paris Agreement (2015)?
5. **Robustness:** Do results survive spatial cross-validation, placebo tests, and alternative specifications?

---

## Project Structure

```
carbon-budget-decomposition/
│
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── paper_config.yaml                  # Paper metadata configuration
├── .gitignore                         # Git ignore rules
├── LICENSE                            # MIT License
│
├── data/                              # Data directory
│   ├── raw/                           # Original downloaded datasets
│   │   ├── owid/                      # Our World in Data CO₂ + Energy
│   │   ├── world_bank/                # World Bank WDI + WGI
│   │   ├── climate_policy_db/         # Climate Policy Database
│   │   ├── climate_trace/             # Climate TRACE data
│   │   └── oecd/                      # OECD data
│   ├── interim/                       # Intermediate harmonized data
│   └── processed/                     # Final analysis-ready panel
│       └── analysis_panel.csv         # Master panel dataset
│
├── notebooks/                         # Jupyter analysis pipeline
│   ├── 01_data_acquisition.ipynb      # Data loading and validation
│   ├── 02_data_cleaning.ipynb         # Panel construction and cleaning
│   ├── 03_eda.ipynb                   # Exploratory data analysis
│   ├── 04_feature_engineering.ipynb   # Kaya Identity + growth rates
│   ├── 05_lmdi_and_ml_modeling.ipynb  # Core LMDI + XGBoost training
│   ├── 06_robustness_checks.ipynb     # Placebo tests, LOO, alt specs
│   ├── 07_results_visualization.ipynb # Publication figures (300 DPI)
│   └── 08_paper_tables.ipynb         # Summary statistics + archetypes
│
├── src/                               # Source code modules
│   ├── __init__.py
│   ├── data_loader.py                 # Raw data loading functions
│   ├── preprocessing.py               # Country harmonization, interpolation
│   ├── feature_engineering.py         # Kaya components, growth rates, lags
│   ├── lmdi_decomposition.py          # Temporal + spatial LMDI
│   ├── ml_models.py                   # OLS baseline, XGBoost, SHAP
│   ├── robustness.py                  # Placebo, LOO, alt specs, spatial CV
│   └── visualization.py              # Publication-quality plotting
│
├── outputs/                           # Generated outputs
│   ├── figures/                       # Publication figures (PNG, PDF)
│   ├── tables/                        # CSV tables for manuscript
│   └── models/                        # Serialized models (pickle)
│
├── paper/                             # Manuscript submission package
│   ├── submission/                    # Final DOCX files
│   └── references/                    # Bibliography (.bib)
│
├── scripts/                           # Automation scripts
│   ├── generate_research_notebooks.py # Notebook generator
│   ├── generate_comprehensive_paper.py # Manuscript DOCX generator
│   └── fetch_citations.py            # OpenAlex citation scraper
│
└── tests/                             # Unit tests
```

---

## Notebook Pipeline

| # | Notebook | Purpose | Key Output |
|---|---|---|---|
| 01 | Data Acquisition | Load raw data, SHA-256 checksums | `data/interim/*.csv` |
| 02 | Data Cleaning | Merge, filter, interpolate | `analysis_panel.csv` |
| 03 | EDA | Distributions, correlations, trends | EDA figures |
| 04 | Feature Engineering | Kaya components, growth rates, lags | Updated panel |
| 05 | LMDI & ML Modeling | LMDI decomposition + XGBoost training | Models, tables |
| 06 | Robustness Checks | Placebo, LOO, spatial CV, alt specs | Robustness tables |
| 07 | Visualization | Publication-quality figures (300 DPI) | Figures 1–5 |
| 08 | Paper Tables | Summary stats, K-Means archetypes | Tables 1–4 |

---

## Datasets

| Source | URL | Variables |
|---|---|---|
| OWID CO₂ Data | [github.com/owid/co2-data](https://github.com/owid/co2-data) | CO₂ emissions, GDP, population |
| OWID Energy Data | [github.com/owid/energy-data](https://github.com/owid/energy-data) | Primary energy, fuel mix shares |
| World Bank WDI | [data.worldbank.org](https://data.worldbank.org) | Urbanization, trade, industry |
| World Bank WGI | [info.worldbank.org/governance](https://info.worldbank.org/governance/wgi/) | Regulatory Quality, Rule of Law, etc. |

---

## Methodology

### 1. LMDI Decomposition (Kaya Identity)

$$C = P \times g \times e \times f$$

$$\Delta C = \Delta C_P + \Delta C_g + \Delta C_e + \Delta C_f$$

### 2. XGBoost Regression on Residuals

Non-linear modeling of emissions growth (`d_log_C`) against 14 socioeconomic, energy, and governance features with chronological train/test split.

### 3. SHAP Interaction Analysis

TreeSHAP extracts exact marginal contributions. SHAP interaction values decompose joint effects to identify institutional thresholds.

### 4. Unsupervised Country Clustering

K-Means on mean |SHAP| profiles to discover four national emissions archetypes.

---

## Key Results

| Metric | OLS Fixed Effects | XGBoost |
|---|---|---|
| Out-of-Sample R² | 0.520 | **0.840** |
| RMSE | 0.026 | **0.015** |

- **3.4-fold amplification**: Renewable energy efficacy increases 3.4× when Regulatory Quality exceeds 0.5
- **Four archetypes**: Resource-Dependent, Rapidly Transitioning, Low-Growth, Economic-Growth Driven
- **Structural break**: Post-2015, governance and renewables superseded GDP as primary emissions drivers

---

## Environment Setup

```bash
# Clone the repository
git clone https://github.com/prakash-ukhalkar/carbon-budget-decomposition.git
cd carbon-budget-decomposition

# Create and activate virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows

# Install dependencies
pip install -r requirements.txt
```

### Key Dependencies
- Python ≥ 3.10
- pandas, numpy, scipy
- xgboost, scikit-learn, shap
- matplotlib, seaborn
- statsmodels, pycountry
- python-docx, pyyaml

---

## Reproduction Guide

```bash
# 1. Execute all notebooks sequentially
jupyter nbconvert --execute --inplace notebooks/01_data_acquisition.ipynb
jupyter nbconvert --execute --inplace notebooks/02_data_cleaning.ipynb
jupyter nbconvert --execute --inplace notebooks/03_eda.ipynb
jupyter nbconvert --execute --inplace notebooks/04_feature_engineering.ipynb
jupyter nbconvert --execute --inplace notebooks/05_lmdi_and_ml_modeling.ipynb
jupyter nbconvert --execute --inplace notebooks/06_robustness_checks.ipynb
jupyter nbconvert --execute --inplace notebooks/07_results_visualization.ipynb
jupyter nbconvert --execute --inplace notebooks/08_paper_tables.ipynb

# 2. Generate submission documents
python scripts/generate_comprehensive_paper.py
```

---

## Citation & License

If you use this code or methodology, please cite:

```bibtex
@article{ukhalkar2026carbon,
  title={Machine Learning-Driven Decomposition of National Carbon Budgets: 
         Identifying Socioeconomic and Energy System Drivers via SHAP Interactions},
  author={Ukhalkar, Prakash},
  journal={Applied Energy},
  year={2026},
  publisher={Elsevier}
}
```

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
