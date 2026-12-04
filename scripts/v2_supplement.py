"""
Supplementary table T3c: fragility of the conventional single-year-base growth DiD.
Crosses base window (1, 3, 5 years) with anticipation (0, 1) for every Kaya channel,
using the same estimator, sample and bootstrap as the main analysis.
Writes outputs/v2/tables/T3c_base_window_fragility.csv
"""
import os
import sys
import warnings
from pathlib import Path

import pandas as pd

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.v2_did import StaggeredDiD  # noqa: E402
from src.v2_panel import KAYA5        # noqa: E402

B = 99 if os.environ.get("REPL_QUICK") == "1" else 999
LABEL = {"d_log_C": "Emissions, C", "d_log_P": "Population, P", "d_log_g": "Affluence, Y/P",
         "d_log_CY": "Emissions intensity of GDP, C/Y", "d_log_e": "Energy intensity, E/Y",
         "d_log_s": "Fossil share of energy, Ef/E", "d_log_phi": "Fossil carbon intensity, C/Ef"}

panel = pd.read_csv(ROOT / "data" / "processed" / "v2_panel.csv")
kraw = [f"{k}_raw" for k in KAYA5]
dec = panel[panel[kraw + ["d_log_C_raw"]].notna().all(axis=1)]
rows = []
for bw in (1, 3, 5):
    for ant in (0, 1):
        d = StaggeredDiD(dec, B=B, base_window=bw, anticipation=ant)
        for k, lab in LABEL.items():
            r = d.fit(f"{k}_raw", base="universal")
            s = r.summary("balanced")
            rows.append({"base_window": bw, "anticipation": ant, "outcome": k, "label": lab,
                         "att": s["att"], "se": s["se"], "p": s["p"],
                         "pretrend_p": d.pretrend_test(r, min_e=-12)["p"]})
out = pd.DataFrame(rows)
out.to_csv(ROOT / "outputs" / "v2" / "tables" / "T3c_base_window_fragility.csv", index=False)
print(out.pivot_table(index=["base_window", "anticipation"], columns="outcome", values="att").mul(100).round(2))
