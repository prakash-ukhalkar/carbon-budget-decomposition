"""Validate the bespoke Callaway-Sant'Anna estimator (src/v2_did.py) against `csdid`
and check exact additivity of the causal Kaya decomposition."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.v2_did import StaggeredDiD
from src.v2_panel import KAYA5

PANEL = Path(__file__).resolve().parent.parent / "data" / "processed" / "v2_panel.csv"
pytestmark = pytest.mark.skipif(not PANEL.exists(), reason="run `python -m src.v2_panel` first")


def _balanced(y):
    p = pd.read_csv(PANEL)
    sub = p[(p.year >= 1993) & (p.year <= 2022)].dropna(subset=[y])
    n = sub.groupby("iso3").year.nunique()
    sub = sub[sub.iso3.isin(n[n == 30].index)]
    return sub[~(sub.first_treated_year <= 1994)].copy()


def test_matches_csdid():
    csdid = pytest.importorskip("csdid.att_gt")
    y = "d_log_e_raw"
    sub = _balanced(y)
    r = StaggeredDiD(sub, B=9, min_e=-99, max_e=99).fit(y)
    sub["gname"] = sub.first_treated_year.fillna(0).astype(int)
    sub["uid"] = sub.iso3.astype("category").cat.codes
    m = csdid.ATTgt(yname=y, tname="year", idname="uid", gname="gname",
                    data=sub[["uid", "year", "gname", y]], control_group="notyettreated").fit()
    assert r.agg["simple"][0] == pytest.approx(m.aggte(typec="simple", na_rm=True).atte["overall_att"], abs=1e-10)
    assert r.agg["dynamic"][0] == pytest.approx(m.aggte(typec="dynamic", na_rm=True).atte["overall_att"], abs=1e-10)


def test_kaya_additivity():
    p = pd.read_csv(PANEL)
    raw = [f"{k}_raw" for k in KAYA5]
    p = p[p[raw + ["d_log_C_raw"]].notna().all(axis=1)]
    d = StaggeredDiD(p, B=19)
    tot = d.fit("d_log_C_raw").agg["balanced"]
    parts = [d.fit(k).agg["balanced"] for k in raw]
    assert sum(x[0] for x in parts) == pytest.approx(tot[0], abs=1e-12)
    assert np.allclose(sum(x[1] for x in parts), tot[1], atol=1e-10)
