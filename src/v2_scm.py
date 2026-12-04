"""
Fast outcome-path synthetic control (Abadie, Diamond & Hainmueller 2010; weights fitted
on the full pre-treatment outcome path, as in Doudchenko & Imbens 2016 / Abadie 2021)
run for *every* eligible adopter, with pooled inference across cases following
Cavallo, Galiani, Noy & Pantano (2013): the average post-treatment gap across treated
units is compared with the distribution of averages obtained by drawing one placebo
unit per case from that case's own donor pool.

The outcome is a log level (e.g. log phi, log e), indexed to 0 in the last
pre-treatment year so the gap reads as a cumulative percentage deviation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _simplex_weights(Y0: np.ndarray, y1: np.ndarray) -> np.ndarray:
    """min ||y1 - Y0 w||^2 s.t. w >= 0, sum w = 1 (SLSQP)."""
    n = Y0.shape[1]
    H = Y0.T @ Y0
    c = Y0.T @ y1
    res = minimize(lambda w: w @ H @ w - 2 * c @ w, np.full(n, 1 / n),
                   jac=lambda w: 2 * H @ w - 2 * c,
                   bounds=[(0, 1)] * n, constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1,
                                                       "jac": lambda w: np.ones(n)}],
                   method="SLSQP", options={"maxiter": 500, "ftol": 1e-12})
    w = np.clip(res.x, 0, None)
    return w / w.sum()


def scm_case(wide: pd.DataFrame, treated: str, t0: int, donors: list, pre_len: int = 15,
             post_len: int = 10) -> dict | None:
    years = [y for y in range(t0 - pre_len, t0 + post_len) if y in wide.columns]
    pre = [y for y in years if y < t0]
    post = [y for y in years if y >= t0]
    if len(pre) < 8 or len(post) < 3:
        return None
    sub = wide.loc[[treated] + donors, years].dropna()
    if treated not in sub.index or len(sub) < 6:
        return None
    sub = sub.sub(sub[t0 - 1], axis=0)           # index each series to 0 at t0-1
    y1, Y0 = sub.loc[treated], sub.drop(index=treated)
    w = _simplex_weights(Y0[pre].T.to_numpy(), y1[pre].to_numpy())
    synth = pd.Series(w @ Y0.to_numpy(), index=years)
    gap = y1 - synth
    pre_rmspe = float(np.sqrt((gap[pre] ** 2).mean()))
    post_rmspe = float(np.sqrt((gap[post] ** 2).mean()))
    return {"unit": treated, "t0": t0, "gap": gap, "pre_rmspe": pre_rmspe, "post_rmspe": post_rmspe,
            "avg_post_gap": float(gap[post].mean()), "donors": list(Y0.index),
            "weights": pd.Series(w, index=Y0.index)}


def run_all(panel: pd.DataFrame, outcome: str, pre_len: int = 15, post_len: int = 10,
            min_pre: int = 10, n_pool: int = 2000, seed: int = 1, fit_quantile: float = 0.75):
    """
    SCM for every adopter with >= min_pre pre-years of `outcome`. Donors: never-treated
    or treated after t0+post_len (clean not-yet-treated). Cases whose pre-RMSPE exceeds
    the `fit_quantile` of placebo pre-RMSPEs are flagged poorly fitted and excluded from
    the pooled estimate (Abadie et al. 2010's fit-based pruning).
    Returns (case table, pooled result dict, per-case gap frame).
    """
    rng = np.random.default_rng(seed)
    wide = panel.pivot_table(index="iso3", columns="year", values=outcome)
    G = panel.groupby("iso3")["first_treated_year"].first()
    cases, placebo_avgs, gaps = [], {}, []
    for iso, g in G.dropna().items():
        g = int(g)
        donors = [d for d in wide.index if d != iso and (pd.isna(G.get(d)) or G.get(d) > g + post_len)]
        have = wide.loc[iso, [y for y in range(g - pre_len, g) if y in wide.columns]].notna().sum()
        if have < min_pre:
            continue
        r = scm_case(wide, iso, g, donors, pre_len, post_len)
        if r is None:
            continue
        # in-space placebos for this case
        pl = []
        for d in r["donors"]:
            rr = scm_case(wide, d, g, [x for x in r["donors"] if x != d], pre_len, post_len)
            if rr is not None:
                pl.append((rr["avg_post_gap"], rr["pre_rmspe"], rr["post_rmspe"] / max(rr["pre_rmspe"], 1e-9)))
        pl = np.array(pl)
        ratio = r["post_rmspe"] / max(r["pre_rmspe"], 1e-9)
        p_case = (1 + np.sum(pl[:, 2] >= ratio)) / (1 + len(pl)) if len(pl) else np.nan
        good = r["pre_rmspe"] <= np.quantile(pl[:, 1], fit_quantile) if len(pl) else False
        cases.append({"iso3": iso, "t0": g, "n_donors": len(r["donors"]), "pre_rmspe": r["pre_rmspe"],
                      "post_rmspe": r["post_rmspe"], "ratio": ratio, "avg_post_gap": r["avg_post_gap"],
                      "p_case": p_case, "good_fit": bool(good)})
        placebo_avgs[iso] = pl[:, 0] if len(pl) else np.array([])
        g_df = r["gap"].rename("gap").to_frame()
        g_df["e"] = g_df.index - g
        g_df["iso3"] = iso
        gaps.append(g_df.reset_index(drop=True))
    cases = pd.DataFrame(cases)
    gaps = pd.concat(gaps, ignore_index=True) if gaps else pd.DataFrame()
    pooled = {}
    for label, sel in [("all", cases), ("good_fit", cases[cases["good_fit"]])]:
        if sel.empty:
            continue
        real = sel["avg_post_gap"].mean()
        draws = np.array([np.mean([rng.choice(placebo_avgs[i]) for i in sel["iso3"]
                                   if len(placebo_avgs[i])]) for _ in range(n_pool)])
        pooled[label] = {"n_cases": len(sel), "avg_gap": real,
                         "p_pooled": float((1 + np.sum(np.abs(draws) >= abs(real))) / (1 + n_pool))}
    return cases, pooled, gaps
