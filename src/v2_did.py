"""
Vectorised Callaway & Sant'Anna (2021) group-time ATT estimator with a country-cluster
(Bayesian/multinomial) bootstrap, written for the v2 design.

Why a bespoke implementation rather than `csdid`:
  1. unbalanced panels are handled cell by cell (a unit enters a 2x2 comparison if it
     has the outcome in both the base and the target year), which keeps former-Soviet
     and Central European adopters whose series start in 1985-1991;
  2. identical bootstrap draws are shared across outcomes, so the *channel shares* of
     the causal Kaya decomposition (ATT_k / ATT_C) get valid joint confidence intervals;
  3. it is fast enough (one matrix product per cell) for 1,000-draw randomisation
     inference and many robustness variants.
The unconditional estimator reproduces `csdid` exactly on a balanced panel
(validated in tests/test_v2_did.py).

Estimators per (g, t) cell, base period b (g-1 for post cells; t-1 "varying" or g-1
"universal" for pre cells):
  * 'unc' : difference in mean changes, treated cohort g vs. comparison group;
  * 'or'  : outcome-regression adjustment (Heckman-Ichimura-Todd / Sant'Anna-Zhao 2020):
            E[dY | X, D=0] fitted on comparisons with covariates measured at b,
            ATT = mean_T(dY - X b_hat).
Both are linear in the outcome for fixed weights, so ATTs of the five Kaya factors sum
exactly to the ATT on log emissions growth -- the basis of the causal decomposition.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class DIDResult:
    outcome: str
    cells: pd.DataFrame                    # g, t, e, n_treat, n_ctrl, att
    boot_cells: np.ndarray                 # B x n_cells
    agg: dict = field(default_factory=dict)        # name -> (point, boot vector)
    event: pd.DataFrame | None = None              # e, att, se, lo, hi
    event_boot: np.ndarray | None = None           # B x n_event

    def summary(self, name: str) -> dict:
        pt, bt = self.agg[name]
        se = float(np.nanstd(bt, ddof=1))
        lo, hi = np.nanpercentile(bt, [2.5, 97.5])
        # bootstrap p-value: symmetric, based on centred bootstrap distribution
        centred = bt - np.nanmean(bt)
        p = float(np.mean(np.abs(centred) >= abs(pt))) if se > 0 else np.nan
        return {"outcome": self.outcome, "aggregation": name, "att": pt, "se": se,
                "ci_lo": pt - 1.96 * se, "ci_hi": pt + 1.96 * se,
                "pct_lo": lo, "pct_hi": hi, "p": max(p, 1 / len(bt))}


def boot_weights(n_units: int, B: int = 999, seed: int = 20261204) -> np.ndarray:
    """Multinomial cluster-bootstrap weights (B x N), row sums = N."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_units, size=(B, n_units))
    W = np.zeros((B, n_units))
    for b in range(B):
        W[b] = np.bincount(idx[b], minlength=n_units)
    return W


class StaggeredDiD:
    def __init__(self, panel: pd.DataFrame, gcol: str = "first_treated_year",
                 unit: str = "iso3", time: str = "year", control: str = "notyet",
                 anticipation: int = 0, B: int = 999, seed: int = 20261204,
                 min_e: int = -15, max_e: int = 15, base_window: int = 1):
        self.panel = panel
        self.units = np.array(sorted(panel[unit].unique()))
        self.uidx = {u: i for i, u in enumerate(self.units)}
        self.years = np.array(sorted(panel[time].unique()))
        self.unit, self.time = unit, time
        G = panel.groupby(unit)[gcol].first().reindex(self.units)
        self.G = G.fillna(0).to_numpy(dtype=float)
        self.control, self.anticipation = control, anticipation
        self.min_e, self.max_e = min_e, max_e
        self.base_window = base_window
        self.W = boot_weights(len(self.units), B, seed)
        self.B = B

    # ------------------------------------------------------------------ helpers
    def _wide(self, col: str) -> pd.DataFrame:
        return (self.panel.pivot_table(index=self.unit, columns=self.time, values=col, aggfunc="first")
                .reindex(index=self.units, columns=self.years))

    def _comparison(self, G: np.ndarray, t: int, b: int) -> np.ndarray:
        never = G == 0
        if self.control == "never":
            return never
        return never | (G > max(t, b) + self.anticipation)

    # --------------------------------------------------------------- estimation
    def fit(self, outcome: str, covariates: list | None = None, base: str = "varying",
            G: np.ndarray | None = None, bootstrap: bool = True, cohorts: list | None = None,
            weights_override: np.ndarray | None = None, base_window: int | None = None) -> DIDResult:
        """base_window=k replaces the single base-period outcome Y_b by the mean of
        Y over [b-k+1, b] (at least ceil(k/2) non-missing). With growth-rate outcomes
        this compares post-treatment growth with each unit's average pre-adoption growth,
        i.e. a trend-adjusted DiD that is far less sensitive to a single noisy base year."""
        base_window = self.base_window if base_window is None else base_window
        G = self.G if G is None else G
        Y = self._wide(outcome).to_numpy(dtype=float)
        Xs = [self._wide(c).to_numpy(dtype=float) for c in (covariates or [])]
        col = {y: j for j, y in enumerate(self.years)}
        W = self.W if weights_override is None else weights_override
        rows, boots = [], []
        glist = sorted(set(G[G > 0]) if cohorts is None else cohorts)
        for g in glist:
            g = int(g)
            if g - 1 not in col:
                continue
            for t in self.years:
                e = t - g
                if e < self.min_e or e > self.max_e or t == g - 1 - self.anticipation and base == "universal":
                    continue
                if t >= g - self.anticipation:
                    b = g - 1 - self.anticipation
                else:
                    b = t - 1 if base == "varying" else g - 1 - self.anticipation
                if b not in col or b == t:
                    continue
                if base_window > 1:
                    js = [col[y] for y in range(b - base_window + 1, b + 1) if y in col]
                    blk = Y[:, js]
                    nok = (~np.isnan(blk)).sum(1)
                    yb = np.where(nok >= int(np.ceil(base_window / 2)), np.nanmean(blk, axis=1), np.nan)
                    if t > b - base_window and t <= b:   # target inside base window (pre cells)
                        continue
                else:
                    yb = Y[:, col[b]]
                dy = Y[:, col[t]] - yb
                ok = ~np.isnan(dy)
                X = None
                if Xs:
                    X = np.column_stack([np.ones(len(dy))] + [x[:, col[b]] for x in Xs])
                    ok &= ~np.isnan(X).any(axis=1)
                tr = ok & (G == g)
                ct = ok & self._comparison(G, t, b) & (G != g)
                nt, nc = int(tr.sum()), int(ct.sum())
                if nt == 0 or nc < (5 if X is None else X.shape[1] + 5):
                    continue
                att = self._cell(dy, X, tr, ct, np.ones((1, len(dy))))[0]
                bt = self._cell(dy, X, tr, ct, W) if bootstrap else np.full(len(W), np.nan)
                rows.append((g, t, e, nt, nc, att))
                boots.append(bt)
        cells = pd.DataFrame(rows, columns=["g", "t", "e", "n_treat", "n_ctrl", "att"])
        boot_cells = np.column_stack(boots) if boots else np.empty((len(W), 0))
        res = DIDResult(outcome, cells, boot_cells)
        self._aggregate(res)
        return res

    @staticmethod
    def _cell(dy, X, tr, ct, W):
        """ATT(g,t) for each row of the weight matrix W (B x N)."""
        Wt, Wc = W[:, tr], W[:, ct]
        st = Wt.sum(1)
        valid = (st > 0) & (Wc.sum(1) > 0)
        if X is None:
            out = Wt @ dy[tr] / np.where(st > 0, st, 1) - Wc @ dy[ct] / np.where(Wc.sum(1) > 0, Wc.sum(1), 1)
        else:
            Xc, yc, Xt = X[ct], dy[ct], X[tr]
            # standardise non-constant covariates for numerical stability
            mu, sd = Xc[:, 1:].mean(0), Xc[:, 1:].std(0)
            sd[sd == 0] = 1
            Xc = np.column_stack([Xc[:, :1], (Xc[:, 1:] - mu) / sd])
            Xt = np.column_stack([Xt[:, :1], (Xt[:, 1:] - mu) / sd])
            A = np.einsum("bn,nk,nj->bkj", Wc, Xc, Xc) + 1e-8 * np.eye(Xc.shape[1])
            v = np.einsum("bn,nk,n->bk", Wc, Xc, yc)
            beta = np.linalg.solve(A, v[..., None])[..., 0]          # B x k
            resid_t = dy[tr][None, :] - beta @ Xt.T                    # B x nt
            out = (Wt * resid_t).sum(1) / np.where(st > 0, st, 1)
        return np.where(valid, out, np.nan)

    # -------------------------------------------------------------- aggregation
    def _aggregate(self, res: DIDResult, balance_e: int = 8):
        c, bc = res.cells, res.boot_cells
        if c.empty:
            return
        n_g = c.groupby("g")["n_treat"].max()
        post = c["e"] >= 0
        # simple: cohort-size weighted mean over all post cells
        w = c.loc[post, "g"].map(n_g).to_numpy(float)
        res.agg["simple"] = (float(np.average(c.loc[post, "att"], weights=w)),
                             _wavg(bc[:, post.to_numpy()], w))
        # event-study aggregation
        es, es_b = [], []
        for e, sub in c.groupby("e"):
            ww = sub["g"].map(n_g).to_numpy(float)
            es.append((e, float(np.average(sub["att"], weights=ww)), len(sub)))
            es_b.append(_wavg(bc[:, sub.index.to_numpy()], ww))
        ev = pd.DataFrame(es, columns=["e", "att", "n_cohorts"])
        evb = np.column_stack(es_b)
        ev["se"] = np.nanstd(evb, axis=0, ddof=1)
        ev["lo"], ev["hi"] = ev["att"] - 1.96 * ev["se"], ev["att"] + 1.96 * ev["se"]
        res.event, res.event_boot = ev, evb
        pe = (ev["e"] >= 0).to_numpy()
        res.agg["dynamic"] = (float(ev.loc[pe, "att"].mean()), np.nanmean(evb[:, pe], axis=1))
        # pre-specified target: event-time average over e=0..balance_e on cohorts observed
        # for every e in that window (fixed composition, Callaway-Sant'Anna balance_e)
        have = c[(c["e"] >= 0) & (c["e"] <= balance_e)].groupby("g")["e"].nunique()
        keep = have[have == balance_e + 1].index
        cb = c[c["g"].isin(keep) & (c["e"] >= 0) & (c["e"] <= balance_e)]
        if not cb.empty:
            ests, bts = [], []
            for e, sub in cb.groupby("e"):
                ww = sub["g"].map(n_g).to_numpy(float)
                ests.append(np.average(sub["att"], weights=ww))
                bts.append(_wavg(bc[:, sub.index.to_numpy()], ww))
            res.agg["balanced"] = (float(np.mean(ests)), np.nanmean(np.column_stack(bts), axis=1))
            res.agg["balanced_cohorts"] = (len(keep), None)
        # group aggregation: average of each cohort's post ATTs, then cohort-size weighted
        gp, gb, gw = [], [], []
        for g, sub in c[post].groupby("g"):
            gp.append(sub["att"].mean()); gb.append(np.nanmean(bc[:, sub.index.to_numpy()], axis=1))
            gw.append(n_g[g])
        res.agg["group"] = (float(np.average(gp, weights=gw)), _wavg(np.column_stack(gb), np.array(gw, float)))

    # ----------------------------------------------------------- diagnostics
    @staticmethod
    def pretrend_test(res: DIDResult, min_e: int = -15) -> dict:
        """Joint Wald test of all pre-period event-study coefficients using the full
        bootstrap covariance matrix (not the independence approximation)."""
        ev = res.event
        m = ((ev["e"] < 0) & (ev["e"] >= min_e)).to_numpy()
        if res.event_boot is None or m.sum() == 0:
            return {"wald": np.nan, "df": 0, "p": np.nan}
        if (ev.loc[m, "e"] == -1).all() and len(ev.loc[m]) == 1:
            pass
        theta = ev.loc[m, "att"].to_numpy()
        Bm = res.event_boot[:, m]
        okc = ~np.isnan(Bm).any(axis=0)
        theta, Bm = theta[okc], Bm[:, okc]
        Bm = Bm[~np.isnan(Bm).any(axis=1)]
        V = np.cov(Bm, rowvar=False)
        stat = float(theta @ np.linalg.pinv(np.atleast_2d(V)) @ theta)
        from scipy import stats
        return {"wald": stat, "df": int(len(theta)), "p": float(1 - stats.chi2.cdf(stat, len(theta))),
                "n_sig": int((np.abs(theta) > 1.96 * Bm.std(0, ddof=1)).sum())}

    def honest_rm(self, res_universal: DIDResult, mbar_grid=(0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0),
                  post_max: int = 8, pre_min: int = -15) -> pd.DataFrame:
        """
        Relative-magnitudes sensitivity in the spirit of Rambachan & Roth (2023, REStud):
        the post-treatment violation of parallel trends between consecutive periods is
        bounded by Mbar times the largest consecutive pre-period violation. With
        delta_{-1}=0, the bias of theta(e) is at most (e+1)*Mbar*D_max, so the bias of
        the average over e=0..post_max is at most Mbar*D_max*mean(e+1). Conservative
        (union-bound) confidence sets: point +- bias bound +- 1.96 se.
        Requires an event study estimated with base='universal'.
        """
        ev = res_universal.event.set_index("e")
        pre = ev.loc[(ev.index < 0) & (ev.index >= pre_min), "att"].sort_index()
        pre = pd.concat([pre, pd.Series({0: np.nan})]).drop(0)
        seq = pre.reindex(range(pre_min, 0)).fillna(0.0)          # delta_{-1} = 0 by normalisation
        dmax = float(np.abs(np.diff(seq.to_numpy())).max())
        e_post = [e for e in range(0, post_max + 1) if e in ev.index]
        theta = float(ev.loc[e_post, "att"].mean())
        se = float(np.nanstd(np.nanmean(res_universal.event_boot[:, [list(ev.index).index(e) for e in e_post]], axis=1), ddof=1))
        k = float(np.mean([e + 1 for e in e_post]))
        out = []
        for m in mbar_grid:
            bias = m * dmax * k
            out.append({"Mbar": m, "theta": theta, "lo": theta - bias - 1.96 * se,
                        "hi": theta + bias + 1.96 * se, "dmax_pre": dmax})
        df = pd.DataFrame(out)
        # breakdown value: smallest Mbar at which the CI includes zero
        if theta < 0:
            bd = max(0.0, (-theta - 1.96 * se) / (dmax * k)) if dmax > 0 else np.inf
        else:
            bd = max(0.0, (theta - 1.96 * se) / (dmax * k)) if dmax > 0 else np.inf
        df.attrs["breakdown_Mbar"] = bd
        return df

    def randomization_inference(self, outcome: str, n_perm: int = 1000, agg: str = "balanced",
                                covariates: list | None = None, seed: int = 7) -> dict:
        """Permute observed adoption years across ever-treated units (cohort sizes kept)."""
        rng = np.random.default_rng(seed)
        real = self.fit(outcome, covariates=covariates, bootstrap=False).agg[agg][0]
        treated = np.where(self.G > 0)[0]
        draws = []
        for _ in range(n_perm):
            Gp = self.G.copy()
            Gp[treated] = rng.permutation(self.G[treated])
            r = self.fit(outcome, covariates=covariates, G=Gp, bootstrap=False)
            if agg in r.agg:
                draws.append(r.agg[agg][0])
        draws = np.array(draws)
        p = (1 + np.sum(np.abs(draws) >= abs(real))) / (1 + len(draws))
        return {"outcome": outcome, "att": real, "ri_p": float(p), "n_perm": len(draws), "draws": draws}


def _wavg(M: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Row-wise weighted mean ignoring NaNs (B x k matrix, k weights)."""
    mask = ~np.isnan(M)
    num = np.nansum(M * w, axis=1)
    den = (mask * w).sum(axis=1)
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
