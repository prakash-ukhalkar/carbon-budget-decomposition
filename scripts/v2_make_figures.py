"""Figures for the v2 design (reads outputs/v2/tables, writes outputs/v2/figures as PNG+PDF)."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
T, F = ROOT / "outputs" / "v2" / "tables", ROOT / "outputs" / "v2" / "figures"
F.mkdir(parents=True, exist_ok=True)
# validated categorical palette (dataviz reference instance), fixed order
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
INK, MUTED, GRID = "#1f2328", "#59636e", "#e6e8eb"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "savefig.dpi": 300, "savefig.bbox": "tight"})
SHORT = {"d_log_C": "Emissions\nC", "d_log_P": "Population\nP", "d_log_g": "Affluence\nY/P",
         "d_log_CY": "Emissions per\nGDP, C/Y", "d_log_e": "Energy\nintensity E/Y",
         "d_log_s": "Fossil share\nEf/E", "d_log_phi": "Fossil carbon\nintensity C/Ef"}


def save(fig, name):
    fig.savefig(F / f"{name}.png")
    fig.savefig(F / f"{name}.pdf")
    plt.close(fig)


def title(ax, txt):
    ax.set_title(txt, loc="left", fontsize=9, color=INK)


# Fig 1 adoption timeline & treatment intensity -------------------------------------
ad = pd.read_csv(T / "T1_adopters.csv")
fig, (a, b) = plt.subplots(1, 2, figsize=(9, 4.2), gridspec_kw={"width_ratios": [1, 1.2]})
yrs = np.arange(1990, 2023)
for inst, c, lab in [("tax", BLUE, "Carbon tax first"), ("ets", ORANGE, "ETS first")]:
    cum = [((ad.first_year <= y) & (ad.instrument == inst)).sum() for y in yrs]
    a.step(yrs, cum, where="post", color=c, lw=2)
    a.text(2022.6, cum[-1], lab, color=INK, va="center", fontsize=8)
a.set_xlim(1989, 2031)
a.set_ylabel("Number of adopting countries")
title(a, "a. Cumulative adopters")
ads = ad.sort_values("ecp_first5_usd2015")
b.barh(ads.iso3, ads.ecp_first5_usd2015, color=[BLUE if i == "tax" else ORANGE for i in ads.instrument],
       height=0.72, edgecolor="white", linewidth=1)
med = ads.ecp_first5_usd2015.median()
b.axvline(med, color=MUTED, lw=1, ls="--")
b.text(med, -1.2, f" median {med:.1f}", color=MUTED, fontsize=7)
b.set_xlabel("Emissions-weighted price, first 5 years (2015 USD/tCO2)")
b.tick_params(axis="y", labelsize=6)
b.grid(axis="y", visible=False)
title(b, "b. Treatment intensity (blue = tax first, orange = ETS first)")
save(fig, "fig1_adoption_and_price")

# Fig 2 causal Kaya decomposition: primary vs high-income comparisons ----------------
t3b = pd.read_csv(T / "T3b_identification.csv")
order = ["d_log_C", "d_log_P", "d_log_g", "d_log_CY", "d_log_e", "d_log_s", "d_log_phi"]
specs = [("Primary: 5-yr base, not-yet-treated", BLUE, "All comparison countries"),
         ("Comparisons restricted to high-income countries", ORANGE, "High-income comparisons")]
fig, ax = plt.subplots(figsize=(8.6, 3.9))
x = np.arange(len(order))
for j, (spec, c, lab) in enumerate(specs):
    s = t3b[t3b.spec == spec].set_index("outcome").loc[order]
    xx = x + (j - 0.5) * 0.34
    ax.bar(xx, s.att_balanced * 100, width=0.32, color=c, edgecolor="white", linewidth=2, label=lab)
    ax.errorbar(xx, s.att_balanced * 100, yerr=1.96 * s.se_balanced * 100, fmt="none", ecolor=INK, elinewidth=0.9, capsize=2)
ax.axhline(0, color=INK, lw=0.8)
ax.axvspan(0.5, 2.5, color=GRID, alpha=0.5, lw=0, zorder=0)
ax.text(1.5, ax.get_ylim()[0] * 0.95, "negative-control channels", ha="center", va="bottom", fontsize=7, color=MUTED)
ax.axvline(3.5, color=MUTED, lw=0.6, ls=":")
ax.text(5, ax.get_ylim()[0] * 0.95, "C/Y = E/Y x Ef/E x C/Ef", ha="center", va="bottom", fontsize=7, color=MUTED)
ax.set_xticks(x, [SHORT[o] for o in order], fontsize=8)
ax.set_ylabel("ATT, % per year (95% CI)")
ax.legend(frameon=False, fontsize=8, loc="upper right")
ax.grid(axis="x", visible=False)
save(fig, "fig2_causal_kaya_decomposition")

# Fig 3 event studies ----------------------------------------------------------------
panels = [("d_log_C", INK), ("d_log_g", ORANGE), ("d_log_CY", BLUE), ("d_low_carbon_share_elec", GREEN)]
names = {"d_log_C": "Emissions (log growth)", "d_log_g": "Affluence (log growth)",
         "d_log_CY": "Emissions per unit GDP (log growth)", "d_low_carbon_share_elec": "Low-carbon share of electricity (pp/yr)"}
fig, axes = plt.subplots(2, 2, figsize=(8.4, 5.6), sharex=True)
for ax, (k, c) in zip(axes.ravel(), panels):
    ev = pd.read_csv(T / f"event_{k}.csv")
    ev = ev[(ev.e >= -15) & (ev.e <= 10)].set_index("e").reindex(range(-15, 11))  # gaps stay gaps
    ev = ev.reset_index().rename(columns={"index": "e"})
    sc = 1 if "share" in k else 100
    ax.fill_between(ev.e, ev.lo * sc, ev.hi * sc, color=c, alpha=0.16, lw=0)
    ax.plot(ev.e, ev.att * sc, color=c, lw=2, marker="o", ms=3)
    ax.axhline(0, color=INK, lw=0.8)
    ax.axvspan(-5.5, -0.5, color=GRID, alpha=0.6, lw=0)
    title(ax, names[k])
axes[0, 0].text(-3, axes[0, 0].get_ylim()[1], "base window", ha="center", va="top", fontsize=7, color=MUTED)
for ax in axes[1]:
    ax.set_xlabel("Years relative to adoption")
axes[0, 0].set_ylabel("Effect on growth (% pts)")
axes[1, 0].set_ylabel("Effect on growth (% pts)")
axes[1, 1].set_ylabel("Effect (pp per year)")
save(fig, "fig3_event_studies")

# Fig 4 mechanisms across specifications ----------------------------------------------
m = pd.read_csv(T / "T5_mechanisms.csv")
labs = m.label.unique()
specs = [("Primary", BLUE), ("High-income comparisons", ORANGE), ("Conditional PT (covariates)", AQUA),
         ("Drop 2005 EU ETS cohort", MAGENTA)]
fig, ax = plt.subplots(figsize=(8.4, 4.4))
y0 = np.arange(len(labs))[::-1]
for j, (sp, c) in enumerate(specs):
    s = m[m.spec == sp].set_index("label").loc[labs]
    yy = y0 + (1.5 - j) * 0.18
    ax.errorbar(s.att_balanced, yy, xerr=1.96 * s.se_balanced, fmt="o", color=c, ms=4.5, lw=1.4, label=sp)
ax.axvline(0, color=INK, lw=0.8)
ax.set_yticks(y0, [l.replace(" (", "\n(") for l in labs], fontsize=7)
ax.set_xlabel("ATT (balanced event-time average, 95% CI)")
ax.legend(frameon=False, fontsize=7, loc="lower right")
ax.grid(axis="y", visible=False)
save(fig, "fig4_mechanisms")

# Fig 5 dose-response -------------------------------------------------------------------
ue = pd.read_csv(T / "T6c_unit_effects.csv")
dr = pd.read_csv(T / "T6b_dose_response.csv").set_index("outcome")
fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.4))
for ax, k, c, sc, unit in [(axes[0], "d_log_g", ORANGE, 100, "% per year"),
                           (axes[1], "d_log_CY", BLUE, 100, "% per year")]:
    s = ue[ue.outcome == k]
    xs = np.log1p(s.ecp)
    ax.scatter(xs, s.att_i * sc, color=c, s=30, edgecolor="white", linewidth=1, zorder=3)
    lim = s.att_i.abs().quantile(0.75)
    for _, r in s[s.att_i.abs() > lim].iterrows():
        ax.annotate(r.iso3, (np.log1p(r.ecp), r.att_i * sc), fontsize=5.5, color=MUTED, xytext=(2, 1), textcoords="offset points")
    sl = dr.loc[k, "slope_per_log1p_usd"]
    b0 = (s.att_i - sl * xs).mean()
    gx = np.linspace(0, xs.max(), 50)
    ax.plot(gx, (b0 + sl * gx) * sc, color=INK, lw=1.4)
    ax.axhline(0, color=MUTED, lw=0.8)
    title(ax, f"{'b. Emissions per unit GDP (C/Y)' if k == 'd_log_CY' else 'a. Affluence (negative control)'}: "
              f"slope {sl*sc:+.2f} (p={dr.loc[k, 'p']:.2f})")
    ax.set_xlabel("log(1 + carbon price, 2015 USD/t)")
    ax.set_ylabel(f"Country-level ATT ({unit})")
save(fig, "fig5_dose_response")

# Fig 6 robustness forest -----------------------------------------------------------
rb = pd.read_csv(T / "T7_robustness.csv")
checks = list(rb.check.unique())
fig, axes = plt.subplots(1, 3, figsize=(10, 4.4), sharey=True)
y = np.arange(len(checks))[::-1]
for ax, lab, c in zip(axes, ["Emissions, C", "Affluence, Y/P", "Emissions intensity of GDP, C/Y"], [INK, ORANGE, BLUE]):
    s = rb[rb.label == lab].set_index("check").loc[checks]
    ax.errorbar(s.att_balanced * 100, y, xerr=1.96 * s.se_balanced * 100, fmt="o", color=c, ms=4.5, lw=1.4)
    ax.axvline(0, color=INK, lw=0.8)
    title(ax, lab)
    ax.set_xlabel("ATT, % per year (95% CI)")
    ax.grid(axis="y", visible=False)
axes[0].set_yticks(y, checks, fontsize=7)
save(fig, "fig6_robustness")

# Fig 7 randomisation inference -------------------------------------------------------
dr_ = np.load(T / "ri_draws.npz")
inf = pd.read_csv(T / "T8_inference.csv").set_index("outcome")
keys = ["d_log_C", "d_log_CY", "d_low_carbon_share_elec"]
fig, axes = plt.subplots(1, 3, figsize=(10, 2.9))
for ax, k, c in zip(axes, keys, [INK, BLUE, GREEN]):
    ax.hist(dr_[k], bins=40, color=c, alpha=0.55, edgecolor="white", linewidth=0.5)
    ax.axvline(inf.loc[k, "att_balanced"], color=INK, lw=2)
    title(ax, f"{inf.loc[k, 'label'].split(',')[0].split('(')[0].strip()}: RI p = {inf.loc[k, 'ri_p']:.3f}")
    ax.set_xlabel("Placebo ATT (1,000 permutations)")
axes[0].set_ylabel("Count")
save(fig, "fig7_randomisation_inference")

# Fig 8 pooled SCM: emissions gap = affluence gap + emissions-per-GDP gap ---------------
gfile = T / "scm_gaps.csv"
if gfile.exists():
    g = pd.read_csv(gfile)
    pooled = pd.read_csv(T / "T9_scm_pooled.csv")
    spec = [("log_C", INK, "a. Emissions (log)"), ("log_g", ORANGE, "b. Affluence (log GDP pc)"),
            ("log_CY", BLUE, "c. Emissions per GDP (log)"), ("low_carbon_share_elec", GREEN, "d. Low-carbon electricity (pp)")]
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.4))
    for ax, (v, c, nm) in zip(axes, spec):
        gg = g[(g.outcome == v) & (g.good_fit)]
        for _, s_ in gg.groupby("iso3"):
            ax.plot(s_.e, s_.gap, color=c, alpha=0.15, lw=0.8)
        mean = gg.groupby("e").gap.mean()
        ax.plot(mean.index, mean.values, color=c, lw=2.2)
        ax.axhline(0, color=INK, lw=0.8)
        ax.axvline(-0.5, color=MUTED, ls="--", lw=0.8)
        pr = pooled[(pooled.outcome == v) & (pooled.cases == "good_fit")]
        sub = f"gap {pr.avg_gap.iat[0]:+.3f}, p={pr.p_pooled.iat[0]:.3f}, n={pr.n_cases.iat[0]}" if len(pr) else ""
        ax.set_title(nm + "\n" + sub, loc="left", fontsize=8, color=INK)
        ax.set_xlabel("Years relative to adoption")
    axes[0].set_ylabel("Treated minus synthetic")
    fig.tight_layout()
    save(fig, "fig8_scm_pooled")
print("figures written to", F)
