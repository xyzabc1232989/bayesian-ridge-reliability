"""Regenerates the manuscript figures that can be drawn from full_results.pkl.
Usage: python make_figures_from_pickle.py full_results.pkl figures/
Writes: fig-calibration-curves, fig-risk-coverage, fig-ensemble-stability,
        fig-quintile-rmse, fig-pit, fig-shift  (PDF + PNG each).
Not produced (need data that is not in the pickle): fig-regression-controls.
"""
import pickle
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm

CROPS = ["corn", "cotton_upland", "sorghum", "soybeans", "spring_wheat", "winter_wheat"]
LABEL = {"corn": "Corn", "cotton_upland": "Cotton", "sorghum": "Sorghum",
         "soybeans": "Soybeans", "spring_wheat": "Spring wheat", "winter_wheat": "Winter wheat"}
LEVELS = np.array([.1, .2, .3, .4, .5, .6, .7, .8, .9, .95])   # nominal central levels (ECE grid)

d = pickle.load(open(sys.argv[1], "rb"))
out = sys.argv[2].rstrip("/") + "/"


def grid(title_fn=None, ncols=3, h=2.6):
    fig, axs = plt.subplots(2, ncols, figsize=(3.3 * ncols, 2 * h), squeeze=False)
    return fig, axs.ravel()


def save(fig, name, legend_from=None, ncol=4):
    if legend_from is not None:
        h, l = legend_from.get_legend_handles_labels()
        fig.legend(h, l, loc="lower center", ncol=ncol, fontsize=8, frameon=False)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
    else:
        fig.tight_layout()
    fig.savefig(out + name + ".pdf")
    fig.savefig(out + name + ".png", dpi=200)
    plt.close(fig)


# ---- calibration curves ---------------------------------------------------
fig, axs = grid()
styles = [("primary", "Raw ensemble", "C0"), ("recal", "Global rescale", "C1"),
          ("ens_conformal", "Ensemble-normalised residual quantile", "C2"),
          ("conformal", "Split-conformal XGBoost", "C3")]
for ax, c in zip(axs, CROPS):
    ax.plot([0, 1], [0, 1], "k--", lw=.8)
    for key, lab, col in styles:
        ax.plot(LEVELS, d[c][key]["coverage_curve"], marker="o", ms=3, lw=1.2, color=col, label=lab)
    ax.set_title(LABEL[c], fontsize=10); ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=.3)
for ax in axs[3:]: ax.set_xlabel("Nominal coverage")
for ax in axs[::3]: ax.set_ylabel("Empirical coverage")
save(fig, "fig-calibration-curves", legend_from=axs[0], ncol=4)

# ---- risk-coverage (recomputed from saved predictions) ---------------------
fracs = np.linspace(0.05, 1.0, 40)


def rc_curve(score, e2, rng):
    order = np.lexsort((rng.random(len(score)), score))
    cum = np.sqrt(np.cumsum(e2[order]) / np.arange(1, len(e2) + 1))
    idx = (fracs * len(e2)).astype(int) - 1
    return cum[idx]


fig, axs = grid()
rng = np.random.default_rng(0)
for ax, c in zip(axs, CROPS):
    a = d[c]["arrays"]; e2 = (a["y_true"] - a["y_hat"]) ** 2
    for lab, sc, col, ls in [("Ensemble variance", a["tot"], "C0", "-"), ("County std", a["chs"], "C1", "-"),
                             ("Feature leverage", a["leverage"], "C2", "-"), ("Oracle", e2, "k", ":")]:
        ax.plot(fracs, rc_curve(sc, e2, rng), color=col, ls=ls, lw=1.3, label=lab)
    ax.axhline(np.sqrt(e2.mean()), color="gray", ls="--", lw=1, label="Random ordering")
    ax.set_title(LABEL[c], fontsize=10); ax.grid(alpha=.3)
for ax in axs[3:]: ax.set_xlabel("Fraction retained (most confident first)")
for ax in axs[::3]: ax.set_ylabel("RMSE of retained rows")
save(fig, "fig-risk-coverage", legend_from=axs[0], ncol=5)

# ---- ensemble stability ---------------------------------------------------
fig, ax = plt.subplots(figsize=(5.2, 3.4))
for c in CROPS:
    s = d[c]["stability"]; ax.plot(s["n"], s["cv"], marker="o", ms=3, label=LABEL[c])
ax.set_xlabel("Ensemble size"); ax.set_ylabel("CV of epistemic variance"); ax.grid(alpha=.3); ax.legend(fontsize=7)
save(fig, "fig-ensemble-stability")

# ---- RMSE by variance quintile -------------------------------------------
fig, axs = grid()
for ax, c in zip(axs, CROPS):
    q = d[c]["primary"]["quintile_rmse"]
    ax.bar(range(1, 6), [q[i] for i in range(5)], color="C0")
    ax.set_title(LABEL[c], fontsize=10); ax.set_xticks(range(1, 6)); ax.grid(alpha=.3, axis="y")
    ax.set_ylim(0, max(q.values()) * 1.2)
for ax in axs[3:]: ax.set_xlabel("Predicted-variance quintile (1 = lowest)")
for ax in axs[::3]: ax.set_ylabel("RMSE")
save(fig, "fig-quintile-rmse")

# ---- PIT histograms (raw and global-rescale) -------------------------------
fig, axs = plt.subplots(2, 6, figsize=(15, 4.6), squeeze=False)
for j, c in enumerate(CROPS):
    a = d[c]["arrays"]; s2 = d[c]["recal"]["var_scale_val"]
    for i, (lab, v) in enumerate([("Raw", a["tot"]), ("Rescaled", a["tot"] * s2)]):
        pit = norm.cdf((a["y_true"] - a["y_hat"]) / np.sqrt(v))
        ax = axs[i, j]; ax.hist(pit, bins=10, range=(0, 1), density=True, color="C0" if i == 0 else "C1")
        ax.axhline(1, color="k", ls=":", lw=1); ax.set_ylim(0, 2.2)
        if i == 0: ax.set_title(LABEL[c], fontsize=10)
        if j == 0: ax.set_ylabel(lab + "\ndensity")
        if i == 1: ax.set_xlabel("PIT")
save(fig, "fig-pit")

# ---- year-level epistemic variance and RMSE (relative to first test year) --
fig, axs = plt.subplots(1, 2, figsize=(8.2, 3.2))
for c in CROPS:
    a = d[c]["arrays"]; yrs = np.unique(a["year"]); e2 = (a["y_true"] - a["y_hat"]) ** 2
    epi = np.array([a["epi"][a["year"] == y].mean() for y in yrs])
    rmse = np.array([np.sqrt(e2[a["year"] == y].mean()) for y in yrs])
    axs[0].plot(yrs, epi / epi[0], lw=1.2, label=LABEL[c]); axs[1].plot(yrs, rmse / rmse[0], lw=1.2)
axs[0].set_ylabel("Mean epistemic variance (relative to 2006)"); axs[1].set_ylabel("RMSE (relative to 2006)")
for ax in axs: ax.set_xlabel("Test year"); ax.grid(alpha=.3)
axs[0].legend(fontsize=7)
save(fig, "fig-shift")
print("done")
