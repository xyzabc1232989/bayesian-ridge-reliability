"""Cluster-robust regression of log squared error on log epistemic variance (county-clustered SEs),
with progressively added controls, drawn from full_results.pkl.
Usage: python make_regression_figure.py full_results.pkl figures/
Specs: focus only | + leverage | + leverage + county std | + year FE | county + year FE (+ leverage).
(The training-row-count control used in the text's M3 is not in the pickle and is not drawn.)"""
import pickle, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

CROPS = ["corn", "cotton_upland", "sorghum", "soybeans", "spring_wheat", "winter_wheat"]
LABEL = {"corn": "Corn", "cotton_upland": "Cotton", "sorghum": "Sorghum", "soybeans": "Soybeans",
         "spring_wheat": "Spring wheat", "winter_wheat": "Winter wheat"}
d = pickle.load(open(sys.argv[1], "rb")); out = sys.argv[2].rstrip("/") + "/"

def fit(y, X, groups):
    X = np.column_stack([np.ones(len(y)), X]); b = np.linalg.lstsq(X, y, rcond=None)[0]; r = y - X @ b
    XtXi = np.linalg.inv(X.T @ X); g = pd.factorize(groups)[0]
    S = pd.DataFrame(X * r[:, None]).groupby(g).sum().to_numpy(); G = len(S); n, k = X.shape
    V = XtXi @ (S.T @ S) @ XtXi * (G / (G - 1)) * ((n - 1) / (n - k))
    return b[1], np.sqrt(V[1, 1])

def dm(v, codes, it=30):
    v = v.copy()
    for _ in range(it):
        for c in codes: v = v - pd.Series(v).groupby(c).transform("mean").to_numpy()
    return v

SPECS = ["Focus only", "+ leverage", "+ county std", "+ year FE", "County + year FE"]
fig, axs = plt.subplots(2, 3, figsize=(10.5, 5.6), sharey=False)
for ax, c in zip(axs.ravel(), CROPS):
    a = d[c]["arrays"]; y = np.log((a["y_true"] - a["y_hat"]) ** 2 + 1e-12)
    e = np.log(a["epi"]); lv = np.log(a["leverage"] + 1e-12); cs = np.log(a["chs"] + 1e-12)
    cty = pd.factorize(a["fips"])[0]; yr = pd.factorize(a["year"])[0]
    res = [fit(y, e[:, None], cty), fit(y, np.column_stack([e, lv]), cty), fit(y, np.column_stack([e, lv, cs]), cty)]
    res.append(fit(dm(y, [yr]), np.column_stack([dm(e, [yr]), dm(lv, [yr]), dm(cs, [yr])]), cty))
    res.append(fit(dm(y, [cty, yr]), np.column_stack([dm(e, [cty, yr]), dm(lv, [cty, yr])]), cty))
    b = np.array([r[0] for r in res]); se = np.array([r[1] for r in res])
    ax.errorbar(range(5), b, yerr=1.96 * se, fmt="o", ms=4, capsize=3, color="C0")
    ax.axhline(0, color="k", lw=.8, ls="--"); ax.set_title(LABEL[c], fontsize=10); ax.grid(alpha=.3)
    ax.set_xticks(range(5)); ax.set_xticklabels(SPECS, rotation=35, ha="right", fontsize=7)
axs[0, 0].set_ylabel("Coefficient of log epistemic variance"); axs[1, 0].set_ylabel("Coefficient of log epistemic variance")
fig.tight_layout(); fig.savefig(out + "fig-regression-controls.pdf"); fig.savefig(out + "fig-regression-controls.png", dpi=200)
print("done")
