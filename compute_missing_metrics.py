"""
Computes the quantities the manuscript currently says were "not computed", from saved
test-set predictions. Run once per crop and per score set, then send me the printed tables.

INPUT (one CSV or parquet per crop; one row per test county-year):
  county, year, y            observed normalised detrended yield
  <name>_mu, <name>_var      predictive mean and total predictive variance of each model,
                             e.g. ens, deepens, hetgbm, and the design variants of the ensemble
  county_std                 county historical std (the model-free control)
Also pass --ref-var: the constant variance of the Gaussian reference (fit on VALIDATION data,
e.g. mean squared validation error), the same value you used for the existing CRPSS table.

Usage:
  python compute_missing_metrics.py crop.parquet --ref-var 0.0072 --models ens deepens hetgbm \
         --variants ens_nosub ens_cb_nosub --n-boot 1000 --seed 0
"""
import argparse
import numpy as np
import pandas as pd
from scipy.special import ndtr
from scipy.stats import rankdata

SQ2PI = np.sqrt(2 * np.pi)


def crps_gauss(y, mu, var):
    s = np.sqrt(var)
    z = (y - mu) / s
    pdf = np.exp(-0.5 * z**2) / SQ2PI
    return s * (z * (2 * ndtr(z) - 1) + 2 * pdf - 1 / np.sqrt(np.pi))


def nll_gauss(y, mu, var):
    return 0.5 * np.log(2 * np.pi * var) + 0.5 * (y - mu) ** 2 / var


def wcorr(a, b, w):
    """Weighted Pearson correlation of (pre-computed) ranks = weighted Spearman."""
    w = w / w.sum()
    ma, mb = (w * a).sum(), (w * b).sum()
    cov = (w * (a - ma) * (b - mb)).sum()
    return cov / np.sqrt((w * (a - ma) ** 2).sum() * (w * (b - mb) ** 2).sum())


def aurc(score, e2, w, tiebreak):
    """Weighted AURC: rows sorted by ascending score, risk = RMSE of retained rows,
    trapezoid over coverage with (0,0) added. Random reference = full-sample RMSE."""
    keep = w > 0                      # rows with zero bootstrap weight are absent
    score, e2, w, tiebreak = score[keep], e2[keep], w[keep], tiebreak[keep]
    order = np.lexsort((tiebreak, score))
    ww, ee = w[order], e2[order]
    cov = np.cumsum(ww) / ww.sum()
    risk = np.sqrt(np.cumsum(ww * ee) / np.cumsum(ww))
    x = np.concatenate([[0.0], cov])
    r = np.concatenate([[0.0], risk])
    trap = getattr(np, "trapezoid", None) or np.trapz
    return trap(r, x)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--ref-var", type=float, required=True)
    ap.add_argument("--models", nargs="+", default=["ens"])
    ap.add_argument("--variants", nargs="*", default=[])
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    df = pd.read_parquet(a.path) if a.path.endswith(".parquet") else pd.read_csv(a.path)
    rng = np.random.default_rng(a.seed)
    y = df["y"].to_numpy()
    cid, cu = pd.factorize(df["county"])
    yid, yu = pd.factorize(df["year"])
    tie = rng.random(len(df))
    names = list(a.models) + list(a.variants)

    mu = {m: df[f"{m}_mu"].to_numpy() for m in names}
    var = {m: df[f"{m}_var"].to_numpy() for m in names}
    e2 = {m: (y - mu[m]) ** 2 for m in names}
    cstd = df["county_std"].to_numpy()
    rk = {m: rankdata(var[m]) for m in names}
    rk["county_std"] = rankdata(cstd)
    rk_e2 = {m: rankdata(e2[m]) for m in names}

    # ---- point estimates --------------------------------------------------
    crps_ref = crps_gauss(y, mu[names[0]], np.full(len(y), a.ref_var))
    rows = []
    for m in names:
        crps_m = crps_gauss(y, mu[m], var[m])
        rows.append(dict(model=m,
                         spearman=wcorr(rk[m], rk_e2[m], np.ones(len(y))),
                         nll=nll_gauss(y, mu[m], var[m]).mean(),
                         crps=crps_m.mean(),
                         crpss_vs_const=1 - crps_m.mean() /
                         crps_gauss(y, mu[m], np.full(len(y), a.ref_var)).mean()))
    point = pd.DataFrame(rows).set_index("model")

    # ---- county x year (pigeonhole) bootstrap, identical weights for paired contrasts ----
    keys = ["spearman_diff_vs_countystd", "aurc_minus_random", "aurc_minus_countystd",
            "crpss_vs_const", "dNLL_vs_const"]
    boot = {(m, k): [] for m in names for k in keys}
    for _ in range(a.n_boot):
        wc = np.bincount(rng.integers(0, len(cu), len(cu)), minlength=len(cu))
        wy = np.bincount(rng.integers(0, len(yu), len(yu)), minlength=len(yu))
        w = (wc[cid] * wy[yid]).astype(float)
        if w.sum() == 0:
            continue
        rmse_full = np.sqrt((w * e2[names[0]]).sum() / w.sum())  # per-model below
        for m in names:
            rmse_m = np.sqrt((w * e2[m]).sum() / w.sum())
            s_m = wcorr(rk[m], rk_e2[m], w)
            s_c = wcorr(rk["county_std"], rk_e2[m], w)
            boot[(m, "spearman_diff_vs_countystd")].append(s_c - s_m)  # + favours county std
            a_m = aurc(var[m], e2[m], w, tie)
            a_c = aurc(cstd, e2[m], w, tie)
            boot[(m, "aurc_minus_random")].append(a_m - rmse_m)          # < 0 beats random
            boot[(m, "aurc_minus_countystd")].append(a_m - a_c)          # < 0 beats county std
            c_m = (w * crps_gauss(y, mu[m], var[m])).sum() / w.sum()
            c_r = (w * crps_gauss(y, mu[m], np.full(len(y), a.ref_var))).sum() / w.sum()
            boot[(m, "crpss_vs_const")].append(1 - c_m / c_r)
            n_m = (w * nll_gauss(y, mu[m], var[m])).sum() / w.sum()
            n_r = (w * nll_gauss(y, mu[m], np.full(len(y), a.ref_var))).sum() / w.sum()
            boot[(m, "dNLL_vs_const")].append(n_r - n_m)                # + = model better

    out = []
    for m in names:
        r = dict(model=m)
        for k in keys:
            v = np.array(boot[(m, k)])
            r[k] = f"{np.median(v):+.3f} [{np.percentile(v, 2.5):+.3f}, {np.percentile(v, 97.5):+.3f}]"
        out.append(r)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", None)
    point.round(5).to_csv(a.path + ".point.csv")
    pd.DataFrame(out).set_index("model").to_csv(a.path + ".bootstrap.csv")
    print("\nPoint estimates:\n", point.round(4))
    print(f"\ncounty x year bootstrap, median [95% CI] (n_boot={a.n_boot}):\n",
          pd.DataFrame(out).set_index("model"))


if __name__ == "__main__":
    main()
