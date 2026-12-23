"""Call this from your pipeline (where the arrays exist) once per crop, then run
compute_missing_metrics.py on each CSV. Every array must be in the SAME test-row order.

Example, at the end of your per-crop run:

    from export_predictions_template import save_for_metrics
    a = results[crop]["arrays"]                       # already in full_results.pkl
    save_for_metrics(
        f"{crop}.csv", y=a["y_true"], fips=a["fips"], year=a["year"], county_std=a["chs"],
        models={
            "ens":      (a["y_hat"], a["tot"]),                 # Bayesian-ridge ensemble
            "deepens":  (deep_mu, deep_var),                    # deep ensemble: mean and TOTAL variance
            "hetgbm":   (a["y_hat"], hetero_var),               # heteroscedastic GBM noise model
            "ens_nosub":    (mu_nosub, var_nosub),              # design variants (seed 42, or seed mean)
            "ens_cb_nosub": (mu_cb_nosub, var_cb_nosub),
        })

Then:
    python compute_missing_metrics.py corn.csv --ref-var <validation MSE used for CRPSS> \
        --models ens deepens hetgbm --variants ens_nosub ens_cb_nosub --n-boot 1000 --seed 0
and send me the printed tables (or the *.point.csv / *.bootstrap.csv files it writes).
"""
import numpy as np
import pandas as pd


def save_for_metrics(path, y, fips, year, county_std, models):
    df = pd.DataFrame({"county": np.asarray(fips), "year": np.asarray(year),
                       "y": np.asarray(y), "county_std": np.asarray(county_std)})
    for name, (mu, var) in models.items():
        df[f"{name}_mu"] = np.asarray(mu)
        df[f"{name}_var"] = np.asarray(var)
    assert df.notna().all().all(), "NaNs in exported predictions"
    assert (df.filter(like="_var") > 0).all().all(), "non-positive variance"
    df.to_csv(path, index=False)
