"""Turns the arrays written by extra_experiments.py (modal volume get uncertainty-out extra ...)
into one CSV per crop for compute_missing_metrics.py.

Layout expected:  <extra_dir>/<crop>/{y_true,fips,year}.npy and mu_<name>.npy / var_<name>.npy
(if the files sit directly in <extra_dir>, pass --crop).
county_std and the default ensemble come from full_results.pkl (same row order; checked).

    python extra_to_csv.py extra/ full_results.pkl --out csv/
    python compute_missing_metrics.py csv/corn.csv --ref-var <val MSE> --models ens nosub cm_nosub cm_sub --n-boot 1000
"""
import argparse, glob, os, pickle
import numpy as np
import pandas as pd

CROPS = ["corn", "cotton_upland", "sorghum", "soybeans", "spring_wheat", "winter_wheat"]
# name in the CSV -> (mu file stem, var file stem) ; only models that have a variance can be scored
MODELS = {"nosub": ("direct_br_ens_nosub", "direct_br_ens_nosub"),
          "cm_nosub": ("cm+br_ens_nosub", "cm+br_ens_nosub"),
          "cm_sub": ("cm+br_ens_sub", "cm+br_ens_sub")}

ap = argparse.ArgumentParser()
ap.add_argument("extra_dir"); ap.add_argument("pickle"); ap.add_argument("--out", default="csv")
ap.add_argument("--crop", default=None)
a = ap.parse_args()
d = pickle.load(open(a.pickle, "rb"))
os.makedirs(a.out, exist_ok=True)
for crop in ([a.crop] if a.crop else CROPS):
    folder = a.extra_dir if a.crop else os.path.join(a.extra_dir, crop)
    if not os.path.isdir(folder):
        print("skip", crop, "(no folder)"); continue
    ld = lambda n: np.load(os.path.join(folder, n + ".npy")).astype(float)
    A = d[crop]["arrays"]
    y = ld("y_true")
    assert len(y) == len(A["y_true"]) and np.allclose(y, A["y_true"], atol=1e-5), f"{crop}: row order differs from pickle"
    df = pd.DataFrame({"county": ld("fips").astype(int), "year": ld("year").astype(int), "y": y,
                       "county_std": A["chs"], "ens_mu": A["y_hat"], "ens_var": A["tot"]})
    for name, (mu_s, var_s) in MODELS.items():
        if os.path.exists(os.path.join(folder, f"mu_{mu_s}.npy")) and os.path.exists(os.path.join(folder, f"var_{var_s}.npy")):
            df[f"{name}_mu"], df[f"{name}_var"] = ld(f"mu_{mu_s}"), ld(f"var_{var_s}")
    assert (df.filter(like="_var") > 0).all().all(), "non-positive variance"
    df.to_csv(os.path.join(a.out, f"{crop}.csv"), index=False)
    print("wrote", crop, [c[:-3] for c in df.columns if c.endswith("_mu")])
