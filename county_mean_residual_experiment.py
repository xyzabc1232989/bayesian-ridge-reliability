"""County mean + residual learner, and a primary-estimator rerun without the feature subspace.

Run inside your pipeline, where X_* are the PCA features and y_* the normalised detrended yields,
c_* the county ids (FIPS). Everything is fitted on TRAINING rows only.

    from county_mean_residual_experiment import run_crop
    out = run_crop(X_tr, y_tr, c_tr, X_te, y_te, c_te, ensemble_fn=my_br_ensemble_no_subspace)
    print(out["rmse"])                      # county mean, direct models, county mean + residual models
    # out["preds"][name] = (mu, var_or_None) for export with save_for_metrics(...)

ensemble_fn(X_tr, r_tr, X_te) -> (mu, total_var): plug in YOUR Bayesian-ridge ensemble (subspace=1.0 for the
no-subspace primary estimator). The default below is a simple stand-in, not your exact implementation.
"""
import numpy as np
from sklearn.linear_model import BayesianRidge, Ridge
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

try:
    from xgboost import XGBRegressor
except ImportError:           # fall back so the script still runs
    XGBRegressor = None


def county_mean_fit(y_tr, c_tr):
    s = {}
    for c, y in zip(c_tr, y_tr):
        s.setdefault(c, []).append(y)
    gm = float(np.mean(y_tr))
    return {c: float(np.mean(v)) for c, v in s.items()}, gm


def county_mean_predict(table, gm, c):
    return np.array([table.get(ci, gm) for ci in c])


def default_br_ensemble(X_tr, r_tr, X_te, M=30, subspace=1.0, seed=42):
    """Stand-in: bootstrap rows (+ optional random feature subspace); returns mixture mean/variance."""
    rng = np.random.default_rng(seed)
    n, p = X_tr.shape
    mus, vs = [], []
    for _ in range(M):
        rows = rng.integers(0, n, n)
        cols = np.arange(p) if subspace >= 1 else rng.choice(p, max(1, int(subspace * p)), replace=False)
        m = BayesianRidge().fit(X_tr[rows][:, cols], r_tr[rows])
        mu, sd = m.predict(X_te[:, cols], return_std=True)
        mus.append(mu); vs.append(sd ** 2)
    mus, vs = np.array(mus), np.array(vs)
    return mus.mean(0), vs.mean(0) + mus.var(0)       # law of total variance


def run_crop(X_tr, y_tr, c_tr, X_te, y_te, c_te, ensemble_fn=default_br_ensemble, seed=42):
    rmse = lambda p: float(np.sqrt(np.mean((y_te - p) ** 2)))
    table, gm = county_mean_fit(y_tr, c_tr)
    cm_tr, cm_te = county_mean_predict(table, gm, c_tr), county_mean_predict(table, gm, c_te)
    r_tr = y_tr - cm_tr                                  # NB: in-sample county means; see note below
    preds, out = {}, {}
    preds["county_mean"] = (cm_te, None)
    learners = {"ridge": lambda: Ridge(alpha=10.0), "rf": lambda: RandomForestRegressor(200, n_jobs=-1, random_state=seed),
                "gbm": lambda: GradientBoostingRegressor(random_state=seed)}
    if XGBRegressor is not None:
        learners["xgb"] = lambda: XGBRegressor(n_estimators=300, max_depth=4, learning_rate=0.05, random_state=seed, n_jobs=-1)
    for name, make in learners.items():
        preds[f"direct_{name}"] = (make().fit(X_tr, y_tr).predict(X_te), None)          # weather-only baseline
        preds[f"cm+{name}"] = (cm_te + make().fit(X_tr, r_tr).predict(X_te), None)      # county mean + residual learner
    mu, var = ensemble_fn(X_tr, r_tr, X_te)
    preds["cm+br_ens"] = (cm_te + mu, var)                                             # residual ensemble WITH variance
    for k, (p, _) in preds.items():
        out[k] = rmse(p)
    return {"rmse": out, "preds": preds}

# Note: county means computed on the same training rows make training residuals slightly optimistic for small
# counties. If that matters, use leave-one-year-out county means for r_tr (shrink toward the global mean).
