# -*- coding: utf-8 -*-
"""Step 3. Between-study "level" models and few-shot (anchored) transfer, all leave-one-study-out.

Level model:  log10 C_ij = X_ij beta + log10 W(alpha; x1_j, x2_j) + b_j + e_ij ,  b_j ~ N(0, tau2), e ~ N(0, sig2)
  W = fraction of a power-law size spectrum (1-5000 um reference) that falls in the study's window.
  alpha is either fixed (1.6 = DURUM correction factor) or profiled on the TRAINING studies only.
Few-shot: k records of the held-out study act as anchors; its offset is updated by empirical-Bayes shrinkage.
"""
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
from common import load, log10_window, metrics, RES

warnings.filterwarnings("ignore")
rng = np.random.default_rng(42)
d = load()
y = d["log10_y"].to_numpy()
studies = d["study"].to_numpy()
ALPHAS = np.round(np.arange(1.05, 3.55, 0.05), 2)


def design(df, spec):
    cols = [pd.Series(1.0, index=df.index, name="const")]
    if "lu" in spec:
        cols.append(pd.get_dummies(df["land_use"], prefix="lu", dtype=float))
    if "meth" in spec:
        cols.append(pd.get_dummies(df["sampling"], prefix="s", dtype=float))
        cols.append(pd.get_dummies(df["quant"], prefix="q", dtype=float))
    if "lin" in spec:
        cols.append(df[["log_x1", "log_x2"]])
    return pd.concat(cols, axis=1)


def fit_ri(yv, X, g):
    """Random-intercept ML fit (closed-form GLS, 1-D profile over lambda = tau2/sig2).
    Returns beta (Series), tau2, sig2, llf."""
    X = X.loc[:, (X.std() > 0) | (X.columns == "const")]
    Xn = X.to_numpy(float); yv = np.asarray(yv, float)
    gi = pd.factorize(g)[0]; nj = np.bincount(gi); N = len(yv)
    ybar = np.bincount(gi, yv) / nj
    Xbar = np.vstack([np.bincount(gi, Xn[:, c]) / nj for c in range(Xn.shape[1])]).T

    def prof(loglam, out=False):
        lam = np.exp(loglam)
        th = 1.0 - 1.0 / np.sqrt(1.0 + nj * lam)
        ys = yv - th[gi] * ybar[gi]; Xs = Xn - th[gi][:, None] * Xbar[gi]
        beta, *_ = np.linalg.lstsq(Xs, ys, rcond=None)
        rss = float(np.sum((ys - Xs @ beta) ** 2)); s2 = rss / N
        ll = -0.5 * N * np.log(2 * np.pi * s2) - 0.5 * np.sum(np.log1p(nj * lam)) - 0.5 * N
        return (beta, lam * s2, s2, ll) if out else -ll

    from scipy.optimize import minimize_scalar
    r = minimize_scalar(prof, bounds=(-8, 6), method="bounded")
    beta, t2, s2, ll = prof(r.x, out=True)
    return pd.Series(beta, index=X.columns), float(t2), float(s2), float(ll)


def fit_level(tr, spec, alpha):
    """alpha=None -> no operator; 'learn' -> profile on training studies; float -> fixed."""
    Xtr = design(d.iloc[tr], spec)
    if alpha is None:
        b, t2, s2, _ = fit_ri(y[tr], Xtr, studies[tr]); return b, t2, s2, np.nan
    grid = ALPHAS if alpha == "learn" else [alpha]
    best = None
    for a in grid:
        off = log10_window(a, d["x1_um"].to_numpy()[tr], d["x2_um"].to_numpy()[tr])
        try:
            b, t2, s2, ll = fit_ri(y[tr] - off, Xtr, studies[tr])
        except Exception:
            continue
        if best is None or ll > best[4]:
            best = (b, t2, s2, a, ll)
    return best[:4]


def predict_level(te, spec, beta, alpha):
    Xte = design(d.iloc[te], spec).reindex(columns=beta.index, fill_value=0.0)
    mu = Xte.to_numpy() @ beta.to_numpy()
    if not (alpha is None or (isinstance(alpha, float) and np.isnan(alpha))):
        mu = mu + log10_window(alpha, d["x1_um"].to_numpy()[te], d["x2_um"].to_numpy()[te])
    return mu


SPECS = {
    "M0 global mean": ("", None),
    "M1 window, alpha=1.6 (DURUM CF)": ("", 1.6),
    "M2 window, learned alpha": ("", "learn"),
    "M3 window(learned) + land use": ("lu", "learn"),
    "M4 window(learned) + land use + methods": ("lu+meth", "learn"),
    "M5 linear log x1, log x2 (no physics)": ("lin", None),
    "M6 land use only": ("lu", None),
}
uniq = pd.unique(studies)
cold_rows, fold_par, preds = [], [], {}
for name, (spec, alpha) in SPECS.items():
    mu = np.zeros_like(y)
    for s in uniq:
        te = np.where(studies == s)[0]; tr = np.where(studies != s)[0]
        beta, t2, s2, a = fit_level(tr, spec, alpha)
        mu[te] = predict_level(te, spec, beta, a)
        fold_par.append(dict(model=name, study=s, alpha=a, tau2=t2, sig2=s2))
    preds[name] = mu
    m = metrics(y, mu)
    # study-level skill: can we predict a new study's typical (mean log) concentration?
    sm_ = pd.DataFrame({"y": y, "p": mu, "s": studies}).groupby("s").mean()
    ms = metrics(sm_["y"], sm_["p"])
    cold_rows.append(dict(model=name, **m, study_R2=ms["R2"], study_RMSE=ms["RMSE"]))
    print(f"{name:42s} LOSO R2 {m['R2']:+.3f} RMSE {m['RMSE']:.3f} | study-level R2 {ms['R2']:+.3f} RMSE {ms['RMSE']:.3f}")
cold = pd.DataFrame(cold_rows)
cold.to_csv(RES / "03_level_models_loso.csv", index=False, encoding="utf-8-sig")
fp = pd.DataFrame(fold_par)
fp.to_csv(RES / "03_level_models_fold_parameters.csv", index=False, encoding="utf-8-sig")
print("\nfold-wise learned alpha (M2): median %.2f, range %.2f-%.2f" % tuple(
    fp.loc[fp.model.str.startswith("M2"), "alpha"].agg(["median", "min", "max"])))
print(fp.groupby("model")[["tau2", "sig2"]].median().round(3).to_string())

# ------------------------- few-shot anchored transfer ------------------------------------
KS = [0, 1, 2, 3, 5, 8]
N_REP = 100
PRIORS = {"no prior (anchor mean only)": None, "M0 global mean": "M0 global mean",
          "M1 window, alpha=1.6 (DURUM CF)": "M1 window, alpha=1.6 (DURUM CF)",
          "M2 window, learned alpha": "M2 window, learned alpha"}
par = fp.set_index(["model", "study"])
rows = []
for k in KS:
    for pname, key in PRIORS.items():
        if key is None and k == 0:
            continue
        r2s, rmses, covs, widths = [], [], [], []
        for rep in range(N_REP if k > 0 else 1):
            yy, pp, lo, hi = [], [], [], []
            for s in uniq:
                idx = np.where(studies == s)[0]
                if len(idx) < k + 2:          # need >= 2 records left to score
                    continue
                anc = rng.choice(idx, size=k, replace=False) if k > 0 else np.array([], int)
                rest = np.setdiff1d(idx, anc)
                if key is None:
                    off = y[anc].mean(); mu = np.full(len(rest), off)
                    s2 = par.loc[("M0 global mean", s), "sig2"]; var = s2 * (1 + 1.0 / k)
                else:
                    t2, s2 = par.loc[(key, s), ["tau2", "sig2"]]
                    prior = preds[key]
                    if k == 0:
                        b, vb = 0.0, t2
                    else:
                        w = t2 / (t2 + s2 / k)                    # shrinkage weight
                        b = w * np.mean(y[anc] - prior[anc]); vb = (1 - w) * t2
                    mu = prior[rest] + b; var = vb + s2
                yy.append(y[rest]); pp.append(mu)
                lo.append(mu - 1.645 * np.sqrt(var)); hi.append(mu + 1.645 * np.sqrt(var))
            yy, pp, lo, hi = map(np.concatenate, (yy, pp, lo, hi))
            mm = metrics(yy, pp)
            r2s.append(mm["R2"]); rmses.append(mm["RMSE"])
            covs.append(np.mean((yy >= lo) & (yy <= hi))); widths.append(np.mean(hi - lo))
        rows.append(dict(k=k, prior=pname, n_scored=len(yy), R2=np.mean(r2s), R2_sd=np.std(r2s),
                         RMSE=np.mean(rmses), cover90=np.mean(covs), width90=np.mean(widths)))
few = pd.DataFrame(rows)
few.to_csv(RES / "03_fewshot_summary.csv", index=False, encoding="utf-8-sig")
print("\nFew-shot (mean over %d random anchor draws):" % N_REP)
print(few.pivot(index="prior", columns="k", values="R2").round(3).to_string())
print(few.pivot(index="prior", columns="k", values="RMSE").round(3).to_string())
print(few.pivot(index="prior", columns="k", values="cover90").round(3).to_string())
print(few.pivot(index="prior", columns="k", values="width90").round(2).to_string())

# "how many local samples is the global record worth?"  n0 = sig2 / tau2 (prior effective sample size)
full = []
for name, (spec, alpha) in SPECS.items():
    beta, t2, s2, a = fit_level(np.arange(len(y)), spec, alpha)
    full.append(dict(model=name, alpha=a, tau2=t2, sig2=s2, ICC=t2 / (t2 + s2), prior_ESS=s2 / t2))
full = pd.DataFrame(full)
full.to_csv(RES / "03_level_models_full_fit.csv", index=False, encoding="utf-8-sig")
print("\nFull-data variance components:\n", full.round(3).to_string(index=False))
pd.DataFrame(preds).assign(y=y, study=studies).to_csv(RES / "03_level_models_loso_predictions.csv", index=False,
                                                    encoding="utf-8-sig")
