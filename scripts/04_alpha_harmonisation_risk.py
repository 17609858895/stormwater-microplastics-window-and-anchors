# -*- coding: utf-8 -*-
"""Step 4. Stormwater size-spectrum exponent (alpha) learned from cross-study detection windows,
what its uncertainty does to harmonised concentrations, and to threshold exceedance.

alpha estimators (main set, 26 studies):
  (a) profile maximum likelihood of the random-intercept window model (+ profile CI)
  (b) study-level cluster bootstrap of (a)
  (c) leave-one-study-out jackknife (influence)
  (d) study-grouped double machine learning: slope of log C on log x1 after partialling out site covariates
"""
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import GroupKFold
from common import load, log10_window, RES

warnings.filterwarnings("ignore")
rng = np.random.default_rng(7)
d = load()
y = d["log10_y"].to_numpy(); x1 = d["x1_um"].to_numpy(); x2 = d["x2_um"].to_numpy()
st = d["study"].to_numpy()
ALPHAS = np.round(np.arange(1.02, 3.80, 0.02), 2)


def ri_ll(yv, g):
    """Profile log-likelihood of an intercept-only random-intercept model; returns (ll, mu, tau2, sig2)."""
    gi = pd.factorize(g)[0]; nj = np.bincount(gi); N = len(yv); ybar = np.bincount(gi, yv) / nj

    def prof(loglam, out=False):
        lam = np.exp(loglam); th = 1 - 1 / np.sqrt(1 + nj * lam)
        ys = yv - th[gi] * ybar[gi]; xs = 1 - th[gi]
        mu = (xs @ ys) / (xs @ xs); s2 = np.sum((ys - mu * xs) ** 2) / N
        ll = -0.5 * N * np.log(2 * np.pi * s2) - 0.5 * np.sum(np.log1p(nj * lam)) - 0.5 * N
        return (ll, mu, lam * s2, s2) if out else -ll
    r = minimize_scalar(prof, bounds=(-8, 6), method="bounded")
    return prof(r.x, out=True)


def alpha_profile(idx, grid=ALPHAS):
    ll = np.array([ri_ll(y[idx] - log10_window(a, x1[idx], x2[idx]), st[idx])[0] for a in grid])
    return grid[ll.argmax()], ll


# (a) profile ML
a_hat, ll = alpha_profile(np.arange(len(y)))
ci = ALPHAS[ll >= ll.max() - 1.92]
prof = pd.DataFrame({"alpha": ALPHAS, "loglik": ll})
tau = [ri_ll(y - log10_window(a, x1, x2), st)[2] for a in ALPHAS]
prof["tau2_between"] = tau
prof.to_csv(RES / "04_alpha_profile.csv", index=False)
t0 = ri_ll(y, st)
t16 = ri_ll(y - log10_window(1.6, x1, x2), st); th = ri_ll(y - log10_window(a_hat, x1, x2), st)
print(f"(a) profile ML alpha = {a_hat:.2f}  (95% profile CI {ci.min():.2f}-{ci.max():.2f})")
print(f"    between-study variance: raw {t0[2]:.3f} | alpha=1.6 {t16[2]:.3f} (-{100*(1-t16[2]/t0[2]):.0f}%) | "
      f"alpha={a_hat:.2f} {th[2]:.3f} (-{100*(1-th[2]/t0[2]):.0f}%) | within {t0[3]:.3f}")
print(f"    likelihood-ratio test alpha=1.6 vs MLE: 2*dLL = {2*(ll.max()-ll[np.argmin(abs(ALPHAS-1.6))]):.2f} (chi2_1 crit 3.84)")

# (b) cluster bootstrap over studies
uniq = pd.unique(st); B = 1000; boots = []
coarse = np.round(np.arange(1.05, 3.80, 0.05), 2)
members = {s: np.where(st == s)[0] for s in uniq}
for b in range(B):
    pick = rng.choice(uniq, size=len(uniq), replace=True)
    idx = np.concatenate([members[s] for s in pick])
    g = np.concatenate([np.full(len(members[s]), i) for i, s in enumerate(pick)])
    llb = [ri_ll(y[idx] - log10_window(a, x1[idx], x2[idx]), g)[0] for a in coarse]
    boots.append(coarse[int(np.argmax(llb))])
boots = np.array(boots)
pd.DataFrame({"alpha_boot": boots}).to_csv(RES / "04_alpha_bootstrap.csv", index=False)
print(f"(b) study bootstrap: median {np.median(boots):.2f}, 95% {np.percentile(boots,2.5):.2f}-{np.percentile(boots,97.5):.2f}, "
      f"P(alpha>1.6) = {np.mean(boots>1.6):.3f}, share at grid edge = {np.mean((boots<=1.05)|(boots>=3.75)):.3f}")

# (c) jackknife
jk = []
for s in uniq:
    a, _ = alpha_profile(np.where(st != s)[0], coarse); jk.append((s, a, (st == s).sum()))
jk = pd.DataFrame(jk, columns=["left_out", "alpha", "n"]).sort_values("alpha")
jk.to_csv(RES / "04_alpha_jackknife.csv", index=False, encoding="utf-8-sig")
print(f"(c) leave-one-study-out: {jk.alpha.min():.2f}-{jk.alpha.max():.2f}; most influential: "
      f"{jk.iloc[0].left_out} -> {jk.iloc[0].alpha:.2f}, {jk.iloc[-1].left_out} -> {jk.iloc[-1].alpha:.2f}")

# (d) study-grouped DML (x2 >= 1000 um so that the slope ~ 1 - alpha)
m = d["x2_um"] >= 1000
Z = pd.get_dummies(d.loc[m, ["land_use", "continent", "sampling"]], dtype=float)
Z["abs_lat"] = d.loc[m, "abs_lat"]; Z["year"] = d.loc[m, "sample_year"].fillna(d["sample_year"].median())
Yd = y[m]; Td = np.log10(x1[m]); gd = st[m]
thetas = []
for rep in range(20):
    ry, rt = np.zeros_like(Yd), np.zeros_like(Td)
    perm = rng.permutation(pd.unique(gd)); gmap = {s: i % 5 for i, s in enumerate(perm)}
    folds = np.array([gmap[s] for s in gd])
    for f in range(5):
        tr, te = folds != f, folds == f
        ry[te] = Yd[te] - RandomForestRegressor(200, min_samples_leaf=5, random_state=rep, n_jobs=2).fit(Z[tr], Yd[tr]).predict(Z[te])
        rt[te] = Td[te] - RandomForestRegressor(200, min_samples_leaf=5, random_state=rep, n_jobs=2).fit(Z[tr], Td[tr]).predict(Z[te])
    theta = (rt @ ry) / (rt @ rt)
    # cluster-robust (study) standard error
    e = ry - theta * rt
    sc = pd.Series(rt * e).groupby(gd).sum().to_numpy()
    se = np.sqrt(np.sum(sc ** 2)) / (rt @ rt)
    thetas.append((theta, se))
thetas = np.array(thetas)
th_m = np.median(thetas[:, 0]); se_m = np.sqrt(np.median(thetas[:, 1] ** 2 + (thetas[:, 0] - th_m) ** 2))
print(f"(d) grouped DML slope = {th_m:.2f} +/- {se_m:.2f} (cluster SE)  -> alpha = {1-th_m:.2f} "
      f"(95% {1-th_m-1.96*se_m:.2f}-{1-th_m+1.96*se_m:.2f}); n = {m.sum()}, studies = {len(pd.unique(gd))}")

# sensitivity sets
for nm, mask in {"drop x2<=100 um windows": d["x2_um"] > 100, "drop censored/interval labels": d["label_type"] == "point",
                 "drop copied study means": ~d["audit_flag"].str.contains("copied", na=False)}.items():
    a, l2 = alpha_profile(np.where(mask)[0]); c2 = ALPHAS[l2 >= l2.max() - 1.92]
    print(f"    sensitivity [{nm}]: alpha = {a:.2f} ({c2.min():.2f}-{c2.max():.2f}), n = {mask.sum()}")

# ---------------- what alpha uncertainty does to harmonised concentrations ----------------
draws = boots[(boots > 1.05) & (boots < 3.75)]


def harm_sd(r1, r2=5000.0):
    """SD (log10) of the harmonisation factor induced by alpha draws, per record."""
    f = np.array([log10_window(a, r1, r2) - log10_window(a, x1, x2) for a in draws])   # draws x records
    return f.std(axis=0)


refs = np.array([1, 2, 5, 10, 20, 25, 37, 50, 80, 100, 125, 200, 300, 500], float)
w_study = 1.0 / pd.Series(st).map(pd.Series(st).value_counts()).to_numpy()     # each study weighs 1
rows = []
for r1 in refs:
    sd = harm_sd(r1)
    rows.append(dict(ref_lower_um=r1, mean_sd_log10=np.average(sd, weights=w_study), max_sd_log10=sd.max(),
                     median_fold_95=10 ** (2 * 1.96 * np.median(sd))))
ref = pd.DataFrame(rows); ref.to_csv(RES / "04_reference_window_uncertainty.csv", index=False)
print("\nalpha-induced uncertainty of harmonised concentration vs reference lower bound (upper = 5000 um):")
print(ref.round(3).to_string(index=False))
sd1 = harm_sd(1.0)
rec = pd.DataFrame({"study": st, "x1_um": x1, "sd_log10_ref1": sd1,
                    "cf_alpha1.6": 10 ** (-log10_window(1.6, x1, x2)), "cf_alpha_hat": 10 ** (-log10_window(a_hat, x1, x2))})
rec.to_csv(RES / "04_record_harmonisation_uncertainty.csv", index=False, encoding="utf-8-sig")
print("CF ratio (alpha_hat / 1.6): median %.1f, range %.1f-%.1f" % tuple(
    (rec["cf_alpha_hat"] / rec["cf_alpha1.6"]).agg(["median", "min", "max"])))

# ---------------- threshold exceedance of the 1-5000 um harmonised concentration ----------
# Thresholds 1 and 4 of each mechanism, aligned by the source to 1-5000 um particles (checked 2026-11-30).
# Corrected values: Mehinto et al., Microplast. Nanoplast. 5:41 (2025); "(2022)" rows: original article 2:17.
# scripts/09_source_verification.py recomputes this table from the saved bootstrap draws.
THR = {"food dilution T1": 0.2, "food dilution T4": 23.0, "tissue translocation T1": 83.0,
       "tissue translocation T4": 2340.0, "food dilution T1 (2022)": 0.3, "food dilution T4 (2022)": 34.0,
       "tissue translocation T1 (2022)": 60.0, "tissue translocation T4 (2022)": 4110.0}
rows = []
for nm, thr in THR.items():
    def exc(a):
        h = y - log10_window(a, x1, x2)
        return np.average(h > np.log10(thr), weights=w_study)
    e_b = np.array([exc(a) for a in draws])
    rows.append(dict(threshold=nm, particles_per_L=thr, exceed_raw=np.average(y > np.log10(thr), weights=w_study),
                     exceed_alpha16=exc(1.6), exceed_alpha_hat=exc(a_hat),
                     lo95=np.percentile(e_b, 2.5), hi95=np.percentile(e_b, 97.5)))
ex = pd.DataFrame(rows); ex.to_csv(RES / "04_threshold_exceedance.csv", index=False)
print("\nstudy-weighted share of records above threshold:\n", ex.round(3).to_string(index=False))
h16 = y - log10_window(1.6, x1, x2); hh = y - log10_window(a_hat, x1, x2)
print("harmonised (1-5000 um) median: alpha=1.6 -> %.0f /L ; alpha_hat -> %.0f /L ; raw -> %.1f /L" % (
    10 ** np.median(h16), 10 ** np.median(hh), 10 ** np.median(y)))
