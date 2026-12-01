# -*- coding: utf-8 -*-
"""Step 6. (1) label-type-aware hierarchical window likelihood, (2) information ceilings,
(3) design curves: what kind of new data would pin down the size-spectrum exponent.

(1) One likelihood for point, interval, below-detection and copied-study-mean labels:
      log10 C_ij = mu + log10 W(alpha; x1_j, x2_j) + b_j + e_ij ,  b_j ~ N(0, tau2), e_ij ~ N(0, sig2)
    b_j is integrated out by Gauss-Hermite quadrature, so censored / interval records enter exactly.
(2) Ceilings follow from the variance components alone (no learner involved).
(3) Design curves are MODEL-BASED calculations (Fisher information under the fitted model), not observations.
"""
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, spearmanr
from common import load, log10_window, RES

warnings.filterwarnings("ignore")
rng = np.random.default_rng(11)
d = load()
st_all = d["study"].to_numpy()

# ------------------------------------------------------------------ (1) unified likelihood
rec = d[["study", "x1_um", "x2_um", "label_type", "y_lo", "y_hi", "log10_y", "audit_flag"]].copy()
rec["nrep"] = 1.0
copied = rec["audit_flag"].fillna("").str.contains("copied")
keep = ~copied | ~rec.duplicated(subset=["study"]) & copied          # one row per copied-mean study
nrep = rec[copied].groupby("study").size()
rec = rec[keep].reset_index(drop=True)
rec.loc[rec["audit_flag"].fillna("").str.contains("copied"), "nrep"] = rec["study"].map(nrep)
typ = rec["label_type"].to_numpy()
yv = rec["log10_y"].to_numpy()
lo = np.log10(np.clip(rec["y_lo"].to_numpy(float), 1e-300, None)); hi = np.log10(rec["y_hi"].to_numpy(float))
x1 = rec["x1_um"].to_numpy(); x2 = rec["x2_um"].to_numpy(); nr = rec["nrep"].to_numpy()
gid = pd.factorize(rec["study"])[0]; J = gid.max() + 1
gh_t, gh_w = np.polynomial.hermite.hermgauss(40)


def nll(theta, idx=None, g=None, alpha_fixed=None):
    if alpha_fixed is None:
        mu, alpha, lt, ls = theta
    else:
        (mu, lt, ls), alpha = theta, alpha_fixed
    if not (1.01 < alpha < 4.0):
        return 1e10
    tau, sig = np.exp(lt), np.exp(ls)
    ii = np.arange(len(yv)) if idx is None else idx
    gg = gid if g is None else g
    m0 = mu + log10_window(alpha, x1[ii], x2[ii])
    b = np.sqrt(2.0) * tau * gh_t                                   # quadrature nodes
    m = m0[:, None] + b[None, :]
    s = (sig / np.sqrt(nr[ii]))[:, None]
    t = typ[ii]
    ll = np.empty_like(m)
    p = t == "point"; ll[p] = norm.logpdf(yv[ii][p][:, None], m[p], s[p])
    c = t == "left_censored"; ll[c] = norm.logcdf((hi[ii][c][:, None] - m[c]) / s[c])
    v = t == "interval"
    ll[v] = np.log(np.clip(norm.cdf((hi[ii][v][:, None] - m[v]) / s[v]) - norm.cdf((lo[ii][v][:, None] - m[v]) / s[v]), 1e-300, None))
    nj = gg.max() + 1
    S = np.zeros((nj, len(gh_t)))
    np.add.at(S, gg, ll)
    mx = S.max(axis=1, keepdims=True)
    lj = mx[:, 0] + np.log(np.sum(np.exp(S - mx) * gh_w[None, :], axis=1) / np.sqrt(np.pi))
    return -float(np.sum(lj))


def fit(idx=None, g=None, start=(1.5, 2.0, 0.0, -0.4)):
    best = None
    for a0 in (1.6, 2.1, 2.6):
        r = minimize(nll, (start[0], a0, start[2], start[3]), args=(idx, g), method="Nelder-Mead",
                     options=dict(xatol=1e-3, fatol=1e-4, maxiter=1500))
        if best is None or r.fun < best.fun:
            best = r
    return best


r = fit()
mu_h, a_h, tau_h, sig_h = r.x[0], r.x[1], np.exp(r.x[2]), np.exp(r.x[3])
grid = np.round(np.arange(1.05, 3.55, 0.05), 2)
pl = []
for a in grid:
    rr = minimize(nll, (r.x[0], r.x[2], r.x[3]), args=(None, None, a), method="Nelder-Mead",
                  options=dict(xatol=1e-3, fatol=1e-4, maxiter=800))
    pl.append(-rr.fun)
pl = np.array(pl); ci = grid[pl >= -r.fun - 1.92]
pd.DataFrame({"alpha": grid, "loglik": pl}).to_csv(RES / "06_unified_alpha_profile.csv", index=False)
print(f"(1) unified likelihood ({len(rec)} labels, {J} studies): alpha = {a_h:.2f} (95% profile {ci.min():.2f}-{ci.max():.2f}), "
      f"tau2 = {tau_h**2:.3f}, sig2 = {sig_h**2:.3f}")
print(f"    LR test of alpha = 1.6: 2*dLL = {2*(-r.fun - pl[np.argmin(abs(grid-1.6))]):.2f}; of alpha = 2.64: {2*(-r.fun - pl[np.argmin(abs(grid-2.65))]):.2f}")
boots = []
members = [np.where(gid == j)[0] for j in range(J)]
for b in range(300):
    pick = rng.integers(0, J, J)
    idx = np.concatenate([members[j] for j in pick]); g = np.concatenate([np.full(len(members[j]), i) for i, j in enumerate(pick)])
    rb = minimize(nll, r.x, args=(idx, g), method="Nelder-Mead", options=dict(xatol=2e-3, fatol=1e-3, maxiter=600))
    boots.append(rb.x[1])
boots = np.array(boots)
pd.DataFrame({"alpha_boot": boots}).to_csv(RES / "06_unified_alpha_bootstrap.csv", index=False)
print(f"    study bootstrap (300): median {np.median(boots):.2f}, 95% {np.percentile(boots,2.5):.2f}-{np.percentile(boots,97.5):.2f}, SE {boots.std():.2f}")

# ------------------------------------------------------------------ (2) information ceilings
y = d["log10_y"].to_numpy(); n_j = pd.Series(st_all).value_counts()
V = y.var(ddof=1)
t0, s2 = 1.454, 0.410            # raw random-intercept fit (results/03_level_models_full_fit.csv, M0)
tw = 1.038                       # between-study variance left after the window operator (learned alpha)
full = pd.read_csv(RES / "03_level_models_full_fit.csv").set_index("model")
t0, s2 = full.loc["M0 global mean", ["tau2", "sig2"]]; tw = full.loc["M2 window, learned alpha", "tau2"]
nrec = pd.Series(st_all).map(n_j).to_numpy()


def mse_known_neighbours(k, t2):               # expected squared error when k same-study records are known
    k = np.asarray(k, float)
    return s2 + t2 * s2 / (k * t2 + s2)


ceil = {
    "random record split (study seen in training)": 1 - np.mean(mse_known_neighbours(np.maximum(nrec - 1, 0) * 0.9, t0)) / V,
    "cold start, no protocol information": 0.0,
    "cold start, window physics known exactly": 1 - (tw + s2) / (t0 + s2),
    "anchored, k = 1": 1 - mse_known_neighbours(1, tw) / (t0 + s2),
    "anchored, k = 2": 1 - mse_known_neighbours(2, tw) / (t0 + s2),
    "anchored, k = 3": 1 - mse_known_neighbours(3, tw) / (t0 + s2),
    "anchored, k -> infinity": 1 - s2 / (t0 + s2),
}
obs = {"random record split (study seen in training)": 0.677, "cold start, no protocol information": -0.064,
       "cold start, window physics known exactly": 0.178, "anchored, k = 1": 0.493, "anchored, k = 2": 0.529,
       "anchored, k = 3": 0.469}
ce = pd.DataFrame({"ceiling_R2": ceil, "best_observed_R2": pd.Series(obs)})
ce.to_csv(RES / "06_information_ceilings.csv", encoding="utf-8-sig")
print("\n(2) information ceilings implied by variance components vs best observed:\n", ce.round(3).to_string())

# ------------------------------------------------------------------ (3) design curves for alpha
a0 = float(pd.read_csv(RES / "04_alpha_profile.csv").sort_values("loglik").iloc[-1]["alpha"])


def dg(xa, xb, a=a0, h=1e-3):                  # d log10 W / d alpha
    return (log10_window(a + h, xa, xb) - log10_window(a - h, xa, xb)) / (2 * h)


S = d.groupby("study").agg(x1=("x1_um", "first"), x2=("x2_um", "first"), n=("ID", "size"))
gprime = dg(S["x1"].to_numpy(), S["x2"].to_numpy()); w = 1.0 / (tw + s2 / S["n"].to_numpy())


def se_alpha(gp, ww):
    gb = np.sum(ww * gp) / np.sum(ww)
    return 1.0 / np.sqrt(np.sum(ww * (gp - gb) ** 2))


se_now = se_alpha(gprime, w)
print(f"\n(3) Fisher-information SE(alpha) for the present record: {se_now:.2f}  (profile-CI half-width/1.96 = {(2.72-1.36)/2/1.96:.2f})")
N_NEW, MAXJ = 6, 300
w_new = 1.0 / (tw + s2 / N_NEW)
cand = np.array([1, 2, 5, 10, 25, 50, 100, 200, 300, 500], float)
curves = {}
quo = np.zeros((300, MAXJ + 1))
emp = np.column_stack([S["x1"].to_numpy(), S["x2"].to_numpy()])
for rep in range(300):
    gp, ww = list(gprime), list(w); quo[rep, 0] = se_now
    pick = emp[rng.integers(0, len(emp), MAXJ)]
    for j in range(MAXJ):
        gp.append(dg(pick[j, 0], pick[j, 1])); ww.append(w_new)
        quo[rep, j + 1] = se_alpha(np.array(gp), np.array(ww))
curves["status quo (median)"] = np.median(quo, axis=0)
curves["status quo (2.5%)"] = np.percentile(quo, 2.5, axis=0); curves["status quo (97.5%)"] = np.percentile(quo, 97.5, axis=0)
for nm, rule in {"all new studies count down to 1 um": lambda gp, ww: 1.0, "greedy window choice": None}.items():
    gp, ww, out, chosen = list(gprime), list(w), [se_now], []
    for j in range(MAXJ):
        if rule is None:
            trial = [se_alpha(np.array(gp + [dg(c, 5000.0)]), np.array(ww + [w_new])) for c in cand]
            c = cand[int(np.argmin(trial))]
        else:
            c = rule(gp, ww)
        chosen.append(c); gp.append(dg(c, 5000.0)); ww.append(w_new); out.append(se_alpha(np.array(gp), np.array(ww)))
    curves[nm] = np.array(out)
    if rule is None:
        print("    greedy picks (first 12 lower cut-offs, um):", chosen[:12])
cv = pd.DataFrame(curves); cv.insert(0, "added_studies", np.arange(MAXJ + 1))
cv.to_csv(RES / "06_design_curves_alpha.csv", index=False)


def need(col, target):
    hit = np.where(cv[col].to_numpy() <= target)[0]
    return int(hit[0]) if len(hit) else f">{MAXJ}"


for target in (0.20, 0.10):
    print(f"    new studies needed for SE(alpha) <= {target:.2f}: status quo {need('status quo (median)', target)}, "
          f"all at 1 um {need('all new studies count down to 1 um', target)}, greedy {need('greedy window choice', target)}")

# size-fraction reporting by the EXISTING studies: counts split at the geometric midpoint of each window
N_COUNT, PHI = 154.0, 5.0                         # median counted particles in DURUM; assumed overdispersion


def frac_low(a, xa, xb):
    c = np.sqrt(xa * xb); e = 1 - a
    return (c ** e - xa ** e) / (xb ** e - xa ** e)


xa, xb = S["x1"].to_numpy(), S["x2"].to_numpy()
p = frac_low(a0, xa, xb); dp = (frac_low(a0 + 1e-3, xa, xb) - frac_low(a0 - 1e-3, xa, xb)) / 2e-3
se_j = 1.0 / np.sqrt(N_COUNT / PHI * dp ** 2 / (p * (1 - p)))
rows = []
for sd_a in (0.0, 0.3, 0.6):
    rows.append(dict(between_study_sd_alpha=sd_a, se_mean_alpha=1 / np.sqrt(np.sum(1 / (sd_a ** 2 + se_j ** 2))),
                     median_se_own_alpha=np.median(se_j)))
sf = pd.DataFrame(rows); sf.to_csv(RES / "06_size_fraction_reporting.csv", index=False)
print("    if the existing 26 studies reported two size fractions (N = 154 particles, overdispersion 5):")
print(sf.round(3).to_string(index=False))
fold_now = 10 ** (2 * 1.96 * se_now * np.median(np.abs(np.log10(xa))))
fold_sf = 10 ** (2 * 1.96 * np.median(se_j) * np.median(np.abs(np.log10(xa))))
print(f"    1-um harmonisation fold-uncertainty (median study, delta method): now ~{fold_now:.0f}x -> with own size fractions ~{fold_sf:.1f}x")

# ------------------------------------------------------------------ window-distance test
lp = pd.read_csv(RES / "03_level_models_loso_predictions.csv")
col = "M1 window, alpha=1.6 (DURUM CF)"
sm = lp.assign(err=lp[col] - lp["y"]).groupby("study")["err"].mean().abs()
dist = (np.log10(S["x1"]) - np.log10(S["x1"]).mean()).abs().reindex(sm.index)
rho, pv = spearmanr(dist, sm)
pd.DataFrame({"abs_study_error": sm, "log10_window_distance": dist}).to_csv(RES / "06_window_distance_test.csv", encoding="utf-8-sig")
print(f"\nwindow-distance test: Spearman rho(|study error|, |log10 x1 - centre|) = {rho:.2f} (p = {pv:.3f}, {len(sm)} studies)")

# ------------------------------------------------------------------ exceedance by land use
bt = pd.read_csv(RES / "04_alpha_bootstrap.csv")["alpha_boot"].to_numpy(); bt = bt[(bt > 1.05) & (bt < 3.75)]
THR = 83.0          # tissue-translocation Threshold 1, corrected value (Mehinto et al. 2025 correction; checked 2026-11-30)
rows = []
for lu, g in d.groupby("land_use"):
    yy, a1, a2 = g["log10_y"].to_numpy(), g["x1_um"].to_numpy(), g["x2_um"].to_numpy()
    f = lambda a: np.mean(yy - log10_window(a, a1, a2) > np.log10(THR))
    eb = [f(a) for a in bt]
    rows.append(dict(land_use=lu, n=len(g), studies=g["study"].nunique(), exceed_alpha16=f(1.6), exceed_alpha_hat=f(a0),
                     lo95=np.percentile(eb, 2.5), hi95=np.percentile(eb, 97.5)))
lu = pd.DataFrame(rows).sort_values("exceed_alpha_hat", ascending=False)
lu.to_csv(RES / "06_exceedance_by_land_use.csv", index=False, encoding="utf-8-sig")
print("\nshare of records above 83 particles/L (1-5000 um) by land use:\n", lu.round(2).to_string(index=False))
