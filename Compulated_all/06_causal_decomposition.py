# Causal decomposition of the registration gap by g-computation.
# Input: output/analysis.pkl (01_build_data.py); NSODAP 2012, 2019 and 2025 public-use files
# Output: output/06_causal_decomposition.xlsx

import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
rng = np.random.default_rng(2026)
B, NDRAW = 200, 30
COMP = ["bodyint", "doc4", "unfair"]
SETS = {"Bodily integrity": ["bodyint"], "Physician mistrust": ["doc4"], "System distrust": ["unfair"],
        "Physician and system mistrust": ["doc4", "unfair"], "All three concerns": COMP}
STRATA = ["year", "age", "female", "edu"]

d = pd.read_pickle("output/analysis.pkl")
d["unfair"] = 5 - d["fair4"]
bw = d[d.race_nh.isin(["White", "Black"])].copy()
bw["black"] = (bw.race_nh == "Black").astype(float)
base = bw.dropna(subset=["registered", "age", "edu", "female"] + COMP).reset_index(drop=True)


def design(s, black, M):
    X = pd.DataFrame({"const": 1.0, "black": black}, index=s.index)
    for m in COMP:
        X[m] = M[m]
        X["bx_" + m] = black * M[m]
    X = X.join(pd.get_dummies(s.age.astype(int), prefix="a", dtype=float).iloc[:, 1:])
    X = X.join(pd.get_dummies(s.edu.astype(int), prefix="e", dtype=float).iloc[:, 1:])
    X["female"] = s.female.values
    if s.year.nunique() > 1:
        X = X.join(pd.get_dummies(s.year, prefix="y", dtype=float).iloc[:, 1:])
    return X


def draws(s, rows_b, rows_w):
    # For each Black respondent, NDRAW White respondents from the same stratum (probability proportional to weight)
    out = np.empty((len(rows_b), NDRAW), dtype=int)
    key = s[STRATA].astype(str).agg("|".join, axis=1)
    kb, kw = key.values[rows_b], key.values[rows_w]
    wts = s.wt.values[rows_w]
    for k in np.unique(kb):
        ib = np.where(kb == k)[0]
        iw = np.where(kw == k)[0]
        if len(iw) == 0:  # fall back to the same wave
            yr = s.year.values[rows_b][ib[0]]
            iw = np.where(s.year.values[rows_w] == yr)[0]
        p = wts[iw] / wts[iw].sum()
        out[ib] = rows_w[rng.choice(iw, size=(len(ib), NDRAW), p=p)]
    return out


def estimate(s, scale=None):
    s = s.reset_index(drop=True)
    M = {m: s[m].values for m in COMP}
    X = design(s, s.black.values, M)
    fit = sm.GLM(s.registered.values, X, family=sm.families.Binomial(), var_weights=s.wt_norm.values).fit()
    beta = fit.params.copy()
    if scale is not None:  # sensitivity: shrink the bodily integrity coefficients
        beta[["bodyint", "bx_bodyint"]] *= scale
    rb = np.where(s.black.values == 1)[0]
    rw = np.where(s.black.values == 0)[0]
    sb, wb = s.iloc[rb].reset_index(drop=True), s.wt.values[rb]
    idx = draws(s, rb, rw)

    def pred(black, cols):
        p = np.zeros(len(rb))
        for j in range(NDRAW):
            Mj = {m: (s[m].values[idx[:, j]] if m in cols else sb[m].values) for m in COMP}
            Xj = design(sb, np.full(len(rb), black), Mj).reindex(columns=X.columns, fill_value=0.0)
            p += 1 / (1 + np.exp(-Xj.values @ beta.values))
        return np.average(p / NDRAW, weights=wb)

    p_black = pred(1.0, [])
    p_ref = pred(0.0, COMP)
    gap = p_ref - p_black
    res = {"gap_pp": 100 * gap, "black_pp": 100 * p_black, "white_ref_pp": 100 * p_ref}
    for name, cols in SETS.items():
        red = pred(1.0, cols) - p_black
        res[name + " | reduction_pp"] = 100 * red
        res[name + " | share_pct"] = 100 * red / gap
    res["Bodily integrity minus physician and system mistrust | share_pct"] = (
        res["Bodily integrity | share_pct"] - res["Physician and system mistrust | share_pct"])
    return res


def ci(v):
    return [float(np.quantile(v, .025)), float(np.quantile(v, .975))]


def resample(s):
    return pd.concat([g.sample(len(g), replace=True, random_state=int(rng.integers(1e9)))
                      for _, g in s.groupby(["year", "race_nh"])], ignore_index=True)


rows = []
for label, s in [("Pooled", base)] + [(str(y), base[base.year == y]) for y in [2012, 2019, 2025]]:
    est = estimate(s)
    bs = [estimate(resample(s)) for _ in range(B)]
    for k, v in est.items():
        lo, hi = ci([b[k] for b in bs])
        rows.append({"sample": label, "quantity": k, "estimate": round(v, 1), "ci_low": round(lo, 1), "ci_high": round(hi, 1),
                     "n_white": int((s.black == 0).sum()), "n_black": int((s.black == 1).sum())})
    print(label, {k: round(v, 1) for k, v in est.items()})

# Sensitivity: how far the bodily integrity association must be reduced (as if confounded) before its gap reduction
# falls to that of physician and system mistrust together
sens = []
for lam in np.round(np.arange(1.0, -0.01, -0.05), 2):
    e = estimate(base, scale=lam)
    sens.append({"scale_on_bodily_integrity_coefficients": lam,
                 "bodily_integrity_reduction_pp": round(e["Bodily integrity | reduction_pp"], 2),
                 "mistrust_reduction_pp": round(e["Physician and system mistrust | reduction_pp"], 2)})
S = pd.DataFrame(sens)
print(S.to_string(index=False))

# Save
with pd.ExcelWriter("output/06_causal_decomposition.xlsx") as xw:
    pd.DataFrame(rows).to_excel(xw, sheet_name="decomposition", index=False)
    S.to_excel(xw, sheet_name="sensitivity", index=False)
