# Robustness of the decomposition within each wave, and E-values.
# Input: output/analysis.pkl (01_build_data.py); NSODAP 2012, 2019 and 2025 public-use files 
# Output: output/20_robustness_by_wave.xlsx


import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
rng = np.random.default_rng(99)
B = 300
COMP = ["bodyint", "doc4", "unfair"]
BIN = ["b_body", "b_doc", "b_unfair"]
d = pd.read_pickle("output/analysis.pkl")
d["unfair"] = 5 - d["fair4"]
d["b_body"] = ((d.burial4 >= 3).astype(float) + (d.disfig4 >= 3).astype(float)) / 2
d["b_doc"] = (d.doc4 >= 3).astype(float)
d["b_unfair"] = (d.fair4 <= 2).astype(float)
for c in BIN:
    d.loc[d[["burial4", "disfig4", "doc4", "fair4"]].isna().any(axis=1), c] = np.nan
d = d[d.race_nh.isin(["White", "Black"])].dropna(subset=["registered", "age", "edu", "female"] + COMP + BIN)
d["black"] = (d.race_nh == "Black").astype(float)


def covars(s):
    return pd.concat([pd.get_dummies(s.age.astype(int), prefix="a", drop_first=True, dtype=float),
                      pd.get_dummies(s.edu.astype(int), prefix="e", drop_first=True, dtype=float), s[["female"]]], axis=1)


def khb(s, comp, weighted=True):
    X = sm.add_constant(pd.concat([s[["black"]], covars(s)], axis=1))
    w = s.wt_norm.values if weighted else np.ones(len(s))
    y = s.registered.values
    res, a = {}, {}
    for m in comp:
        f = sm.WLS(s[m].values, X, weights=w).fit()
        res[m], a[m] = s[m].values - f.fittedvalues, f.params["black"]
    full = sm.GLM(y, X.assign(**{m: s[m].values for m in comp}), family=sm.families.Binomial(), var_weights=w).fit().params
    red = sm.GLM(y, X.assign(**res), family=sm.families.Binomial(), var_weights=w).fit().params
    sh = [100 * a[m] * full[m] / red["black"] for m in comp]
    return {"body": sh[0], "mistrust": sh[1] + sh[2], "diff": sh[0] - sh[1] - sh[2]}


def oaxaca(s):
    Xc = pd.concat([s[COMP], covars(s)], axis=1)
    beta = sm.WLS(s.registered, sm.add_constant(pd.concat([Xc, s[["black"]]], axis=1)), weights=s.wt_norm).fit().params
    w, b = s.wt_norm, s.black == 1
    gap = np.average(s.registered[b], weights=w[b]) - np.average(s.registered[~b], weights=w[~b])
    sh = [100 * (np.average(s.loc[b, m], weights=w[b]) - np.average(s.loc[~b, m], weights=w[~b])) * beta[m] / gap for m in COMP]
    return {"body": sh[0], "mistrust": sh[1] + sh[2], "diff": sh[0] - sh[1] - sh[2]}


def evalue(o):
    o = 1 / o if o < 1 else o
    rr = np.sqrt(o)
    return float(rr + np.sqrt(rr * (rr - 1)))


SPEC = {"Main (weighted, 1-4 items)": lambda s: khb(s, COMP), "Linear Oaxaca-Blinder": oaxaca,
        "Unweighted": lambda s: khb(s, COMP, False), "Agree/disagree items": lambda s: khb(s, BIN)}
OUT, EV = [], []
for y in [2012, 2019, 2025]:
    s = d[d.year == y].reset_index(drop=True)
    strata = [np.where(s.black == k)[0] for k in (0, 1)]
    idx = [np.concatenate([rng.choice(ix, len(ix)) for ix in strata]) for _ in range(B)]
    for lab, fn in SPEC.items():
        e = fn(s)
        bs = pd.DataFrame([fn(s.iloc[i].reset_index(drop=True)) for i in idx])
        OUT.append({"wave": y, "n": len(s), "specification": lab,
                    **{k: f"{e[k]:.1f} [{bs[k].quantile(.025):.1f}, {bs[k].quantile(.975):.1f}]" for k in e}})
        print(OUT[-1], flush=True)
    z = s.copy()
    for m in COMP:
        mu = np.average(z[m], weights=z.wt); z[m] = (z[m] - mu) / np.sqrt(np.average((z[m] - mu) ** 2, weights=z.wt))
    f = sm.GLM(z.registered, sm.add_constant(pd.concat([z[["black"] + COMP], covars(z)], axis=1)),
               family=sm.families.Binomial(), var_weights=z.wt_norm).fit(cov_type="HC1")
    o, hi = float(np.exp(f.params["bodyint"])), float(np.exp(f.conf_int().loc["bodyint", 1]))
    edu = max(np.sqrt(np.exp(abs(f.params[c]))) for c in f.params.index if c.startswith("e_"))
    EV.append({"wave": y, "odds ratio per SD": round(o, 2), "E-value": round(evalue(o), 2),
               "E-value, confidence limit": round(evalue(hi), 2), "largest education risk ratio": round(float(edu), 2)})
    print(EV[-1], flush=True)
with pd.ExcelWriter("output/20_robustness_by_wave.xlsx") as xw:
    pd.DataFrame(OUT).to_excel(xw, sheet_name="shares", index=False)
    pd.DataFrame(EV).to_excel(xw, sheet_name="evalue", index=False)
