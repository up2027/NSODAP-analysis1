# Opt-out intention among non-registrants by bodily integrity concern and race.
# Input: output/analysis.pkl (01_build_data.py); NSODAP 2012, 2019 and 2025 public-use files 
# Output: output/11_optout_by_concern.xlsx

import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
d = pd.read_pickle("output/analysis.pkl")
bw = d[d.race_nh.isin(["White", "Black"]) & (d.registered == 0) & d.optout.notna() & d.bodyint.notna() & d.doc4.notna()].copy()
bw["black"] = (bw.race_nh == "Black").astype(float)
bw["high"] = (bw.bodyint >= 2.5).astype(float)


def wp(t):
    w = t.wt_norm
    p = np.average(t.optout, weights=w)
    ne = w.sum() ** 2 / (w ** 2).sum()
    return p, np.sqrt(p * (1 - p) / ne), len(t)


rows = []
for lvl, nm in [(0, "Low"), (1, "High")]:
    s = bw[bw.high == lvl]
    pw, sw, nw = wp(s[s.black == 0])
    pb, sb, nb = wp(s[s.black == 1])
    dd, se = pb - pw, np.sqrt(sw ** 2 + sb ** 2)
    rows.append({"concern": nm, "White %": 100 * pw, "n White": nw, "Black %": 100 * pb, "n Black": nb,
                 "Black - White (points)": 100 * dd, "CI low": 100 * (dd - 1.96 * se), "CI high": 100 * (dd + 1.96 * se),
                 "p": float(2 * (1 - __import__("scipy").stats.norm.cdf(abs(dd / se))))})


def covars(s):
    return pd.concat([pd.get_dummies(s.age.astype(int), prefix="a", drop_first=True, dtype=float),
                      pd.get_dummies(s.edu.astype(int), prefix="e", drop_first=True, dtype=float),
                      s[["female"]], pd.get_dummies(s.year, prefix="y", drop_first=True, dtype=float)], axis=1)


s = bw.dropna(subset=["age", "edu", "female"]).reset_index(drop=True)
models = []
for label, extra in [("race x high concern", ["high", "black_high"]), ("race x continuous concern", ["bodyint", "black_body"])]:
    s["black_high"], s["black_body"] = s.black * s.high, s.black * s.bodyint
    X = sm.add_constant(pd.concat([s[["black"] + extra], covars(s)], axis=1))
    f = sm.GLM(s.optout, X, family=sm.families.Binomial(), var_weights=s.wt_norm).fit(cov_type="HC1")
    for k in ["black"] + extra:
        models.append({"model": label, "term": k, "odds ratio": float(np.exp(f.params[k])),
                       "CI low": float(np.exp(f.conf_int().loc[k, 0])), "CI high": float(np.exp(f.conf_int().loc[k, 1])),
                       "p": float(f.pvalues[k]), "n": len(s)})

print(pd.DataFrame(rows).round(3).to_string())
print(pd.DataFrame(models).round(3).to_string())
with pd.ExcelWriter("output/11_optout_by_concern.xlsx") as xw:
    pd.DataFrame(rows).to_excel(xw, sheet_name="by_level", index=False)
    pd.DataFrame(models).to_excel(xw, sheet_name="interaction", index=False)
