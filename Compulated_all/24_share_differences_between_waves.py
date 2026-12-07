# Differences in decomposition shares between each pair of waves (Text S3).
# Input: output/analysis.pkl (01_build_data.py); NSODAP 2012, 2019 and 2025 public-use files 
# Output: output/24_share_differences_between_waves.xlsx


import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm


warnings.filterwarnings("ignore")
rng = np.random.default_rng(2026)
B = 500
COMP = ["bodyint", "doc4", "unfair"]
d = pd.read_pickle("output/analysis.pkl")
d["unfair"] = 5 - d["fair4"]
bw = d[d.race_nh.isin(["White", "Black"])].copy()
bw["black"] = (bw.race_nh == "Black").astype(float)
base = bw.dropna(subset=["registered", "age", "edu", "female"] + COMP).reset_index(drop=True)


def covars(s):
    x = pd.concat([pd.get_dummies(s.age.astype(int), prefix="a", drop_first=True, dtype=float),
                   pd.get_dummies(s.edu.astype(int), prefix="e", drop_first=True, dtype=float),
                   s[["female"]]], axis=1)
    if s.year.nunique() > 1:
        x = x.join(pd.get_dummies(s.year, prefix="y", drop_first=True, dtype=float))
    return x


def khb(s):
    s = s.reset_index(drop=True)
    X = sm.add_constant(pd.concat([s[["black"]], covars(s)], axis=1))
    w, y = s.wt_norm.values, s.registered.values
    res, a = {}, {}
    for m in COMP:
        f = sm.WLS(s[m].values, X, weights=w).fit()
        res[m], a[m] = s[m].values - f.fittedvalues, f.params["black"]
    full = sm.GLM(y, X.assign(**{m: s[m].values for m in COMP}), family=sm.families.Binomial(), var_weights=w).fit().params
    red = sm.GLM(y, X.assign(**{m: res[m] for m in COMP}), family=sm.families.Binomial(), var_weights=w).fit().params
    out = {m: a[m] * full[m] / red["black"] for m in COMP}
    out["mistrust_total"] = out["doc4"] + out["unfair"]
    out["explained"] = 1 - full["black"] / red["black"]
    out["total_logit"] = red["black"]
    out["direct_or"] = float(np.exp(full["black"]))
    out["total_or"] = float(np.exp(red["black"]))
    return out


def resample(s):
    return pd.concat([g.sample(len(g), replace=True, random_state=int(rng.integers(1e9)))
                      for _, g in s.groupby(["year", "race_nh"])], ignore_index=True)


def ci(v):
    return [float(np.quantile(v, .025)), float(np.quantile(v, .975))]



boots, est = {}, {}
for y in [2012, 2019, 2025]:
    s = base[base.year == y]
    est[y] = khb(s)
    boots[y] = pd.DataFrame([khb(resample(s)) for _ in range(B)])
rows = []
for a, b in [(2012, 2019), (2012, 2025), (2019, 2025)]:
    row = {"later minus earlier": f"{b} minus {a}"}
    for k, lab in [("bodyint", "bodily integrity"), ("mistrust_total", "physician mistrust and system distrust")]:
        dv = boots[b][k].values - boots[a][k].values
        lo, hi = ci(dv)
        row[lab] = f"{100*(est[b][k]-est[a][k]):.1f} [{100*lo:.1f}, {100*hi:.1f}]"
    dv = (boots[b]["bodyint"].values - boots[b]["mistrust_total"].values) - (boots[a]["bodyint"].values - boots[a]["mistrust_total"].values)
    lo, hi = ci(dv)
    e = (est[b]["bodyint"] - est[b]["mistrust_total"]) - (est[a]["bodyint"] - est[a]["mistrust_total"])
    row["difference between the two shares"] = f"{100*e:.1f} [{100*lo:.1f}, {100*hi:.1f}]"
    rows.append(row)
out = pd.DataFrame(rows)
print(out.to_string(index=False))
out.to_excel("output/24_share_differences_between_waves.xlsx", index=False)
