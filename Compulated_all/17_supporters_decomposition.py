# Decomposition among respondents who support donation, by wave and pooled.
# Input: output/analysis.pkl (01_build_data.py); NSODAP 2012, 2019 and 2025 public-use files 
# Output: output/17_supporters_decomposition.xlsx

import numpy as np, pandas as pd, statsmodels.api as sm, warnings
warnings.filterwarnings("ignore")
d = pd.read_pickle("output/analysis.pkl")
d = d[d.race_nh.isin(["White", "Black"])].assign(unfair=lambda x: 5 - x.fair4, black=lambda x: (x.race_nh == "Black").astype(float))
CON = ["bodyint", "doc4", "unfair"]
B = 500


def design(s):
    X = pd.concat([s[["black", "female"]], pd.get_dummies(s.age.astype(int), prefix="a", drop_first=True, dtype=float),
                   pd.get_dummies(s.edu.astype(int), prefix="e", drop_first=True, dtype=float)], axis=1)
    if s.year.nunique() > 1:
        X = pd.concat([X, pd.get_dummies(s.year, prefix="y", drop_first=True, dtype=float)], axis=1)
    return sm.add_constant(X)


def khb(s):
    X = design(s); w, y = s.wt_norm.values, s.registered.values; res, a = {}, {}
    for m in CON:
        f = sm.WLS(s[m].values, X, weights=w).fit(); res[m], a[m] = s[m].values - f.fittedvalues, f.params["black"]
    full = sm.GLM(y, X.assign(**{m: s[m].values for m in CON}), family=sm.families.Binomial(), var_weights=w).fit().params
    red = sm.GLM(y, X.assign(**res), family=sm.families.Binomial(), var_weights=w).fit().params
    out = {m: 100 * a[m] * full[m] / red["black"] for m in CON}
    out["mistrust"] = out["doc4"] + out["unfair"]
    out["all three"] = 100 * (1 - full["black"] / red["black"])
    out["body minus mistrust"] = out["bodyint"] - out["mistrust"]
    out["total OR"] = float(np.exp(red["black"]))
    return out


rng = np.random.default_rng(2026)
OUT = []
for grp in ["supporters"]:
    for lab, yrs in {"2012": [2012], "2019": [2019], "2025": [2025], "Pooled": [2012, 2019, 2025]}.items():
        g = d[d.year.isin(yrs)].dropna(subset=["registered", "supporter", "age", "edu", "female"] + CON)
        if grp == "supporters":
            g = g[g.supporter == 1]
        g = g.reset_index(drop=True)
        strata = [np.where((g.year == y) & (g.black == b))[0] for y in yrs for b in (0, 1)]
        est = khb(g)
        bs = pd.DataFrame([khb(g.iloc[np.concatenate([rng.choice(ix, len(ix)) for ix in strata])].reset_index(drop=True))
                           for _ in range(B if lab == "Pooled" else 300)])
        row = {"group": grp, "sample": lab, "n": len(g), "n_black": int(g.black.sum())}
        for k, v in est.items():
            row[k] = f"{v:.2f}" if k == "total OR" else f"{v:.1f} [{bs[k].quantile(.025):.1f}, {bs[k].quantile(.975):.1f}]"
        OUT.append(row)
        print(row, flush=True)
pd.DataFrame(OUT).to_excel("output/17_supporters_decomposition.xlsx", index=False)
