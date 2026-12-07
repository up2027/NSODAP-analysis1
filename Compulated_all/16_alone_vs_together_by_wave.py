# Share of the gap for each concern alone and with the other two, by wave and pooled.
# Input: output/analysis.pkl (01_build_data.py); NSODAP 2012, 2019 and 2025 public-use files 
# Output: output/16_alone_vs_together_by_wave.xlsx

import numpy as np, pandas as pd, statsmodels.api as sm, warnings
warnings.filterwarnings("ignore")
d = pd.read_pickle("output/analysis.pkl")
d = d[d.race_nh.isin(["White", "Black"])].assign(unfair=lambda x: 5 - x.fair4, black=lambda x: (x.race_nh == "Black").astype(float))
CON = ["bodyint", "doc4", "unfair"]


def design(s):
    X = pd.concat([s[["black", "female"]], pd.get_dummies(s.age.astype(int), prefix="a", drop_first=True, dtype=float),
                   pd.get_dummies(s.edu.astype(int), prefix="e", drop_first=True, dtype=float)], axis=1)
    if s.year.nunique() > 1:
        X = pd.concat([X, pd.get_dummies(s.year, prefix="y", drop_first=True, dtype=float)], axis=1)
    return sm.add_constant(X)


def khb(s, ms):
    X = design(s); w, y = s.wt_norm.values, s.registered.values; res, a = {}, {}
    for m in ms:
        f = sm.WLS(s[m].values, X, weights=w).fit(); res[m], a[m] = s[m].values - f.fittedvalues, f.params["black"]
    full = sm.GLM(y, X.assign(**{m: s[m].values for m in res}), family=sm.families.Binomial(), var_weights=w).fit().params
    red = sm.GLM(y, X.assign(**res), family=sm.families.Binomial(), var_weights=w).fit().params
    return {m: 100 * a[m] * full[m] / red["black"] for m in res}


rng = np.random.default_rng(2026)
OUT = []
for lab, yrs in {"2012": [2012], "2019": [2019], "2025": [2025], "Pooled": [2012, 2019, 2025]}.items():
    g = d[d.year.isin(yrs)].dropna(subset=["registered", "age", "edu", "female"] + CON).reset_index(drop=True)
    strata = [np.where((g.year == y) & (g.black == b))[0] for y in yrs for b in (0, 1)]
    specs = {**{f"{m} alone": [m] for m in CON}, "together": CON}
    est = {k: khb(g, ms) for k, ms in specs.items()}
    bs = []
    for _ in range(300):
        gb = g.iloc[np.concatenate([rng.choice(ix, len(ix)) for ix in strata])].reset_index(drop=True)
        bs.append({k: khb(gb, ms) for k, ms in specs.items()})
    for m in CON:
        for k in [f"{m} alone", "together"]:
            v = [b[k][m] for b in bs]
            OUT.append({"sample": lab, "n": len(g), "concern": m, "model": "alone" if k != "together" else "with the other two",
                        "share_pct": round(est[k][m], 1), "ci_low": round(np.quantile(v, .025), 1), "ci_high": round(np.quantile(v, .975), 1)})
OUT = pd.DataFrame(OUT)
print(OUT.to_string(index=False))
OUT.to_excel("output/16_alone_vs_together_by_wave.xlsx", index=False)
