# Extended decomposition with further measures, 2012 and 2019.
# Input: data/NSODAP2012.xlsx, data/NSODAP2019.xlsx; output/analysis.pkl (01_build_data.py), output/items_by_wave.pkl;
# NSODAP 2012, 2019 and 2025 public-use files 
# Output: output/26_extended_decomposition_by_wave.xlsx


import numpy as np, pandas as pd, statsmodels.api as sm, warnings
warnings.filterwarnings("ignore")
rng = np.random.default_rng(2026)
d = pd.read_pickle("output/analysis.pkl").reset_index(drop=True)
it = pd.read_pickle("output/items_by_wave.pkl").reset_index(drop=True)
d["minority_less"] = it["minority_less"].values


def num(x, hi=4):
    x = pd.to_numeric(x, errors="coerce")
    return x.where(x.between(1, hi))


r12 = pd.read_excel("data/NSODAP2012.xlsx", usecols=["Q22D", "Q12C"])  # 4 = strongly agree
r19 = pd.read_excel("data/NSODAP2019.xlsx", usecols=["Q22D", "Q12C", "Q30", "D14"])  # 1 = strongly agree / very important / yes
EXTRA = {2012: pd.DataFrame({"against_religion": num(r12.Q22D), "family_opposes": 5 - num(r12.Q12C)}),
         2019: pd.DataFrame({"religiosity": 5 - num(r19.Q30), "against_religion": 5 - num(r19.Q22D),
                             "family_opposes": num(r19.Q12C), "uninsured": num(r19.D14, 2) - 1})}
CON = ["bodyint", "doc4", "unfair", "minority_less"]


def khb_set(s, ms):
    X = pd.concat([s[["black", "female"]], pd.get_dummies(s.age.astype(int), prefix="a", drop_first=True, dtype=float),
                   pd.get_dummies(s.edu.astype(int), prefix="e", drop_first=True, dtype=float)], axis=1)
    X = sm.add_constant(X); w, y = s.wt_norm.values, s.registered.values; res, a = {}, {}
    for m in ms:
        f = sm.WLS(s[m].values, X, weights=w).fit(); res[m], a[m] = s[m].values - f.fittedvalues, f.params["black"]
    full = sm.GLM(y, X.assign(**{m: s[m].values for m in res}), family=sm.families.Binomial(), var_weights=w).fit().params
    red = sm.GLM(y, X.assign(**res), family=sm.families.Binomial(), var_weights=w).fit().params
    return {m: 100 * a[m] * full[m] / red["black"] for m in res}


EXT = []
for y, ex in EXTRA.items():
    w = d[d.year == y].reset_index(drop=True)
    assert len(w) == len(ex)
    e = w.assign(**{k: v.values for k, v in ex.items()})
    e = e[e.race_nh.isin(["White", "Black"])].assign(unfair=lambda x: 5 - x.fair4, black=lambda x: (x.race_nh == "Black").astype(float))
    e = e.dropna(subset=["registered", "age", "edu", "female"] + CON + list(ex)).reset_index(drop=True)
    for lab, ms in {"four concerns": CON, "four concerns and further measures": CON + list(ex)}.items():
        est = khb_set(e, ms)
        bs = [khb_set(e.iloc[np.concatenate([rng.choice(np.where(e.black == b)[0], int((e.black == b).sum())) for b in (0, 1)])]
                      .reset_index(drop=True), ms) for _ in range(500)]
        for m in ms + ["total"]:
            v = [sum(b.values()) if m == "total" else b[m] for b in bs]
            EXT.append({"wave": y, "n": len(e), "model": lab, "measure": m,
                        "share_pct": round(sum(est.values()) if m == "total" else est[m], 1),
                        "ci_low": round(np.quantile(v, .025), 1), "ci_high": round(np.quantile(v, .975), 1)})
    for m in ex:
        z = (e[m] - np.average(e[m], weights=e.wt)) / np.sqrt(np.cov(e[m], aweights=e.wt))
        EXT.append({"wave": y, "n": len(e), "model": "Black minus White (SD)", "measure": m,
                    "share_pct": round(np.average(z[e.black == 1], weights=e.wt[e.black == 1]) -
                                       np.average(z[e.black == 0], weights=e.wt[e.black == 0]), 2)})
EXT = pd.DataFrame(EXT)
print(EXT.to_string(index=False))
EXT.to_excel("output/26_extended_decomposition_by_wave.xlsx", index=False)
