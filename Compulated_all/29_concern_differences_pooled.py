# Pooled Black-White difference in each concern and its association with registration.
# Input: output/analysis.pkl (01_build_data.py); NSODAP 2012, 2019 and 2025 public-use files
# Output: output/29_concern_differences_pooled.xlsx


import numpy as np, pandas as pd, statsmodels.api as sm, warnings
warnings.filterwarnings("ignore")
d = pd.read_pickle("output/analysis.pkl")
d["unfair"] = 5 - d["fair4"]
COMP = {"bodyint": "Bodily integrity", "doc4": "Physician mistrust", "unfair": "System distrust"}
s = d[d.race_nh.isin(["White", "Black"])].dropna(subset=["registered", "age", "edu", "female"] + list(COMP)).reset_index(drop=True)
s["black"] = (s.race_nh == "Black").astype(float)
w = s.wt_norm
for m in COMP:
    mu = np.average(s[m], weights=w)
    s["z_" + m] = (s[m] - mu) / np.sqrt(np.average((s[m] - mu) ** 2, weights=w))
cov = pd.concat([pd.get_dummies(s.age.astype(int), prefix="a", drop_first=True, dtype=float),
                 pd.get_dummies(s.edu.astype(int), prefix="e", drop_first=True, dtype=float),
                 pd.get_dummies(s.year, prefix="y", drop_first=True, dtype=float), s[["female"]]], axis=1)
Z = ["z_" + m for m in COMP]
f = sm.GLM(s.registered, sm.add_constant(pd.concat([s[["black"] + Z], cov], axis=1)),
           family=sm.families.Binomial(), var_weights=w).fit(cov_type="HC1")
ci = f.conf_int()
ROWS = []
for m, lab in COMP.items():
    g = sm.WLS(s["z_" + m], sm.add_constant(s[["black"]]), weights=w).fit(cov_type="HC1")
    lo, hi = g.conf_int().loc["black"]
    z = "z_" + m
    ROWS.append({"concern": lab, "n": len(s), "n_black": int(s.black.sum()),
                 "black_minus_white_sd": f"{g.params['black']:.2f} [{lo:.2f}, {hi:.2f}]",
                 "odds_ratio_per_sd": f"{np.exp(f.params[z]):.2f} [{np.exp(ci.loc[z, 0]):.2f}, {np.exp(ci.loc[z, 1]):.2f}]",
                 "lower_odds_per_sd_pct": f"{(1 - np.exp(f.params[z])) * 100:.0f} [{(1 - np.exp(ci.loc[z, 1])) * 100:.0f}, {(1 - np.exp(ci.loc[z, 0])) * 100:.0f}]"})
R = pd.DataFrame(ROWS)
print(R.to_string(index=False))
R.to_excel("output/29_concern_differences_pooled.xlsx", index=False)
