# Registration and concerns by wave and survey mode.
# Input: output/analysis.pkl (01_build_data.py); NSODAP 2012, 2019 and 2025 public-use files 
# Output: output/22_registration_by_mode.xlsx

import numpy as np, pandas as pd, statsmodels.api as sm, warnings
warnings.filterwarnings("ignore")
d = pd.read_pickle("output/analysis.pkl")
d["unfair"] = 5 - d["fair4"]
CON = ["bodyint", "doc4", "unfair"]
bw = d[d.race_nh.isin(["White", "Black"])].dropna(subset=["registered", "age", "edu", "female"] + CON).copy()
bw["black"] = (bw.race_nh == "Black").astype(float)
ROWS = []
for y, m in [(2012, "phone"), (2019, "phone"), (2019, "web"), (2025, "phone"), (2025, "web")]:
    s = bw[(bw.year == y) & (bw["mode"] == m)].reset_index(drop=True).copy()
    w = s.wt_mode if y == 2019 else s.wt
    w = w / w.mean()
    for c in CON:
        mu = np.average(s[c], weights=w)
        s["z_" + c] = (s[c] - mu) / np.sqrt(np.average((s[c] - mu) ** 2, weights=w))
    X = sm.add_constant(pd.concat([s[["black", "z_bodyint", "z_doc4", "z_unfair", "female"]],
                                   pd.get_dummies(s.age.astype(int), prefix="a", drop_first=True, dtype=float),
                                   pd.get_dummies(s.edu.astype(int), prefix="e", drop_first=True, dtype=float)], axis=1))
    f = sm.GLM(s.registered, X, family=sm.families.Binomial(), var_weights=w).fit(cov_type="HC1")
    ci = f.conf_int()
    ROWS.append({"wave": y, "mode": m, "n": len(s), "n_black": int(s.black.sum()),
                 **{lab: f"{np.exp(f.params[k]):.2f} [{np.exp(ci.loc[k, 0]):.2f}, {np.exp(ci.loc[k, 1]):.2f}]"
                    for lab, k in [("bodily integrity", "z_bodyint"), ("physician mistrust", "z_doc4"), ("system distrust", "z_unfair")]}})
R = pd.DataFrame(ROWS)
print(R.to_string(index=False))
P = []
reg = d[d.race_nh.isin(["White", "Black"]) & d.registered.notna()]
for y in [2012, 2019, 2025]:
    for r in ["White", "Black"]:
        for m in ["phone", "web"]:
            s = reg[(reg.year == y) & (reg.race_nh == r) & (reg["mode"] == m)]
            if len(s):
                w = s.wt_mode if y == 2019 else s.wt
                P.append({"wave": y, "race": r, "mode": m, "pct_registered": round(100 * np.average(s.registered, weights=w), 1), "n": len(s)})
P = pd.DataFrame(P)
print(P.to_string(index=False))
with pd.ExcelWriter("output/22_registration_by_mode.xlsx") as xw:
    P.to_excel(xw, sheet_name="registration_pct", index=False)
    R.to_excel(xw, sheet_name="concern_odds_ratios", index=False)
