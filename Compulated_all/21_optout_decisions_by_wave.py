# Concerns, opt-out intention and nine donation decisions within each wave, with a summary across waves
# Input: data/NSODAP2012.xlsx, data/NSODAP2019.xlsx, data/NSODAP2025.xlsx; output/analysis.pkl (01_build_data.py);
# NSODAP 2012, 2019 and 2025 public-use files 
# Output: output/21_optout_decisions_by_wave.xlsx


import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm

warnings.filterwarnings("ignore")
rng = np.random.default_rng(2026)
B = 300
COMP = ["bodyint", "doc4", "unfair"]
LIK = {"Very likely": 1.0, "Somewhat likely": 1.0, "Not very likely": 0.0, "Not at all likely": 0.0,
       "Very willing": 1.0, "Somewhat willing": 1.0, "Not very willing": 0.0, "Not at all willing": 0.0}


def col(df, prefix):
    return df[[c for c in df.columns if str(c).startswith(prefix)][0]]


def num(x, yes, no):
    x = pd.to_numeric(x, errors="coerce")
    return pd.Series(np.select([x.isin(yes), x.isin(no)], [1.0, 0.0], np.nan), index=x.index)


r12 = pd.read_excel("data/NSODAP2012.xlsx")
r19 = pd.read_excel("data/NSODAP2019.xlsx")
r25 = pd.read_excel("data/NSODAP2025.xlsx")
# 2012 scales: 4 = very likely/willing; 2019: 1 = very likely/willing
o12 = pd.DataFrame({k: num(r12[v], [3, 4], [1, 2]) for k, v in
                    {"fam_unknown": "Q10", "fam_known": "Q11", "own_hands": "Q15EA", "own_face": "Q15EB",
                     "live_family": "Q15B", "live_stranger": "Q15D"}.items()})
o12["fam_hands"] = o12["fam_face"] = np.nan
o19 = pd.DataFrame({k: num(r19[v], [1, 2], [3, 4]) for k, v in
                    {"fam_unknown": "Q10", "fam_known": "Q11", "own_hands": "Q15EA", "own_face": "Q15EB",
                     "fam_hands": "Q15E1A", "fam_face": "Q15E1B", "live_family": "Q15B", "live_stranger": "Q15D"}.items()})
o25 = pd.DataFrame({k: col(r25, v).map(LIK) for k, v in
                    {"fam_unknown": "Q10. ", "fam_known": "Q11. ", "own_hands": "Q15EA. ", "own_face": "Q15EB. ",
                     "fam_hands": "Q15E1A. ", "fam_face": "Q15E1B. ", "live_family": "Q15B. ",
                     "live_stranger": "Q15D. "}.items()})
outc = pd.concat([o12, o19, o25], ignore_index=True)

d = pd.read_pickle("output/analysis.pkl")
assert len(d) == len(outc)
d = pd.concat([d, outc], axis=1)
d["unfair"] = 5 - d["fair4"]
bw = d[d.race_nh.isin(["White", "Black"])].copy()
bw["black"] = (bw.race_nh == "Black").astype(float)

OUT = {"registered": "Own registration (organs after death)",
       "fam_unknown": "Family member's organs after death, wish unknown",
       "fam_known": "Family member's organs after death, wish to donate known",
       "own_hands": "Own hands after death", "own_face": "Own face after death",
       "fam_hands": "Family member's hands after death", "fam_face": "Family member's face after death",
       "live_family": "Living donation to a family member", "live_stranger": "Living donation to a stranger"}


def covars(s):
    x = pd.concat([pd.get_dummies(s.age.astype(int), prefix="a", drop_first=True, dtype=float),
                   pd.get_dummies(s.edu.astype(int), prefix="e", drop_first=True, dtype=float),
                   s[["female"]]], axis=1)
    if s.year.nunique() > 1:
        x = x.join(pd.get_dummies(s.year, prefix="y", drop_first=True, dtype=float))
    return x


def model(s, y):
    # Weighted logit of y on the three standardized concerns, race, age, sex and education; odds ratios per SD
    s = s.dropna(subset=[y, "age", "edu", "female"] + COMP).reset_index(drop=True).copy()
    for m in COMP:
        mu = np.average(s[m], weights=s.wt_norm)
        s["z_" + m] = (s[m] - mu) / np.sqrt(np.average((s[m] - mu) ** 2, weights=s.wt_norm))
    Z = ["z_" + m for m in COMP]
    X = sm.add_constant(pd.concat([s[["black"] + Z], covars(s)], axis=1))
    f = sm.GLM(s[y], X, family=sm.families.Binomial(), var_weights=s.wt_norm).fit(cov_type="HC1")
    ci = f.conf_int()
    row = {"n": len(s), "n_black": int(s.black.sum())}
    for m, z in zip(["bodily integrity", "physician mistrust", "system distrust"], Z):
        row[m] = f"{np.exp(f.params[z]):.2f} [{np.exp(ci.loc[z, 0]):.2f}, {np.exp(ci.loc[z, 1]):.2f}]"
        row["b|" + m], row["se|" + m], row["p|" + m] = f.params[z], f.bse[z], f.pvalues[z]
    C = f.cov_params()
    dd = f.params[Z[0]] - f.params[Z[1]]
    row["z, bodily integrity vs physician mistrust"] = round(dd / np.sqrt(C.loc[Z[0], Z[0]] + C.loc[Z[1], Z[1]] - 2 * C.loc[Z[0], Z[1]]), 1)
    return row


ROWS = []
for y in [2012, 2019, 2025]:
    s = bw[bw.year == y]
    ROWS.append({"wave": y, "outcome": "Would opt out", **model(s, "optout")})
    for k, lab in OUT.items():
        if s[k].notna().sum() > 0:
            ROWS.append({"wave": y, "outcome": lab, **model(s, k)})
R = pd.DataFrame(ROWS)
from scipy.stats import chi2
META = []
for out, g in R.groupby("outcome", sort=False):
    if len(g) < 3:
        continue
    for m in ["bodily integrity", "physician mistrust", "system distrust"]:
        b, se = g["b|" + m].values, g["se|" + m].values
        w = 1 / se ** 2
        fe = (w * b).sum() / w.sum()
        q = float((w * (b - fe) ** 2).sum())
        tau2 = max(0.0, (q - (len(b) - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
        wr = 1 / (se ** 2 + tau2)
        re, rse = (wr * b).sum() / wr.sum(), np.sqrt(1 / wr.sum())
        fse = np.sqrt(1 / w.sum())
        META.append({"outcome": out, "concern": m,
                     "fixed effect": f"{np.exp(fe):.2f} [{np.exp(fe-1.96*fse):.2f}, {np.exp(fe+1.96*fse):.2f}]",
                     "random effects": f"{np.exp(re):.2f} [{np.exp(re-1.96*rse):.2f}, {np.exp(re+1.96*rse):.2f}]",
                     "Q": round(q, 1), "p": round(float(chi2.sf(q, len(b) - 1)), 4)})
META = pd.DataFrame(META)
for m in ["bodily integrity", "physician mistrust", "system distrust"]:
    R["p, " + m] = R["p|" + m].round(4)
R = R[[c for c in R.columns if "|" not in c]]
print(R.to_string(index=False)); print(META.to_string(index=False))
with pd.ExcelWriter("output/21_optout_decisions_by_wave.xlsx") as xw:
    R.to_excel(xw, sheet_name="by_wave", index=False)
    META.to_excel(xw, sheet_name="summary_across_waves", index=False)
