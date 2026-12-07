# Concerns and the Black-White gap in nine donation decisions, pooled.
# Input: data/NSODAP2012.xlsx, data/NSODAP2019.xlsx, data/NSODAP2025.xlsx; output/analysis.pkl (01_build_data.py);
# NSODAP 2012, 2019 and 2025 public-use files
# Output: output/10_decision_matrix.xlsx, output/10_decision_matrix.json

import json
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


def zscore(s):
    for m in COMP:
        mu = np.average(s[m], weights=s.wt_norm)
        sd = np.sqrt(np.average((s[m] - mu) ** 2, weights=s.wt_norm))
        s["z_" + m] = (s[m] - mu) / sd
    return s


def fit(s, y):
    # Logit coefficients (per SD) and KHB shares of the Black-White gap
    s = s.reset_index(drop=True)
    X = sm.add_constant(pd.concat([s[["black"]], covars(s)], axis=1))
    w, yy = s.wt_norm.values, s[y].values
    Z = ["z_" + m for m in COMP]
    full = sm.GLM(yy, X.assign(**{z: s[z].values for z in Z}), family=sm.families.Binomial(), var_weights=w).fit().params
    res, a = {}, {}
    for z in Z:
        f = sm.WLS(s[z].values, X, weights=w).fit()
        res[z], a[z] = s[z].values - f.fittedvalues, f.params["black"]
    red = sm.GLM(yy, X.assign(**res), family=sm.families.Binomial(), var_weights=w).fit().params
    out = {f"b_{m}": full["z_" + m] for m in COMP}
    out |= {f"share_{m}": a["z_" + m] * full["z_" + m] / red["black"] for m in COMP}
    out["gap_logit"] = red["black"]
    out["pct_white"] = np.average(yy[s.black == 0], weights=w[s.black == 0])
    out["pct_black"] = np.average(yy[s.black == 1], weights=w[s.black == 1])
    return out


def resample(s):
    return pd.concat([g.sample(len(g), replace=True, random_state=int(rng.integers(1e9)))
                      for _, g in s.groupby(["year", "race_nh"])], ignore_index=True)


def q(v):
    return [float(np.quantile(v, .025)), float(np.quantile(v, .975))]


R, rows = {}, []
base_cols = ["age", "edu", "female"] + COMP
for y in OUT:
    s = zscore(bw.dropna(subset=[y] + base_cols).reset_index(drop=True))
    e = fit(s, y)
    bd = pd.DataFrame([fit(zscore(resample(s)), y) for _ in range(B)])
    R[y] = {k: {"est": float(e[k]), "ci": q(bd[k])} for k in e} | {
        "n": int(len(s)), "n_black": int(s.black.sum()), "waves": sorted(int(v) for v in s.year.unique())}
    row = {"outcome": OUT[y], "n": len(s), "waves": ", ".join(map(str, R[y]["waves"])),
           "% White": 100 * e["pct_white"], "% Black": 100 * e["pct_black"]}
    for m in COMP:
        row[f"OR {m}"] = f"{np.exp(e['b_' + m]):.2f} [{np.exp(q(bd['b_' + m])[0]):.2f}, {np.exp(q(bd['b_' + m])[1]):.2f}]"
    for m in COMP:
        row[f"share {m} %"] = f"{100*e['share_' + m]:.1f} [{100*q(bd['share_' + m])[0]:.1f}, {100*q(bd['share_' + m])[1]:.1f}]"
    rows.append(row)
    print(row, flush=True)

# Paired contrasts on the same respondents: physician-mistrust coefficient, own registration minus other decisions
pairs = []
for y in ["fam_unknown", "fam_known", "fam_hands", "fam_face", "live_family", "live_stranger", "own_hands", "own_face"]:
    s = zscore(bw.dropna(subset=[y, "registered"] + base_cols).reset_index(drop=True))
    def diff(t):
        a1, a2 = fit(t, "registered"), fit(t, y)
        return {m: a1["b_" + m] - a2["b_" + m] for m in COMP}
    e = diff(s)
    bd = pd.DataFrame([diff(zscore(resample(s))) for _ in range(B)])
    R[f"contrast_registered_minus_{y}"] = {m: {"est": float(e[m]), "ci": q(bd[m])} for m in COMP} | {"n": int(len(s))}
    pairs.append({"registration minus": OUT[y], "n": len(s)} | {
        f"diff log-OR {m}": f"{e[m]:.2f} [{q(bd[m])[0]:.2f}, {q(bd[m])[1]:.2f}]" for m in COMP})
    print(pairs[-1], flush=True)

# Physician mistrust as the only concern
alone = []
for y in OUT:
    s = zscore(bw.dropna(subset=[y] + base_cols).reset_index(drop=True))

    def b_alone(t):
        X = sm.add_constant(pd.concat([t[["black"]], covars(t)], axis=1)).assign(z_doc4=t["z_doc4"].values)
        return sm.GLM(t[y].values, X, family=sm.families.Binomial(), var_weights=t.wt_norm.values).fit().params["z_doc4"]
    e = b_alone(s)
    bd = np.array([b_alone(zscore(resample(s))) for _ in range(B)])
    R[y]["b_doc4_alone"] = {"est": float(e), "ci": q(bd)}
    alone.append({"outcome": OUT[y], "n": len(s),
                  "OR doc4 alone": f"{np.exp(e):.2f} [{np.exp(q(bd)[0]):.2f}, {np.exp(q(bd)[1]):.2f}]",
                  "OR doc4 with other two concerns": [r for r in rows if r["outcome"] == OUT[y]][0]["OR doc4"]})
    print(alone[-1], flush=True)

with pd.ExcelWriter("output/10_decision_matrix.xlsx") as xw:
    pd.DataFrame(rows).to_excel(xw, sheet_name="by_decision", index=False)
    pd.DataFrame(pairs).to_excel(xw, sheet_name="contrasts", index=False)
    pd.DataFrame(alone).to_excel(xw, sheet_name="physician_alone", index=False)
with open("output/10_decision_matrix.json", "w") as f:
    json.dump(R, f, indent=1)
