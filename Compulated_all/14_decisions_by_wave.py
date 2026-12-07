# Black-White difference in nine donation decisions, by wave.
# Input: data/NSODAP2012.xlsx, data/NSODAP2019.xlsx, data/NSODAP2025.xlsx; output/analysis.pkl (01_build_data.py);
# NSODAP 2012, 2019 and 2025 public-use files 
# Output: output/14_decisions_by_wave.xlsx

import warnings
import numpy as np
import pandas as pd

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



base_cols = ["age", "edu", "female", "bodyint", "doc4", "unfair"]


def pct(s, y):
    w, yy = s.wt_norm.values, s[y].values
    pw = np.average(yy[s.black == 0], weights=w[s.black == 0])
    pb = np.average(yy[s.black == 1], weights=w[s.black == 1])
    return 100 * pw, 100 * pb, 100 * (pb - pw)


rows = []
for y, lab in OUT.items():
    for yr in [2012, 2019, 2025]:
        s = bw[bw.year == yr].dropna(subset=[y] + base_cols).reset_index(drop=True)
        if len(s) == 0:
            rows.append({"decision": lab, "wave": yr, "n": 0})
            continue
        pw, pb, dd = pct(s, y)
        bd = [pct(pd.concat([g.sample(len(g), replace=True, random_state=int(rng.integers(1e9)))
                             for _, g in s.groupby("black")]), y)[2] for _ in range(B)]
        lo, hi = np.percentile(bd, [2.5, 97.5])
        rows.append({"decision": lab, "wave": yr, "n": len(s), "n_black": int(s.black.sum()),
                     "white_pct": round(pw, 1), "black_pct": round(pb, 1), "difference": round(dd, 1),
                     "ci_low": round(lo, 1), "ci_high": round(hi, 1)})
res = pd.DataFrame(rows)
print(res.to_string(index=False))
res.to_excel("output/14_decisions_by_wave.xlsx", index=False)
