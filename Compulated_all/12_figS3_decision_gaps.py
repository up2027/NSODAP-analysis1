# Black-White difference in nine donation decisions.
# Input: data/NSODAP2012.xlsx, data/NSODAP2019.xlsx, data/NSODAP2025.xlsx; output/analysis.pkl (01_build_data.py);
# NSODAP 2012, 2019 and 2025 public-use files 
# Output: output/FigS3.png, output/FigS3.pdf, output/12_figS3_decision_gaps.xlsx

import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

warnings.filterwarnings("ignore")
rng = np.random.default_rng(2026)
B = 500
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


LAB = {"registered": "Register oneself",
       "fam_unknown": "Family member's organs, wishes unknown", "fam_known": "Family member's organs, wanted to donate",
       "own_hands": "Own hands", "own_face": "Own face", "fam_hands": "Family member's hands", "fam_face": "Family member's face",
       "live_family": "Family member", "live_stranger": "Stranger"}
GROUP = {"registered": "Registration", "live_family": "While living", "live_stranger": "While living"}
COLOR = {"Registration": "#5a5a5a", "After death": "#8a6fbf", "While living": "#3a9a6a"}


def wpct(t, y, b):
    m = t.black == b
    return 100 * np.average(t.loc[m, y], weights=t.loc[m, "wt_norm"])


rows = []
for y in LAB:
    s = bw.dropna(subset=[y, "age", "edu", "female"] + COMP).reset_index(drop=True)
    est = wpct(s, y, 1) - wpct(s, y, 0)
    bs = []
    for _ in range(B):
        t = pd.concat([g.sample(len(g), replace=True, random_state=int(rng.integers(1e9)))
                       for _, g in s.groupby(["year", "black"])])
        bs.append(wpct(t, y, 1) - wpct(t, y, 0))
    rows.append({"decision": LAB[y], "group": GROUP.get(y, "After death"), "White %": wpct(s, y, 0),
                 "Black %": wpct(s, y, 1), "difference": est, "ci_low": np.quantile(bs, .025),
                 "ci_high": np.quantile(bs, .975), "n": len(s)})
R = pd.DataFrame(rows)
R.to_excel("output/12_figS3_decision_gaps.xlsx", index=False)
print(R.round(1).to_string(index=False))

# Plot: rows grouped, with a gap between groups
pos, yv = [], 0
for i, g in enumerate(R.group):
    if i and g != R.group[i - 1]:
        yv += 0.8
    pos.append(yv)
    yv += 1
pos = np.array(pos)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
fig, ax = plt.subplots(figsize=(6.4, 4.4))
for i, r in R.iterrows():
    ax.barh(pos[i], r.difference, 0.68, color=COLOR[r.group],
            xerr=[[r.difference - r.ci_low], [r.ci_high - r.difference]],
            error_kw=dict(lw=1, ecolor="#333333", capsize=2.5))
    ax.text(min(r.ci_low, 0) - 0.6, pos[i], f"{r.difference:+.1f}".replace("-", "\u2212"), va="center", ha="right", fontsize=8.5)
for g in COLOR:
    first = pos[R.index[R.group == g][0]]
    ax.text(-30.5, first - 0.62, g, fontsize=8.5, fontweight="bold", color=COLOR[g])
ax.axvline(0, color="#555555", lw=1)
ax.set_yticks(pos, R.decision)
ax.invert_yaxis()
ax.set_xlim(-31, 5)
ax.set_xticks(range(-30, 6, 5), [f"{v}".replace("-", "\u2212") for v in range(-30, 6, 5)])
ax.set_xlabel("Black \u2212 White difference in % very or somewhat likely or willing (percentage points)")
ax.xaxis.grid(True, color="#eeeeee")
ax.set_axisbelow(True)
for side in ["top", "right"]:
    ax.spines[side].set_visible(False)
fig.savefig("output/FigS3.png", dpi=300, bbox_inches="tight")
fig.savefig("output/FigS3.pdf", bbox_inches="tight")
