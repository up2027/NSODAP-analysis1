# Figures 2-5, S1 and S2.
# Input: output/final_numbers.json, output/si_numbers.json, output/06_causal_decomposition.xlsx, output/analysis.pkl,
# output/raw2025.pkl (scripts 01, 02, 04, 06); NSODAP 2012, 2019 and 2025 public-use files
# Output: output/Fig2.png to Fig5.png, FigS1.png, FigS2.png

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

R = json.load(open("output/final_numbers.json"))
YEARS = [2012, 2019, 2025]
CW, CB = "#4C72B0", "#C44E52"
FIGS = {}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})


def series(r, key):
    v = np.array([R["desc"][f"{y}_{r}"][key][:3] for y in YEARS])
    return v[:, 0], v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]


# Fig 2
C2W, C2B = "#6a3d9a", "#9a9a9a"
fig, ax = plt.subplots(1, 4, figsize=(12, 3.3))
panels = [("A  Support donation", [("White", "supporter", "White"), ("Black", "supporter", "Black")]),
          ("B  Registered", [("White", "registered", "White"), ("Black", "registered", "Black")]),
          ("C  Registered, among supporters",
           [("White", "registered_if_support", "White"), ("Black", "registered_if_support", "Black")]),
          ("D  Education comparison", [("White", "edu1_registered", "White, high school or less"),
                                       ("Black", "edu4_registered", "Black, postgraduate")])]
for i, (title, ser) in enumerate(panels):
    for (r, key, lab), c, dx in zip(ser, (C2W, C2B), (-0.19, 0.19)):
        m, lo, hi = series(r, key)
        ax[i].bar(np.arange(3) + dx, m, 0.36, color=c, label=lab)
        ax[i].errorbar(np.arange(3) + dx, m, yerr=[lo, hi], fmt="none", ecolor="#333333", capsize=2.5, lw=1)
    ax[i].set_xticks(range(3), YEARS); ax[i].set_ylim(0, 104); ax[i].set_yticks(range(0, 101, 20))
    ax[i].yaxis.grid(True, color="#e6e6e6"); ax[i].set_axisbelow(True)
    ax[i].set_title(title, loc="left", pad=22); ax[i].set_ylabel("%")
ax[0].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, fontsize=8)
ax[3].legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=2, fontsize=7)
fig.tight_layout(); FIGS["Fig2"] = fig

# Fig 3
d = pd.read_pickle("output/analysis.pkl")
r25 = pd.read_pickle("output/raw2025.pkl")
M = {"Strongly Agree": 4, "Somewhat Agree": 3, "Somewhat Disagree": 2, "Strongly Disagree": 1}


def item(code):
    c = [c for c in r25.columns if str(c).startswith(code + ".") and str(c).endswith("Agreement")][0]
    return r25[c].map(M).values


d25 = d[d.year == 2025].reset_index(drop=True)
labels = {"Q12A": ("Body whole at burial", 1), "Q12J": ("Loved one disfigured", 1), "Q12R": ("No regular funeral", 1),
          "Q12L": ("Doctors less likely to save donor", 1), "Q12P": ("Doctors do not do everything", -1),
          "Q12N": ("System not fair", -1), "Q12O": ("Poor have less chance", -1), "Q12I": ("Minorities less likely", 1)}
for code, (lab, sgn) in labels.items():
    v = item(code)
    d25[lab] = v if sgn == 1 else 5 - v
s = d25[d25.race_nh.isin(["White", "Black"])]
cols = [v[0] for v in labels.values()]
C = np.zeros((8, 8))
for i, a in enumerate(cols):
    for j, b in enumerate(cols):
        if i == j:
            C[i, j] = 1.0
            continue
        m = s[[a, b, "wt"]].dropna()
        cv = np.cov(m[a], m[b], aweights=m.wt)
        C[i, j] = cv[0, 1] / np.sqrt(cv[0, 0] * cv[1, 1])
# Panel B: items ordered by component
order = ["Doctors less likely to save donor", "Body whole at burial", "Loved one disfigured", "No regular funeral",
         "System not fair", "Poor have less chance", "Doctors do not do everything", "Minorities less likely"]
idx = [cols.index(c) for c in order]
C = C[np.ix_(idx, idx)]
CBOD, CSYS = "#6a3d9a", "#9a9a9a"
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4), gridspec_kw={"width_ratios": [1, 1.05], "wspace": 0.7})
a = ax[0]
xs, ticks = [], []
for k, r in enumerate(["White", "Black"]):
    for j, y in enumerate(YEARS):
        x = k * 3.6 + j
        rb = (R["corr"][f"{y}_{r}"]["doc4|burial4"] + R["corr"][f"{y}_{r}"]["doc4|disfig4"]) / 2
        rs = R["corr"][f"{y}_{r}"]["doc4|unfair"]
        a.bar(x - 0.19, rb, 0.36, color=CBOD, label="with bodily integrity items (mean)" if x == 0 else None)
        a.bar(x + 0.19, rs, 0.36, color=CSYS, label="with system distrust" if x == 0 else None)
        ticks.append((x, str(y)))
    a.text(k * 3.6 + 1, -0.25, r, ha="center", va="top", fontsize=10, fontweight="bold")
a.axhline(0, color="#777777", lw=0.8)
a.set_xticks([t[0] for t in ticks], [t[1] for t in ticks]); a.set_ylim(-0.15, 0.7)
a.set_ylabel("Weighted correlation of physician mistrust"); a.yaxis.grid(True, color="#e6e6e6"); a.set_axisbelow(True)
a.set_title("A  Physician mistrust and the other concerns, by wave", loc="left")
a.legend(frameon=False, fontsize=8, loc="upper left")
b = ax[1]
Cm = np.where(np.tril(np.ones_like(C), -1) == 1, C, np.nan)
im = b.imshow(Cm, cmap="RdBu_r", vmin=-0.6, vmax=0.6)
for i in range(8):
    for j in range(i):
        b.text(j, i, f"{C[i, j]:.2f}".replace("-", "\u2212"), ha="center", va="center", fontsize=6.5,
               color="white" if abs(C[i, j]) > 0.4 else "#222222")
b.set_xticks(range(7), order[:7], rotation=45, ha="right", fontsize=7.5); b.set_yticks(range(1, 8), order[1:], fontsize=7.5)
b.set_xlim(-0.5, 6.5); b.set_ylim(7.5, 0.5); b.tick_params(length=0)
for sp in b.spines.values():
    sp.set_visible(False)
for lo, hi in [(0, 4), (4, 7)]:
    b.add_patch(Rectangle((lo - 0.5, lo + 0.5), hi - lo - 1, hi - lo - 1, fill=False, lw=1.4, ec="#222222"))
b.set_title("B  Item correlations, 2025", loc="left"); fig.colorbar(im, ax=b, shrink=0.7, label="r")
FIGS["Fig3"] = fig

# Fig 4
CD = pd.read_excel("output/06_causal_decomposition.xlsx", sheet_name="decomposition")
fig, axs = plt.subplots(1, 2, figsize=(13, 3.6), gridspec_kw={"wspace": 0.25})
waves = ["2012", "2019", "2025", "pooled"]
x = np.arange(4)
SERIES = [("Bodily integrity concerns", -0.17, "#6a3d9a"), ("Physician mistrust + system distrust", 0.17, "#9a9a9a")]


def bars(ax, est, lo, hi, dx, c, lab):
    ax.bar(x + dx, est, 0.32, color=c, label=lab)
    ax.errorbar(x + dx, est, yerr=[est - lo, hi - est], fmt="none", ecolor="#333333", capsize=2)


ax = axs[0]
for (lab, dx, c), key in zip(SERIES, ["bodyint", "mistrust_total"]):
    est = np.array([100 * R[f"khb_{w}"][key]["est"] for w in waves])
    lo = np.array([100 * R[f"khb_{w}"][key]["ci"][0] for w in waves])
    hi = np.array([100 * R[f"khb_{w}"][key]["ci"][1] for w in waves])
    bars(ax, est, lo, hi, dx, c, lab)
d = R["pooled_body_minus_mistrust"]
ax.annotate(f"Difference {100 * d['est']:.1f} points\n(95% CI {100 * d['ci'][0]:.1f}\u2013{100 * d['ci'][1]:.1f})",
            (3, 48), ha="center", fontsize=8)
ax.set_title("A  Karlson\u2013Holm\u2013Breen decomposition: share of the gap", loc="left")
ax.set_ylabel("% of adjusted Black\u2013White gap")

ax = axs[1]
for (lab, dx, c), q in zip(SERIES, ["Bodily integrity", "Physician and system mistrust"]):
    rows = [CD[(CD["sample"] == ("Pooled" if w == "pooled" else w)) & (CD.quantity == q + " | share_pct")].iloc[0] for w in waves]
    bars(ax, np.array([r.estimate for r in rows]), np.array([r.ci_low for r in rows]), np.array([r.ci_high for r in rows]), dx, c, lab)
r = CD[(CD["sample"] == "Pooled") & (CD.quantity == "Bodily integrity minus physician and system mistrust | share_pct")].iloc[0]
ax.annotate(f"Difference {r.estimate:.1f} points\n(95% CI {r.ci_low:.1f}\u2013{r.ci_high:.1f})", (3, 48), ha="center", fontsize=8)
ax.set_title("B  Causal decomposition: reduction in the gap", loc="left")
ax.set_ylabel("% of Black\u2013White gap")

for ax in axs:
    ax.axhline(0, color="#777777", lw=0.8); ax.axvline(2.5, color="#cccccc", lw=0.8, ls="--")
    ax.set_xticks(x, ["2012", "2019", "2025", "Pooled"])
    ax.set_ylim(-12, 70); ax.yaxis.grid(True, color="#e6e6e6"); ax.set_axisbelow(True)
axs[0].legend(frameon=False, fontsize=8, loc="upper left", ncol=1)
FIGS["Fig4"] = fig

# Fig 5
fig, ax = plt.subplots(1, 3, figsize=(14, 3.9), gridspec_kw={"width_ratios": [1.2, 0.55, 0.9], "wspace": 0.4})
ZC = ["z_bodyint", "z_doc4", "z_unfair"]
a = ax[0]; x = np.arange(3)
for r, c, dx in [("White", C2W, -0.19), ("Black", C2B, 0.19)]:
    q = R[f"logit_optout_{r}"]
    p = np.array([[100 * (q[k]["or"] - 1), 100 * (q[k]["ci"][0] - 1), 100 * (q[k]["ci"][1] - 1)] for k in ZC])
    a.bar(x + dx, p[:, 0], 0.36, color=c, label=r)
    a.errorbar(x + dx, p[:, 0], yerr=[p[:, 0] - p[:, 1], p[:, 2] - p[:, 0]], fmt="none", ecolor="#333333", capsize=3)
    for xi, v, h in zip(x + dx, p[:, 0], p[:, 2]):
        a.text(xi, h + 4, f"+{v:.0f}%", ha="center", fontsize=8)
a.axhline(0, color="#777777", lw=0.8)
a.set_xticks(x, ["Bodily integrity\nconcerns", "Physician\nmistrust", "System\ndistrust"]); a.set_ylim(0, 170)
a.set_ylabel("Change in odds of opting out per SD (%)"); a.yaxis.grid(True, color="#e6e6e6"); a.set_axisbelow(True)
a.legend(frameon=False, fontsize=8, loc="upper right"); a.set_title("A  Concerns and the intention to opt out", loc="left")
b = ax[1]
for i, (r, c) in enumerate([("White", C2W), ("Black", C2B)]):
    m, lo, hi = R["default"][f"{r}_share_bodyint_high"][:3]
    b.bar(i, m, 0.6, color=c)
    b.errorbar(i, m, yerr=[[m - lo], [hi - m]], fmt="none", ecolor="#333333", capsize=3)
    b.text(i, hi + 2, f"{m:.0f}%", ha="center", fontsize=8.5)
b.set_xticks([0, 1], ["White", "Black"]); b.set_ylim(0, 80); b.set_xlim(-0.6, 1.6)
b.set_ylabel("% of non-registrants with high\nbodily integrity concern"); b.yaxis.grid(True, color="#e6e6e6"); b.set_axisbelow(True)
b.set_title("B  High bodily integrity concern", loc="left")
c3 = ax[2]
for r, c, dx in [("White", C2W, -0.19), ("Black", C2B, 0.19)]:
    lo_, hi_ = R["default"][f"{r}_bodyint_low"], R["default"][f"{r}_bodyint_high"]
    m = np.array([lo_[0], hi_[0]])
    c3.bar(np.arange(2) + dx, m, 0.36, color=c, label=r)
    c3.errorbar(np.arange(2) + dx, m, yerr=[[lo_[0] - lo_[1], hi_[0] - hi_[1]], [lo_[2] - lo_[0], hi_[2] - hi_[0]]],
                fmt="none", ecolor="#333333", capsize=3)
    for xi, v, h in zip(np.arange(2) + dx, m, [lo_[2], hi_[2]]):
        c3.text(xi, h + 2, f"{v:.0f}%", ha="center", fontsize=8)
c3.set_xticks([0, 1], ["Low bodily\nintegrity concern", "High bodily\nintegrity concern"]); c3.set_xlim(-0.6, 1.6)
c3.set_ylim(0, 80); c3.set_ylabel("% of non-registrants who would opt out"); c3.yaxis.grid(True, color="#e6e6e6")
c3.set_axisbelow(True); c3.legend(frameon=False, fontsize=8, loc="upper left")
c3.set_title("C  Non-registrants who would opt out", loc="left")
FIGS["Fig5"] = fig

# Fig S1 and Fig S2
S = json.load(open("output/si_numbers.json"))


def pts(cells):
    m = np.array([q[0] if q[0] is not None else np.nan for q in cells])
    lo = np.array([q[0] - q[1] if q[0] is not None else 0 for q in cells])
    hi = np.array([q[2] - q[0] if q[0] is not None else 0 for q in cells])
    return m, lo, hi


fig, ax = plt.subplots(2, 3, figsize=(12, 6.6))
for row, (var, labs) in enumerate([("edu", ["≤HS", "Some coll.", "BA", "Postgrad"]),
                                   ("inc4", ["<$20k", "$20–40k", "$40–75k", "≥$75k"])]):
    for j, y in enumerate(YEARS):
        a = ax[row, j]
        for r, c in [("White", CW), ("Black", CB)]:
            m, lo, hi = pts([S["grid"][f"{var}{k}_{y}_{r}"] for k in [1, 2, 3, 4]])
            a.errorbar(np.arange(4), m, yerr=[lo, hi], color=c, marker="o", ms=7, lw=1.6, capsize=3, label=r)
        a.set_xticks(range(4), labs); a.set_xlim(-0.3, 3.3); a.set_ylim(0, 104); a.set_yticks(range(0, 101, 20))
        a.set_title(f"{'AB'[row]}{j+1}  {'Education' if var == 'edu' else 'Household income'}, {y}", loc="left", pad=12)
        a.set_ylabel("% registered")
ax[0, 0].legend(frameon=False, loc="lower right")
fig.tight_layout(); FIGS["FigS1"] = fig

fig, ax = plt.subplots(2, 3, figsize=(12, 6.6))
for i, (v, lab) in enumerate([("agree_doc", "Physician mistrust"), ("agree_unfair", "System distrust"),
                              ("agree_burial", "Body whole at burial"), ("agree_disfig", "Loved one disfigured"),
                              ("pc_support", "Support presumed consent"), ("optout", "Would opt out")]):
    a = ax.flat[i]
    for r, c in [("White", CW), ("Black", CB)]:
        m, lo, hi = pts([S["items"][v][f"{y}_{r}"] for y in YEARS])
        a.errorbar(np.arange(3), m, yerr=[lo, hi], color=c, marker="o", ms=7, lw=1.6, capsize=3, label=r)
    a.set_xticks(range(3), YEARS); a.set_xlim(-0.3, 2.3); a.set_ylim(0, 83); a.set_yticks(range(0, 81, 20))
    a.set_title(f"{'ABCDEF'[i]}  {lab}", loc="left", pad=12); a.set_ylabel("% agreeing")
ax[0, 0].legend(frameon=False, loc="lower right")
fig.tight_layout(); FIGS["FigS2"] = fig

# Save
for name, f in FIGS.items():
    f.savefig(f"output/{name}.png", dpi=300, bbox_inches="tight")
