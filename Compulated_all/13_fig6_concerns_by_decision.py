# Odds ratio per SD of each concern in nine donation decisions.
# Input: output/10_decision_matrix.json (10_decision_matrix.py); NSODAP 2012, 2019 and 2025 public-use files 
# Output: output/Fig6.png, output/Fig6.pdf

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = json.load(open("output/10_decision_matrix.json"))
DEC = [("registered", "Register\noneself"), ("fam_unknown", "Family\norgans,\nwishes\nunknown"),
       ("fam_known", "Family\norgans,\nwishes\nknown"), ("own_hands", "Own\nhands"), ("own_face", "Own\nface"),
       ("fam_hands", "Family\nhands"), ("fam_face", "Family\nface"),
       ("live_family", "To\nfamily"), ("live_stranger", "To\nstranger")]
GROUPS = [("Registration", [0]), ("After death", [1, 2, 3, 4, 5, 6]), ("While living", [7, 8])]
PANELS = [("A", "Bodily integrity concerns", "b_bodyint", "#c2185b", "o", True),
          ("B", "System distrust", "b_unfair", "#222222", "s", True),
          ("C", "Physician mistrust, entered alone", "b_doc4_alone", "#00897b", "o", False),
          ("D", "Physician mistrust, with the other two concerns", "b_doc4", "#00897b", "o", True)]
x = np.array([0, 1.6, 2.6, 3.6, 4.6, 5.6, 6.6, 8.2, 9.2])

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
fig, axs = plt.subplots(2, 2, figsize=(10.4, 6.4), sharex=True, sharey=True)
for ax, (tag, title, key, c, mk, filled) in zip(axs.flat, PANELS):
    ax.axvspan(x[0] - 0.6, x[0] + 0.6, color="#d6e9fb", zorder=0)
    ax.axhline(1, color="#555555", lw=0.9, zorder=1)
    for xx in ((x[0] + x[1]) / 2, (x[6] + x[7]) / 2):
        ax.axvline(xx, color="#d9d9d9", lw=0.8, zorder=1)
    e = np.array([[R[k][key]["est"], *R[k][key]["ci"]] for k, _ in DEC])
    m, lo, hi = np.exp(e[:, 0]), np.exp(e[:, 1]), np.exp(e[:, 2])
    ax.errorbar(x, m, yerr=[m - lo, hi - m], fmt=mk, color=c, mfc=c if filled else "white", mec=c, mew=1.3,
                ms=6 if mk != "D" else 5.2, lw=1.1, capsize=2.5, zorder=3)
    ax.set_title(f"{tag}  {title}", loc="left", fontweight="bold", fontsize=9.5, pad=20)
    for name, idx in GROUPS:
        ax.text(x[idx].mean(), 1.31, name, ha="center", va="bottom", fontsize=8, color="#555555")
    ax.set_yscale("log"); ax.minorticks_off()
    ax.set_yticks([0.5, 0.6, 0.7, 0.8, 1, 1.2], ["0.5", "0.6", "0.7", "0.8", "1", "1.2"])
    ax.set_ylim(0.42, 1.3)
    ax.set_xlim(x[0] - 0.6, x[-1] + 0.5)
for ax in axs[1]:
    ax.set_xticks(x, [d[1] for d in DEC], fontsize=7.5)
    ax.tick_params(axis="x", length=0)
for ax in axs[:, 0]:
    ax.set_ylabel("Odds ratio per SD (log scale)")
fig.tight_layout(h_pad=1.6, w_pad=1.5)
fig.savefig("output/Fig6.png", dpi=300, bbox_inches="tight")
fig.savefig("output/Fig6.pdf", bbox_inches="tight")
