# Registration contrasts by education and income, by wave.
# Input: output/analysis.pkl (01_build_data.py); NSODAP 2012, 2019 and 2025 public-use files
# Output: output/27_education_income_contrasts.xlsx


import math
import numpy as np
import pandas as pd


def wp(x, w):
    m = x.notna()
    x, w = x[m], w[m]
    p = np.average(x, weights=w)
    ne = w.sum() ** 2 / (w ** 2).sum()
    return p, p * (1 - p) / ne, int(len(x))


d = pd.read_pickle("output/analysis.pkl")
bw = d[d.race_nh.isin(["White", "Black"])]
rows = []
for y in (2012, 2019, 2025):
    s = bw[bw.year == y]
    W, Bk = s[s.race_nh == "White"], s[s.race_nh == "Black"]
    for lab, a, b in [("Black postgraduate minus White high school or less", Bk[Bk.edu == 4], W[W.edu == 1]),
                      ("Black income >= $75k minus White income < $20k", Bk[Bk.inc4 == 4], W[W.inc4 == 1])]:
        pa, va, na = wp(a.registered, a.wt)
        pb, vb, nb = wp(b.registered, b.wt)
        diff, se = pa - pb, math.sqrt(va + vb)
        z = diff / se
        p = math.erfc(abs(z) / math.sqrt(2))
        rows.append({"wave": y, "contrast": lab, "black_pct": 100 * pa, "n_black": na, "white_pct": 100 * pb,
                     "n_white": nb, "difference": 100 * diff, "ci_low": 100 * (diff - 1.96 * se),
                     "ci_high": 100 * (diff + 1.96 * se), "z": z, "p": p})
out = pd.DataFrame(rows)
print(out.round(3).to_string())
out.round(3).to_excel("output/27_education_income_contrasts.xlsx", index=False)
