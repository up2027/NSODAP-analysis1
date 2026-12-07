# Two-group confirmatory factor analysis of seven 2025 items: measurement invariance.
# Input: output/raw2025.pkl, output/analysis.pkl (01_build_data.py); NSODAP 2012, 2019 and 2025 public-use files
# Output: output/08_invariance_2025.xlsx

import warnings
import numpy as np
import pandas as pd
from scipy.optimize import minimize

warnings.filterwarnings("ignore")
M = {"Strongly Agree": 4, "Somewhat Agree": 3, "Somewhat Disagree": 2, "Strongly Disagree": 1}
r = pd.read_pickle("output/raw2025.pkl")
d = pd.read_pickle("output/analysis.pkl")
d = d[d.year == 2025].reset_index(drop=True)
assert len(d) == len(r)


def item(code):
    c = [c for c in r.columns if str(c).startswith(code + ".") and str(c).endswith("Agreement")][0]
    return r[c].map(M).values


ITEMS = {"doc_less": item("Q12L"), "burial": item("Q12A"), "disfig": item("Q12J"), "no_funeral": item("Q12R"),
         "doc_not_all": 5 - item("Q12P"), "sys_unfair": 5 - item("Q12N"), "poor_less": 5 - item("Q12O")}
for k, v in ITEMS.items():
    d[k] = v
NAMES = list(ITEMS)
P = len(NAMES)
FACTOR = np.array([0, 0, 0, 0, 1, 1, 1])
RCOV = (0, 4)  # doc_less with doc_not_all
GROUPS = ["White", "Black"]
bw = d[d.race_nh.isin(GROUPS)].dropna(subset=NAMES).reset_index(drop=True)


def moments(s):
    w = s.wt.values / s.wt.mean()
    X = s[NAMES].values
    return np.average(X, axis=0, weights=w), np.cov(X.T, aweights=w, bias=True), len(s)


MOM = {g: moments(bw[bw.race_nh == g]) for g in GROUPS}
N = sum(MOM[g][2] for g in GROUPS)


class Spec:
    # level: configural, metric or scalar; free: indices of intercepts free in the Black group (partial scalar)
    def __init__(self, level, free=()):
        self.level, self.free = level, tuple(free)
        self.names = []
        shared_L = level in ("metric", "scalar")
        shared_nu = level == "scalar"
        if shared_L:
            self.names += [("L", None, j) for j in range(P)]
        if shared_nu:
            self.names += [("nu", None, j) for j in range(P)]
        for g in GROUPS:
            if not shared_L:
                self.names += [("L", g, j) for j in range(P)]
            if not shared_nu:
                self.names += [("nu", g, j) for j in range(P)]
            elif g == "Black":
                self.names += [("nu", g, j) for j in self.free]
            self.names += [("th", g, j) for j in range(P)]
            self.names += [("rho", g, 0), ("rc", g, 0)]
            if g == "Black" and level != "configural":
                self.names += [("var", g, 0), ("var", g, 1)]
            if g == "Black" and level == "scalar":
                self.names += [("kap", g, 0), ("kap", g, 1)]

    def unpack(self, x):
        v = dict(zip(self.names, x))
        out = {}
        for g in GROUPS:
            gl = None if self.level in ("metric", "scalar") else g
            L = np.zeros((P, 2))
            for j in range(P):
                L[j, FACTOR[j]] = v[("L", gl, j)]
            nu = np.array([v.get(("nu", g, j), v.get(("nu", None, j))) for j in range(P)])
            Th = np.diag(np.exp([v[("th", g, j)] for j in range(P)]))
            a, b = RCOV
            Th[a, b] = Th[b, a] = np.tanh(v[("rc", g, 0)]) * np.sqrt(Th[a, a] * Th[b, b])
            vr = [np.exp(v[("var", g, 0)]), np.exp(v[("var", g, 1)])] if ("var", g, 0) in v else [1.0, 1.0]
            c = np.tanh(v[("rho", g, 0)]) * np.sqrt(vr[0] * vr[1])
            Phi = np.array([[vr[0], c], [c, vr[1]]])
            kap = np.array([v.get(("kap", g, k), 0.0) for k in range(2)])
            out[g] = (L, nu, Th, Phi, kap)
        return out

    def start(self):
        m0 = (MOM["White"][0] + MOM["Black"][0]) / 2
        s = []
        for kind, g, j in self.names:
            s.append({"L": 0.5, "nu": (MOM[g][0][j] if g else m0[j]), "th": np.log(0.5 * MOM[g or "White"][1][j, j]),
                      "rho": 0.1, "rc": 0.1, "var": 0.0, "kap": 0.0}[kind])
        return np.array(s)


def fml(x, spec):
    f = 0.0
    for g, (L, nu, Th, Phi, kap) in spec.unpack(x).items():
        m, S, n = MOM[g]
        Sig = L @ Phi @ L.T + Th
        sign, ld = np.linalg.slogdet(Sig)
        if sign <= 0:
            return 1e10
        Si = np.linalg.inv(Sig)
        dm = m - (nu + L @ kap)
        f += n * (ld + np.trace(S @ Si) - np.linalg.slogdet(S)[1] - P + dm @ Si @ dm)
    return f


def fit(level, free=()):
    spec = Spec(level, free)
    res = minimize(fml, spec.start(), args=(spec,), method="L-BFGS-B", options={"maxiter": 50000, "maxfun": 500000})
    res = minimize(fml, res.x, args=(spec,), method="BFGS", options={"maxiter": 10000})
    df = len(GROUPS) * (P * (P + 1) // 2 + P) - len(spec.names)
    return spec, res, res.fun, df


cb = sum(MOM[g][2] * (np.sum(np.log(np.diag(MOM[g][1]))) - np.linalg.slogdet(MOM[g][1])[1]) for g in GROUPS)
dfb = len(GROUPS) * P * (P - 1) // 2


def indices(chi2, df):
    cfi = 1 - max(chi2 - df, 0) / max(cb - dfb, chi2 - df)
    rmsea = np.sqrt(len(GROUPS)) * np.sqrt(max(chi2 - df, 0) / (df * (N - 1)))
    return round(cfi, 3), round(rmsea, 3)


rows, fits = [], {}
for level in ["configural", "metric", "scalar"]:
    spec, res, chi2, df = fit(level)
    fits[level] = (spec, res)
    rows.append({"model": level, "chi2": round(chi2, 1), "df": df, **dict(zip(["CFI", "RMSEA"], indices(chi2, df)))})

# Partial scalar model: free Black-group intercepts one at a time (largest improvement first) until CFI is within
# 0.01 of the metric model
free = []
cur = rows[-1]
while rows[1]["CFI"] - cur["CFI"] > 0.01 and len(free) < 3:
    best = min((fit("scalar", free + [j]) + (j,) for j in range(P) if j not in free), key=lambda t: t[2])
    free.append(best[4])
    fits["partial"] = (best[0], best[1])
    cur = {"model": "partial scalar (free intercept: " + ", ".join(NAMES[k] for k in free) + ")", "chi2": round(best[2], 1),
           "df": best[3], **dict(zip(["CFI", "RMSEA"], indices(best[2], best[3])))}
    rows.append(cur)
FIT = pd.DataFrame(rows)

# Standardized loadings by group (metric model: loadings equal in unstandardized form)
spec, res = fits["configural"]
LOAD = {}
for g, (L, nu, Th, Phi, kap) in spec.unpack(res.x).items():
    sd = np.sqrt(np.diag(L @ Phi @ L.T + Th))
    for k, lab in enumerate(["own body and care", "institutional fairness"]):
        LOAD[f"{g}: {lab}"] = np.where(FACTOR == k, L[:, k] * np.sqrt(Phi[k, k]) / sd, np.nan)
    LOAD[f"{g}: factor correlation"] = Phi[0, 1] / np.sqrt(Phi[0, 0] * Phi[1, 1])
LOAD = pd.DataFrame(LOAD, index=NAMES).round(2)

# Latent mean differences, Black minus White, in White SD units (final scalar or partial scalar model)
final = "partial" if "partial" in fits else "scalar"
spec, res = fits[final]
pr = spec.unpack(res.x)
MEANS = pd.DataFrame({"factor": ["own body and care", "institutional fairness"],
                      "Black minus White (White SD units)": [round(pr["Black"][4][k] / np.sqrt(pr["White"][3][k, k]), 2) for k in range(2)],
                      "model": final})
print(FIT.to_string(index=False)); print(LOAD.to_string()); print(MEANS.to_string(index=False))
print("n:", {g: MOM[g][2] for g in GROUPS})

# Save
with pd.ExcelWriter("output/08_invariance_2025.xlsx") as xw:
    FIT.to_excel(xw, sheet_name="fit", index=False)
    LOAD.to_excel(xw, sheet_name="std_loadings_configural")
    MEANS.to_excel(xw, sheet_name="latent_means", index=False)
