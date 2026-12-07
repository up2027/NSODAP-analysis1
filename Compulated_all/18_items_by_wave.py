# Principal components of the eight concern items in each wave.
# Input: data/NSODAP2012.xlsx, data/NSODAP2019.xlsx; output/raw2025.pkl, output/analysis.pkl (01_build_data.py);
# NSODAP 2012, 2019 and 2025 public-use files 
# Output: output/18_items_by_wave.xlsx, output/items_by_wave.pkl

import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
d = pd.read_pickle("output/analysis.pkl")
NAMES = ["doc_less", "burial", "disfig", "no_funeral", "sys_unfair", "poor_less", "doc_not_all", "minority_less"]


def num(x):
    x = pd.to_numeric(x, errors="coerce")
    return x.where(x.between(1, 4))


# 2012: 4 = strongly agree
r = pd.read_excel("data/NSODAP2012.xlsx", usecols=["Q16G", "Q12A", "Q16B", "Q22F", "Q16M", "Q22A", "Q22B", "Q16A"])
a = pd.DataFrame({"doc_less": num(r.Q16G), "burial": num(r.Q12A), "disfig": num(r.Q16B), "no_funeral": num(r.Q22F),
                  "sys_unfair": 5 - num(r.Q16M), "poor_less": 5 - num(r.Q22A), "doc_not_all": 5 - num(r.Q22B),
                  "minority_less": num(r.Q16A)})
# 2019: 1 = strongly agree
r = pd.read_excel("data/NSODAP2019.xlsx", usecols=["Q16G", "Q12A", "Q16B", "Q22E", "Q16K", "Q22A", "Q22B", "Q16A"])
b = pd.DataFrame({"doc_less": 5 - num(r.Q16G), "burial": 5 - num(r.Q12A), "disfig": 5 - num(r.Q16B),
                  "no_funeral": 5 - num(r.Q22E), "sys_unfair": num(r.Q16K), "poor_less": num(r.Q22A),
                  "doc_not_all": num(r.Q22B), "minority_less": 5 - num(r.Q16A)})
# 2025: text responses
M = {"Strongly Agree": 4, "Somewhat Agree": 3, "Somewhat Disagree": 2, "Strongly Disagree": 1}
r = pd.read_pickle("output/raw2025.pkl")


def item(code):
    c = [c for c in r.columns if str(c).startswith(code + ".") and str(c).endswith("Agreement")][0]
    return r[c].map(M).values


c = pd.DataFrame({"doc_less": item("Q12L"), "burial": item("Q12A"), "disfig": item("Q12J"), "no_funeral": item("Q12R"),
                  "sys_unfair": 5 - item("Q12N"), "poor_less": 5 - item("Q12O"), "doc_not_all": 5 - item("Q12P"),
                  "minority_less": item("Q12I")})
it = pd.concat([a, b, c], ignore_index=True)
assert len(it) == len(d)
it[["year", "race_nh", "wt"]] = d[["year", "race_nh", "wt"]].values
it.to_pickle("output/items_by_wave.pkl")


def varimax(P, n=200):
    p, k = P.shape; R = np.eye(k)
    for _ in range(n):
        Lr = P @ R
        u, s, vt = np.linalg.svd(P.T @ (Lr ** 3 - Lr @ np.diag((Lr ** 2).sum(0)) / p))
        R = u @ vt
    return P @ R


def pca(C, k):
    e, v = np.linalg.eigh(C.values)
    L = pd.DataFrame(varimax(v[:, ::-1][:, :k] * np.sqrt(e[::-1][:k])), index=C.index, columns=[f"PC{i+1}" for i in range(k)])
    return e[::-1], L * np.sign(L.loc[L.abs().idxmax()].values.diagonal())


with pd.ExcelWriter("output/18_items_by_wave.xlsx") as xw:
    for y in [2012, 2019, 2025]:
        s = it[(it.year == y) & it.race_nh.isin(["White", "Black"])]
        C = pd.DataFrame({p: {q: s[[p, q]].dropna().corr().iloc[0, 1] for q in NAMES} for p in NAMES})
        ev, L3 = pca(C, 3)
        _, L2 = pca(C, 2)
        n = int(s[NAMES].notna().all(axis=1).sum())
        print(y, "complete n", n, "eigenvalues", np.round(ev, 2)); print(L3.round(2).to_string()); print(L2.round(2).to_string())
        C.round(2).to_excel(xw, sheet_name=f"corr_{y}")
        L3.round(2).assign(eigenvalue=np.nan).to_excel(xw, sheet_name=f"loadings3_{y}")
        L2.round(2).to_excel(xw, sheet_name=f"loadings2_{y}")
        pd.DataFrame({"eigenvalue": np.round(ev, 2), "n_complete": n}).to_excel(xw, sheet_name=f"eigen_{y}", index=False)
