# Wording check in each wave: agreement tendency removed from each item.
# Input: data/NSODAP2012.xlsx, data/NSODAP2019.xlsx; output/raw2025.pkl, output/analysis.pkl (01_build_data.py),
# output/items_by_wave.pkl; NSODAP 2012, 2019 and 2025 public-use files
# Output: output/25_wording_check_by_wave.xlsx


import numpy as np, pandas as pd, statsmodels.api as sm, warnings
warnings.filterwarnings("ignore")
d = pd.read_pickle("output/analysis.pkl").reset_index(drop=True)
it = pd.read_pickle("output/items_by_wave.pkl").reset_index(drop=True)
NAMES = ["doc_less", "burial", "disfig", "no_funeral", "sys_unfair", "poor_less", "doc_not_all", "minority_less"]


def num(x):
    x = pd.to_numeric(x, errors="coerce")
    return x.where(x.between(1, 4))


# agreement scored 1-4, higher = agree; statements: transplants benefit recipients, donation allows something positive,
# donor families pay extra medical bills, donation is against my religion
r = pd.read_excel("data/NSODAP2012.xlsx", usecols=["Q12D", "Q12E", "Q16D", "Q22D"])  # 4 = strongly agree
a = r.apply(num)
r = pd.read_excel("data/NSODAP2019.xlsx", usecols=["Q12D", "Q12E", "Q16D", "Q22D"])  # 1 = strongly agree
b = 5 - r.apply(num)
M = {"Strongly Agree": 4, "Somewhat Agree": 3, "Somewhat Disagree": 2, "Strongly Disagree": 1}
r = pd.read_pickle("output/raw2025.pkl")
c = pd.DataFrame({k: r[[x for x in r.columns if str(x).startswith(k + ".") and str(x).endswith("Agreement")][0]].map(M).values
                  for k in ["Q12D", "Q12E", "Q12K", "Q12Q"]})
acq = np.concatenate([x.mean(axis=1, skipna=False).values for x in (a, b, c)])
assert len(acq) == len(d) == len(it)
d = d.join(it[NAMES]).assign(acq=acq)


def varimax(P, n=200):
    p, k = P.shape; R = np.eye(k)
    for _ in range(n):
        Lr = P @ R
        u, s, vt = np.linalg.svd(P.T @ (Lr ** 3 - Lr @ np.diag((Lr ** 2).sum(0)) / p))
        R = u @ vt
    return P @ R


def pca3(C):
    e, v = np.linalg.eigh(C.values)
    L = pd.DataFrame(varimax(v[:, ::-1][:, :3] * np.sqrt(e[::-1][:3])), index=C.index, columns=["PC1", "PC2", "PC3"])
    return L * np.sign(L.loc[L.abs().idxmax()].values.diagonal())


def khb(s, extra):
    X = pd.concat([s[["black", "female"] + extra], pd.get_dummies(s.age.astype(int), prefix="a", drop_first=True, dtype=float),
                   pd.get_dummies(s.edu.astype(int), prefix="e", drop_first=True, dtype=float)], axis=1)
    X = sm.add_constant(X); w, y = s.wt_norm.values, s.registered.values; res, a = {}, {}
    for m in ["bodyint", "doc4", "unfair"]:
        f = sm.WLS(s[m].values, X, weights=w).fit(); res[m], a[m] = s[m].values - f.fittedvalues, f.params["black"]
    full = sm.GLM(y, X.assign(**{m: s[m].values for m in res}), family=sm.families.Binomial(), var_weights=w).fit().params
    red = sm.GLM(y, X.assign(**res), family=sm.families.Binomial(), var_weights=w).fit().params
    return {m: 100 * a[m] * full[m] / red["black"] for m in res}


rows, load = [], []
for y in [2012, 2019, 2025]:
    bw = d[(d.year == y) & d.race_nh.isin(["White", "Black"])].copy()
    ok = bw[NAMES].notna().all(axis=1) & bw.acq.notna()
    raw = bw.loc[ok, NAMES]
    Z = sm.add_constant(bw.loc[ok, "acq"].values)
    par = raw.apply(lambda v: v - sm.OLS(v.values, Z).fit().fittedvalues)
    C0, C1 = raw.corr(), par.corr()
    L0, L1 = pca3(C0), pca3(C1)
    s = bw.assign(unfair=5 - bw.fair4, black=(bw.race_nh == "Black").astype(float))
    s = s.dropna(subset=["registered", "bodyint", "doc4", "unfair", "age", "edu", "female", "acq"]).reset_index(drop=True)
    k0, k1 = khb(s, []), khb(s, ["acq"])
    row = {"wave": y, "n items": int(ok.sum())}
    for o in ["burial", "disfig", "sys_unfair"]:
        row[f"r physician-{o}, before"] = round(C0.loc["doc_less", o], 2)
        row[f"r physician-{o}, after"] = round(C1.loc["doc_less", o], 2)
    row["n decomposition"] = len(s)
    for m, lab in [("bodyint", "bodily integrity"), ("doc4", "physician mistrust"), ("unfair", "system distrust")]:
        row[f"share {lab}, without index"] = round(k0[m], 1)
        row[f"share {lab}, with index"] = round(k1[m], 1)
    rows.append(row)
    load.append(pd.concat({"before": L0.loc["doc_less"], "after": L1.loc["doc_less"]}).rename(y))
out = pd.DataFrame(rows)
LD = pd.DataFrame(load).round(2)
print(out.T.to_string()); print(LD.to_string())
with pd.ExcelWriter("output/25_wording_check_by_wave.xlsx") as xw:
    out.to_excel(xw, sheet_name="wording_check", index=False)
    LD.to_excel(xw, sheet_name="physician_item_loadings")
