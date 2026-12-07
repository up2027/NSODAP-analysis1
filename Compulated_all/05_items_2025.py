# 2025 concern items: correlations, components, wording check, minority-patients item, extended decomposition.
# Input: output/raw2025.pkl, output/analysis.pkl (01_build_data.py); NSODAP 2012, 2019 and 2025 public-use files
# Output: output/05_items_2025.xlsx

import numpy as np, pandas as pd, statsmodels.api as sm, warnings
warnings.filterwarnings("ignore")
M = {"Strongly Agree": 4, "Somewhat Agree": 3, "Somewhat Disagree": 2, "Strongly Disagree": 1}
r = pd.read_pickle("output/raw2025.pkl")
d = pd.read_pickle("output/analysis.pkl")
d = d[d.year == 2025].reset_index(drop=True)
assert len(d) == len(r)


def item(code):
    c = [c for c in r.columns if str(c).startswith(code + ".") and str(c).endswith("Agreement")][0]
    return r[c].map(M).values


ITEMS = {  # higher values = more concern
    "doc_less": item("Q12L"), "doc_not_all": 5 - item("Q12P"), "sys_unfair": 5 - item("Q12N"),
    "poor_less": 5 - item("Q12O"), "minority_less": item("Q12I"),
    "burial": item("Q12A"), "disfig": item("Q12J"), "no_funeral": item("Q12R"),
}
for k, v in ITEMS.items():
    d[k] = v
out = []
bw = d[d.race_nh.isin(["White", "Black"])].copy()
names = list(ITEMS)
C = pd.DataFrame({a: {b: bw[[a, b]].dropna().corr().iloc[0, 1] for b in names} for a in names})
out.append("Item correlations, 2025, Black + White (unweighted Pearson):\n" + C.round(2).to_string())

# Principal components with varimax rotation
def varimax(P, it=100):
    p, k = P.shape; R = np.eye(k)
    for _ in range(it):
        Lr = P @ R
        u, s, vt = np.linalg.svd(P.T @ (Lr ** 3 - Lr @ np.diag((Lr ** 2).sum(0)) / p))
        R = u @ vt
    return P @ R


ev, vec = np.linalg.eigh(C.values)
out.append("eigenvalues: " + " ".join(f"{e:.2f}" for e in ev[::-1]))
L = vec[:, ::-1][:, :3] * np.sqrt(ev[::-1][:3])


def pca3(Cm):
    e, v = np.linalg.eigh(Cm.values)
    Lv = pd.DataFrame(varimax(v[:, ::-1][:, :3] * np.sqrt(e[::-1][:3])), index=Cm.index, columns=["PC1", "PC2", "PC3"])
    return e[::-1], Lv * np.sign(Lv.loc[Lv.abs().idxmax()].values.diagonal())


LOAD = pd.DataFrame(varimax(L), index=names, columns=["PC1", "PC2", "PC3"])
LOAD = LOAD * np.sign(LOAD.loc[LOAD.abs().idxmax()].values.diagonal())  # largest loading positive
out.append("3-component varimax loadings:\n" + LOAD.round(2).to_string())


def alpha(cols):
    x = bw[cols].dropna(); k = len(cols)
    return k / (k - 1) * (1 - x.var().sum() / x.sum(axis=1).var())


out.append(f"alpha burial, disfig, no_funeral: {alpha(['burial', 'disfig', 'no_funeral']):.2f}")
# Wording check: remove the tendency to agree from each item (Text S4)
for k, code in {"acq_D": "Q12D", "acq_E": "Q12E", "acq_K": "Q12K", "acq_Q": "Q12Q"}.items():
    d[k] = item(code)
bw = d[d.race_nh.isin(["White", "Black"])].copy()
bw["acq"] = bw[["acq_D", "acq_E", "acq_K", "acq_Q"]].mean(axis=1, skipna=False)  # two items for, two against donation
ok = bw[names].notna().all(axis=1) & bw.acq.notna()
Z = sm.add_constant(bw.loc[ok, "acq"].values)
P = bw.loc[ok, names].apply(lambda c: c - sm.OLS(c.values, Z).fit().fittedvalues)
CA = P.corr()
ev_a, LOAD_A = pca3(CA)
out.append(f"Acquiescence removed (n={ok.sum()}): r of doc_less with other items, raw and partial:\n"
           + pd.DataFrame({"raw": bw.loc[ok, names].corr()["doc_less"], "partial": CA["doc_less"]}).round(2).to_string())
out.append("eigenvalues, acquiescence removed: " + " ".join(f"{e:.2f}" for e in ev_a[:4]))
out.append("loadings, acquiescence removed:\n" + LOAD_A.round(2).to_string())


def khb(s, extra):
    X = pd.concat([s[["black", "female"] + extra], pd.get_dummies(s.age.astype(int), prefix="a", drop_first=True, dtype=float),
                   pd.get_dummies(s.edu.astype(int), prefix="e", drop_first=True, dtype=float)], axis=1)
    X = sm.add_constant(X); w, y = s.wt_norm.values, s.registered.values; res, a = {}, {}
    for m in ["bodyint", "doc4", "unfair"]:
        f = sm.WLS(s[m].values, X, weights=w).fit(); res[m], a[m] = s[m].values - f.fittedvalues, f.params["black"]
    full = sm.GLM(y, X.assign(**{m: s[m].values for m in res}), family=sm.families.Binomial(), var_weights=w).fit().params
    red = sm.GLM(y, X.assign(**res), family=sm.families.Binomial(), var_weights=w).fit().params
    return {m: 100 * a[m] * full[m] / red["black"] for m in res}


s = bw.assign(unfair=5 - bw.fair4, black=(bw.race_nh == "Black").astype(float))
s = s.dropna(subset=["registered", "bodyint", "doc4", "unfair", "age", "edu", "female", "acq"]).reset_index(drop=True)
KA = pd.DataFrame({"without acquiescence": khb(s, []), "with acquiescence": khb(s, ["acq"])})
out.append(f"2025 KHB shares (%), n={len(s)}:\n" + KA.round(1).to_string())


# Minority-patients item as a fourth concern (Table S15)
def khb_set(s, ms):
    X = pd.concat([s[["black", "female"]], pd.get_dummies(s.age.astype(int), prefix="a", drop_first=True, dtype=float),
                   pd.get_dummies(s.edu.astype(int), prefix="e", drop_first=True, dtype=float)], axis=1)
    X = sm.add_constant(X); w, y = s.wt_norm.values, s.registered.values; res, a = {}, {}
    for m in ms:
        f = sm.WLS(s[m].values, X, weights=w).fit(); res[m], a[m] = s[m].values - f.fittedvalues, f.params["black"]
    full = sm.GLM(y, X.assign(**{m: s[m].values for m in res}), family=sm.families.Binomial(), var_weights=w).fit().params
    red = sm.GLM(y, X.assign(**res), family=sm.families.Binomial(), var_weights=w).fit().params
    return {m: 100 * a[m] * full[m] / red["black"] for m in res}


g = bw.assign(unfair=5 - bw.fair4, black=(bw.race_nh == "Black").astype(float))
g = g.dropna(subset=["registered", "bodyint", "doc4", "unfair", "minority_less", "age", "edu", "female"]).reset_index(drop=True)
rng = np.random.default_rng(2025)
SPECS = {"minority alone": ["minority_less"], "four concerns": ["bodyint", "doc4", "unfair", "minority_less"]}
GJ = []
for lab, ms in SPECS.items():
    est = khb_set(g, ms)
    bs = [khb_set(g.iloc[np.concatenate([rng.choice(np.where(g.black == b)[0], int((g.black == b).sum())) for b in (0, 1)])]
                  .reset_index(drop=True), ms) for _ in range(500)]
    for m in ms:
        v = [b[m] for b in bs]
        GJ.append({"model": lab, "concern": m, "share_pct": round(est[m], 1),
                   "ci_low": round(np.quantile(v, .025), 1), "ci_high": round(np.quantile(v, .975), 1)})
GJ = pd.DataFrame(GJ)
diff = {}
for m in ["bodyint", "doc4", "unfair", "minority_less"]:
    z = (g[m] - np.average(g[m], weights=g.wt)) / np.sqrt(np.cov(g[m], aweights=g.wt))
    diff[m] = np.average(z[g.black == 1], weights=g.wt[g.black == 1]) - np.average(z[g.black == 0], weights=g.wt[g.black == 0])
X4 = pd.concat([g[["black", "female"]], pd.get_dummies(g.age.astype(int), prefix="a", drop_first=True, dtype=float),
                pd.get_dummies(g.edu.astype(int), prefix="e", drop_first=True, dtype=float)], axis=1)
for m in ["bodyint", "doc4", "unfair", "minority_less"]:
    X4["z_" + m] = (g[m] - g[m].mean()) / g[m].std()
f4 = sm.GLM(g.registered, sm.add_constant(X4), family=sm.families.Binomial(), var_weights=g.wt_norm).fit(cov_type="HC1")
ORS = pd.DataFrame({"black_minus_white_sd": pd.Series(diff),
                    "or_per_sd": np.exp(f4.params[["z_" + m for m in diff]]).values,
                    "ci_low": np.exp(f4.conf_int().loc[["z_" + m for m in diff], 0]).values,
                    "ci_high": np.exp(f4.conf_int().loc[["z_" + m for m in diff], 1]).values}).round(2)
out.append(f"Minority-patients item, 2025 (n={len(g)}):\n" + GJ.to_string(index=False) + "\n" + ORS.to_string())

# Extended 2025 decomposition with five further measures (Table S23)
A = {"Strongly Agree": 4, "Somewhat Agree": 3, "Somewhat Disagree": 2, "Strongly Disagree": 1}


def col(p):
    return [c for c in r.columns if str(c).startswith(p)][0]


EXTRA = {"religiosity": r[col("Q30.")].map({"Very Important": 4, "Somewhat Important": 3, "Not Very Important": 2,
                                             "Not at all important": 1}),
         "against_religion": r[col("Q12_16")].map(A),
         "family_opposes": 5 - r[col("Q12C.")].map(A),
         "hc_distrust": r[col("Q32.")].map({"Almost all of the time": 1, "Most of the time": 2, "Some of the time": 3,
                                            "Almost none of the time": 4}),
         "uninsured": r[col("QD14.")].map({"Yes": 0, "No": 1})}
e = d.assign(**{k: v.values for k, v in EXTRA.items()})
e = e[e.race_nh.isin(["White", "Black"])].assign(unfair=lambda x: 5 - x.fair4, black=lambda x: (x.race_nh == "Black").astype(float))
CON = ["bodyint", "doc4", "unfair", "minority_less"]
e = e.dropna(subset=["registered", "age", "edu", "female"] + CON + list(EXTRA)).reset_index(drop=True)
EXT = []
for lab, ms in {"four concerns": CON, "four concerns and five further measures": CON + list(EXTRA)}.items():
    est = khb_set(e, ms)
    bs = [khb_set(e.iloc[np.concatenate([rng.choice(np.where(e.black == b)[0], int((e.black == b).sum())) for b in (0, 1)])]
                  .reset_index(drop=True), ms) for _ in range(500)]
    for m in ms + ["total"]:
        v = [sum(b.values()) if m == "total" else b[m] for b in bs]
        EXT.append({"model": lab, "measure": m, "share_pct": round(sum(est.values()) if m == "total" else est[m], 1),
                    "ci_low": round(np.quantile(v, .025), 1), "ci_high": round(np.quantile(v, .975), 1)})
EXT = pd.DataFrame(EXT)
for m in EXTRA:
    z = (e[m] - np.average(e[m], weights=e.wt)) / np.sqrt(np.cov(e[m], aweights=e.wt))
    EXT.loc[len(EXT)] = {"model": "Black minus White (SD)", "measure": m,
                         "share_pct": round(np.average(z[e.black == 1], weights=e.wt[e.black == 1]) -
                                            np.average(z[e.black == 0], weights=e.wt[e.black == 0]), 2), "ci_low": np.nan, "ci_high": np.nan}
out.append(f"Extended decomposition, 2025 (n={len(e)}):\n" + EXT.to_string(index=False))
print("\n".join(out))

# Save
with pd.ExcelWriter("output/05_items_2025.xlsx") as xw:
    C.to_excel(xw, sheet_name="correlations")
    LOAD.to_excel(xw, sheet_name="loadings")
    pd.DataFrame({"eigenvalue": ev[::-1]}).to_excel(xw, sheet_name="eigenvalues", index=False)
    CA.to_excel(xw, sheet_name="correlations_acq_removed")
    LOAD_A.to_excel(xw, sheet_name="loadings_acq_removed")
    KA.to_excel(xw, sheet_name="khb_2025_acquiescence")
    GJ.to_excel(xw, sheet_name="minority_item_shares", index=False)
    ORS.to_excel(xw, sheet_name="minority_item_or")
    EXT.to_excel(xw, sheet_name="extended_decomposition", index=False)
    pd.DataFrame({"result": out[2:]}).to_excel(xw, sheet_name="summary", index=False)
