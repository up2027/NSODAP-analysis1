# Minority-patients item as a fourth concern, by wave (Table S15).
# Input: data/NSODAP2012.xlsx, data/NSODAP2019.xlsx, data/NSODAP2025.xlsx; output/analysis.pkl (01_build_data.py);
# NSODAP 2012, 2019 and 2025 public-use files (HRSA, https://data.hrsa.gov/topics/health-
# systems/organ_donation_opinion_survey-data).
# Output: output/15_minority_item_by_wave.xlsx
import numpy as np, pandas as pd, statsmodels.api as sm, warnings
warnings.filterwarnings("ignore")
TXT4 = {"Strongly Agree": 1, "Somewhat Agree": 2, "Somewhat Disagree": 3, "Strongly Disagree": 4}


def agree(x, coded_4_agree):
    x = pd.to_numeric(x, errors="coerce"); x = x.where(x.between(1, 4))
    return x if coded_4_agree else 5 - x


r12 = pd.read_excel("data/NSODAP2012.xlsx", usecols=["Q16A"])
r19 = pd.read_excel("data/NSODAP2019.xlsx", usecols=["Q16A"])
r25 = pd.read_excel("data/NSODAP2025.xlsx")
c25 = [c for c in r25.columns if str(c).startswith("Q12I.")][0]
minority = pd.concat([agree(r12.Q16A, True), agree(r19.Q16A, False), 5 - r25[c25].map(TXT4)], ignore_index=True)
d = pd.read_pickle("output/analysis.pkl")
assert len(d) == len(minority)
d["minority_less"] = minority.values  # higher = more agreement
d = d[d.race_nh.isin(["White", "Black"])].assign(unfair=lambda x: 5 - x.fair4, black=lambda x: (x.race_nh == "Black").astype(float))
CON = ["bodyint", "doc4", "unfair", "minority_less"]


def design(s):
    X = pd.concat([s[["black", "female"]], pd.get_dummies(s.age.astype(int), prefix="a", drop_first=True, dtype=float),
                   pd.get_dummies(s.edu.astype(int), prefix="e", drop_first=True, dtype=float)], axis=1)
    if s.year.nunique() > 1:
        X = pd.concat([X, pd.get_dummies(s.year, prefix="y", drop_first=True, dtype=float)], axis=1)
    return sm.add_constant(X)


def khb(s, ms):
    X = design(s); w, y = s.wt_norm.values, s.registered.values; res, a = {}, {}
    for m in ms:
        f = sm.WLS(s[m].values, X, weights=w).fit(); res[m], a[m] = s[m].values - f.fittedvalues, f.params["black"]
    full = sm.GLM(y, X.assign(**{m: s[m].values for m in res}), family=sm.families.Binomial(), var_weights=w).fit().params
    red = sm.GLM(y, X.assign(**res), family=sm.families.Binomial(), var_weights=w).fit().params
    return {m: 100 * a[m] * full[m] / red["black"] for m in res}


rng = np.random.default_rng(2025)
SH, OR = [], []
for lab, yrs in {"2012": [2012], "2019": [2019], "2025": [2025], "2019 and 2025": [2019, 2025]}.items():
    g = d[d.year.isin(yrs)].dropna(subset=["registered", "age", "edu", "female"] + CON).reset_index(drop=True)
    for spec, ms in {"minority item alone": ["minority_less"], "four concerns": CON}.items():
        est = khb(g, ms)
        bs = [khb(g.iloc[np.concatenate([rng.choice(np.where(g.black == b)[0], int((g.black == b).sum())) for b in (0, 1)])]
                  .reset_index(drop=True), ms) for _ in range(300)]
        for m in ms:
            v = [b[m] for b in bs]
            SH.append({"sample": lab, "n": len(g), "model": spec, "concern": m, "share_pct": round(est[m], 1),
                       "ci_low": round(np.quantile(v, .025), 1), "ci_high": round(np.quantile(v, .975), 1)})
    X = design(g)
    for m in CON:
        X["z_" + m] = (g[m] - g[m].mean()) / g[m].std()
    f = sm.GLM(g.registered, X, family=sm.families.Binomial(), var_weights=g.wt_norm).fit(cov_type="HC1")
    ci = f.conf_int()
    for m in CON:
        z = (g[m] - np.average(g[m], weights=g.wt)) / np.sqrt(np.cov(g[m], aweights=g.wt))
        OR.append({"sample": lab, "n": len(g), "concern": m,
                   "black_minus_white_sd": round(np.average(z[g.black == 1], weights=g.wt[g.black == 1]) -
                                                 np.average(z[g.black == 0], weights=g.wt[g.black == 0]), 2),
                   "or_per_sd": round(np.exp(f.params["z_" + m]), 2),
                   "ci_low": round(np.exp(ci.loc["z_" + m, 0]), 2), "ci_high": round(np.exp(ci.loc["z_" + m, 1]), 2)})
SH, OR = pd.DataFrame(SH), pd.DataFrame(OR)
print(OR.to_string(index=False)); print(SH.to_string(index=False))
with pd.ExcelWriter("output/15_minority_item_by_wave.xlsx") as xw:
    OR.to_excel(xw, sheet_name="difference_and_or", index=False)
    SH.to_excel(xw, sheet_name="khb_shares", index=False)
