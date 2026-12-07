# Exploratory factor analysis of the eight concern items in each wave.
# Input: data/NSODAP2012.xlsx, data/NSODAP2019.xlsx, data/NSODAP2025.xlsx; output/analysis.pkl (01_build_data.py);
# NSODAP 2012, 2019 and 2025 public-use files
# Output: output/28_efa_by_wave.xlsx

import numpy as np, pandas as pd, warnings
from sklearn.decomposition import FactorAnalysis
from factor_analyzer.rotator import Rotator
warnings.filterwarnings("ignore")
d = pd.read_pickle("output/analysis.pkl")
M25 = {"Strongly Agree": 4, "Somewhat Agree": 3, "Somewhat Disagree": 2, "Strongly Disagree": 1}
CODES = {  # item: (2012, 2019, 2025 code, scored as disagreement)
    "doc_less": ("Q16G", "Q16G", "Q12L", False), "burial": ("Q12A", "Q12A", "Q12A", False),
    "disfig": ("Q16B", "Q16B", "Q12J", False), "no_funeral": ("Q22F", "Q22E", "Q12R", False),
    "sys_unfair": ("Q16M", "Q16K", "Q12N", True), "poor_less": ("Q22A", "Q22A", "Q12O", True),
    "doc_not_all": ("Q22B", "Q22B", "Q12P", True), "minority_less": ("Q16A", "Q16A", "Q12I", False),
}
NAMES = list(CODES)


def agreement(r, y, code):
    if y == 2025:
        c = [c for c in r.columns if str(c).startswith(code + ".") and str(c).endswith("Agreement")][0]
        return r[c].map(M25)
    x = pd.to_numeric(r[code], errors="coerce").where(lambda v: v.between(1, 4))
    return x if y == 2012 else 5 - x  # 2012: 4 = strongly agree; 2019: 1 = strongly agree


ROWS, FIT = [], []
for y, j in [(2012, 0), (2019, 1), (2025, 2)]:
    r = pd.read_excel(f"data/NSODAP{y}.xlsx")
    a = d[d.year == y].reset_index(drop=True)
    assert len(a) == len(r)
    X = pd.DataFrame({k: (5 - agreement(r, y, v[j])) if v[3] else agreement(r, y, v[j]) for k, v in CODES.items()})
    X = X[a.race_nh.isin(["White", "Black"]).values].dropna()
    for k in [3, 2]:
        Z = (X - X.mean()) / X.std(ddof=0)
        fa = FactorAnalysis(n_components=k, max_iter=5000, tol=1e-8, random_state=0).fit(Z.values)
        rot = Rotator(method="oblimin")
        Lr = rot.fit_transform(fa.components_.T)
        L = pd.DataFrame(Lr, index=NAMES, columns=[f"F{i + 1}" for i in range(k)])
        L = L * np.sign(L.loc[L.abs().idxmax()].values.diagonal())
        for item, row in L.iterrows():
            ROWS.append({"wave": y, "factors": k, "n": len(X), "item": item, **row.round(2).to_dict(),
                         "primary": row.abs().idxmax()})
        phi = getattr(rot, "phi_", None)
        FIT.append({"wave": y, "factors": k, "n": len(X),
                    "factor correlations": None if phi is None else np.round(phi, 2).tolist(),
                    "eigenvalues of correlation matrix": np.round(np.linalg.eigvalsh(X.corr().values)[::-1], 2).tolist()})
L = pd.DataFrame(ROWS)
print(L.to_string(index=False))
print(pd.DataFrame(FIT).to_string(index=False))
with pd.ExcelWriter("output/28_efa_by_wave.xlsx") as xw:
    L.to_excel(xw, sheet_name="loadings", index=False)
    pd.DataFrame(FIT).to_excel(xw, sheet_name="factor_correlations", index=False)
