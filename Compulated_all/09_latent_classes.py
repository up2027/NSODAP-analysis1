# Latent classes of the four concern items, three waves pooled.
# Input: output/analysis.pkl (01_build_data.py); NSODAP 2012, 2019 and 2025 public-use files
# Output: output/09_latent_classes.xlsx

import warnings
import numpy as np
import pandas as pd
from stepmix.stepmix import StepMix

warnings.filterwarnings("ignore")
d = pd.read_pickle("output/analysis.pkl")
d["unfair"] = 5 - d["fair4"]
ITEMS = ["doc4", "unfair", "burial4", "disfig4"]
s = d[d.race_nh.isin(["White", "Black"])].dropna(subset=ITEMS + ["registered"]).reset_index(drop=True)
s["black"] = (s.race_nh == "Black").astype(float)
X = (s[ITEMS].astype(int) - 1).values  # categories 0-3
w = s.wt_norm.values

fits, crit = {}, []
for k in range(1, 7):
    m = StepMix(n_components=k, measurement="categorical", n_init=10, max_iter=2000, random_state=2026, progress_bar=0, verbose=0)
    m.fit(X, sample_weight=w)
    ll = m.score(X, sample_weight=w) * w.sum()
    npar = k - 1 + k * len(ITEMS) * 3
    bic = -2 * ll + npar * np.log(len(X))
    post = m.predict_proba(X)
    ent = 1 - (-(post * np.log(np.clip(post, 1e-12, 1))).sum()) / (len(X) * np.log(k)) if k > 1 else np.nan
    crit.append({"classes": k, "log_likelihood": round(ll, 1), "parameters": npar, "BIC": round(bic, 1), "entropy": round(ent, 3)})
    fits[k] = m
CRIT = pd.DataFrame(crit)
rel = -CRIT.BIC.diff().shift(-1) / CRIT.BIC
K = int(CRIT.loc[(rel < 0.005).idxmax(), "classes"])
CRIT["BIC drop to next model %"] = (100 * rel).round(2)

m = fits[K]
post = m.predict_proba(X)
s["cls"] = post.argmax(1)
# Item means by class (expected score 1-4) for labelling
prof = pd.DataFrame({it: [np.average(s[it], weights=post[:, c] * w) for c in range(K)] for it in ITEMS})
order = prof.sum(axis=1).sort_values().index  # classes ordered by overall concern
relabel = {old: new for new, old in enumerate(order)}
post = post[:, order]
s["cls"] = s["cls"].map(relabel)
prof = prof.loc[order].reset_index(drop=True)

rows = []
for c in range(K):
    pw = post[:, c] * w
    r = {"class": c + 1, **{f"mean {it}": round(prof.loc[c, it], 2) for it in ITEMS}}
    for g, lab in [(0.0, "White"), (1.0, "Black")]:
        mg = s.black.values == g
        r[f"share {lab} %"] = round(100 * pw[mg].sum() / w[mg].sum(), 1)
        r[f"registered {lab} %"] = round(100 * np.average(s.registered.values[mg], weights=pw[mg]), 1)
        nr = mg & (s.registered.values == 0) & s.optout.notna().values
        r[f"opt-out among non-registrants {lab} %"] = round(100 * np.average(s.optout.values[nr], weights=pw[nr]), 1)
    rows.append(r)
CLS = pd.DataFrame(rows)

# Registration gap if Black respondents had the White class distribution (registration within class as observed)
reg_b = np.array([np.average(s.registered[s.black == 1], weights=(post[:, c] * w)[s.black == 1]) for c in range(K)])
share_w = np.array([(post[:, c] * w)[s.black == 0].sum() / w[s.black == 0].sum() for c in range(K)])
share_b = np.array([(post[:, c] * w)[s.black == 1].sum() / w[s.black == 1].sum() for c in range(K)])
obs_b = (reg_b * share_b).sum()
cf_b = (reg_b * share_w).sum()
obs_w = np.average(s.registered[s.black == 0], weights=w[s.black == 0])
COMPO = pd.DataFrame([{"White registered %": round(100 * obs_w, 1), "Black registered %": round(100 * obs_b, 1),
                       "Black registered with White class distribution %": round(100 * cf_b, 1),
                       "share of gap from class composition %": round(100 * (cf_b - obs_b) / (obs_w - obs_b), 1)}])
print(CRIT.to_string(index=False)); print(f"chosen: {K}"); print(CLS.to_string(index=False)); print(COMPO.to_string(index=False))
print("n:", int((s.black == 0).sum()), int((s.black == 1).sum()))

# Save
with pd.ExcelWriter("output/09_latent_classes.xlsx") as xw:
    CRIT.to_excel(xw, sheet_name="model_selection", index=False)
    CLS.to_excel(xw, sheet_name="classes", index=False)
    COMPO.to_excel(xw, sheet_name="composition", index=False)
