#!/usr/bin/env python3
"""Demographic baselines (age alone; age + sex) for AD vs CN, and software versions.

Run ON THE POD (it reads subjects_*.csv). Prints and writes ONLY aggregates:
AUCs with bootstrap intervals and ROC curve coordinates of age alone.

    pip install --break-system-packages pandas numpy scikit-learn scipy
    python3 age_sex_baseline.py --manifests DATA/manifests --out clin

Models
  A  age alone, used directly as the score (AD participants are older), no fitting.
  B  logistic regression on age + sex, fitted on ADNI-1 only and applied unchanged to OASIS-1 and NACC
     (the same protocol as the networks).
  C  logistic regression on age + sex, fitted and evaluated inside each external cohort by repeated
     stratified 5-fold cross-validation (a demographic ceiling for that cohort, not a transfer result).
"""
import argparse, os, platform, shutil, subprocess, sys
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--manifests", default="DATA/manifests")
ap.add_argument("--out", default=".")
ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

# ---- versions (for the manuscript's software statement) ------------------------
print("python", sys.version.split()[0], "| platform", platform.platform())
for m in ("numpy", "pandas", "scipy", "sklearn", "torch", "monai", "nibabel", "SimpleITK", "ants"):
    try:
        mod = __import__(m)
        print(m, getattr(mod, "__version__", "?"))
    except Exception:
        print(m, "not installed")
try:
    import torch
    print("cuda available:", torch.cuda.is_available(), "| device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "-")
except Exception:
    pass
if shutil.which("nvidia-smi"):
    print(subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True).stdout.strip())

from scipy.stats import rankdata
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_curve


def auc(y, s):
    y = np.asarray(y); r = rankdata(s)
    n1 = (y == 1).sum(); n0 = len(y) - n1
    return (r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def boot_ci(y, s, B, seed=0):
    rng = np.random.default_rng(seed)
    y = np.asarray(y); s = np.asarray(s)
    pos = np.where(y == 1)[0]; neg = np.where(y == 0)[0]
    v = []
    for _ in range(B):
        i = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        v.append(auc(y[i], s[i]))
    return np.percentile(v, [2.5, 97.5])


d = pd.concat([pd.read_csv(os.path.join(a.manifests, f)) for f in os.listdir(a.manifests)
               if f.startswith("subjects_") and f.endswith(".csv")], ignore_index=True)
d = d.drop_duplicates("uid").reset_index(drop=True)
d["female"] = d["sex"].astype(str).str.strip().str.upper().str[0].map({"F": 1, "M": 0})
print("\nparticipants by cohort/group:", d.groupby(["cohort", "group"]).size().to_dict())
print("missing sex by cohort:", d[d.female.isna()].groupby("cohort").size().to_dict(),
      "| missing age:", int(d.age.isna().sum()))

rows, roc_rows = [], []
tr = d[(d.cohort == "ADNI") & d.age.notna() & d.female.notna()]
model = make_pipeline(StandardScaler(), LogisticRegression())
model.fit(tr[["age", "female"]], tr["label"])
print("\nADNI-1 fit used", len(tr), "of", int((d.cohort == "ADNI").sum()), "participants (complete age and sex)")
print("standardised coefficients (age, female):", np.round(model[-1].coef_[0], 3))

for coh in ("OASIS", "NACC"):
    x = d[(d.cohort == coh) & d.age.notna() & d.female.notna()]
    y = x["label"].values
    # A: age alone
    sa = x["age"].values
    # B: ADNI-trained age+sex
    sb = model.predict_proba(x[["age", "female"]])[:, 1]
    # C: within-cohort repeated CV
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=20, random_state=0)
    acc = np.zeros(len(x)); cnt = np.zeros(len(x))
    X = x[["age", "female"]].values
    for itr, ite in cv.split(X, y):
        m = make_pipeline(StandardScaler(), LogisticRegression()).fit(X[itr], y[itr])
        acc[ite] += m.predict_proba(X[ite])[:, 1]; cnt[ite] += 1
    sc = acc / cnt
    for name, s in (("A age alone", sa), ("B age+sex, ADNI-trained", sb), ("C age+sex, within-cohort CV", sc)):
        lo, hi = boot_ci(y, s, a.boot)
        rows.append({"cohort": coh, "model": name, "n": len(x), "AUC": round(auc(y, s), 3),
                     "ci_lo": round(lo, 3), "ci_hi": round(hi, 3)})
    fpr, tpr, _ = roc_curve(y, sa)
    roc_rows += [{"cohort": coh, "fpr": round(f, 4), "tpr": round(t, 4)} for f, t in zip(fpr, tpr)]

res = pd.DataFrame(rows)
res.to_csv(os.path.join(a.out, "age_sex_baseline.csv"), index=False)
pd.DataFrame(roc_rows).to_csv(os.path.join(a.out, "age_alone_roc_points.csv"), index=False)
print("\n" + res.to_string(index=False))
print("\nwritten:", os.path.join(a.out, "age_sex_baseline.csv"), "and age_alone_roc_points.csv (aggregates only)")
