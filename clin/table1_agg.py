#!/usr/bin/env python3
"""Table 1 aggregates (age, sex, MMSE, CDR, field strength, scanner maker) per cohort and class.

Prints and writes ONLY aggregates (counts, means, SDs, test results). No identifier is printed.

Step A - list the column names of a metadata file (no values):
    python table1_agg.py --columns meta_adni.csv

Step B - one call per cohort (use "-" for a column you do not have):
    python table1_agg.py --name ADNI --meta meta_adni.csv --id RID_COL --keep split.csv \
        --label LABEL_COL --ad-values AD,1,Dementia --age AGE_COL --sex SEX_COL \
        --mmse MMSE_COL --cdr CDR_COL --field FIELD_COL --vendor VENDOR_COL --out table1_ADNI.csv

--keep : a split.csv (columns uid, role) so that only the study subjects are counted; --id is the
         metadata column that equals uid. If your metadata is already restricted to the study subjects, omit --keep.
Label values listed in --ad-values (case-insensitive) = AD; every other value = CN.
"""
import argparse
import numpy as np
import pandas as pd
from scipy import stats

ap = argparse.ArgumentParser()
ap.add_argument("--columns")
ap.add_argument("--name")
ap.add_argument("--meta")
ap.add_argument("--id", default="-")
ap.add_argument("--keep")
ap.add_argument("--label")
ap.add_argument("--ad-values", default="AD,1")
ap.add_argument("--age", default="-")
ap.add_argument("--sex", default="-")
ap.add_argument("--mmse", default="-")
ap.add_argument("--cdr", default="-")
ap.add_argument("--field", default="-")
ap.add_argument("--vendor", default="-")
ap.add_argument("--out", default="table1_agg.csv")
a = ap.parse_args()

if a.columns:
    print(list(pd.read_csv(a.columns, nrows=0).columns))
    raise SystemExit

d = pd.read_csv(a.meta)
if a.keep:
    ids = set(pd.read_csv(a.keep)["uid"].astype(str))
    d = d[d[a.id].astype(str).isin(ids)]
    print("subjects kept:", len(d), "of", len(ids), "in split file")
ad = {v.strip().lower() for v in a.ad_values.split(",")}
d["_cls"] = np.where(d[a.label].astype(str).str.lower().isin(ad), "AD", "CN")


def col(c):
    return None if c == "-" else c


rows = []
for cls, g in list(d.groupby("_cls")) + [("All", d)]:
    r = {"cohort": a.name, "class": cls, "n": len(g)}
    for key, c in [("age", a.age), ("mmse", a.mmse)]:
        if col(c):
            x = pd.to_numeric(g[c], errors="coerce")
            r[f"{key}_mean"], r[f"{key}_sd"], r[f"{key}_n_missing"] = round(x.mean(), 2), round(x.std(), 2), int(x.isna().sum())
    for key, c in [("sex", a.sex), ("cdr", a.cdr), ("field", a.field), ("vendor", a.vendor)]:
        if col(c):
            r[f"{key}_counts"] = "; ".join(f"{k}={v}" for k, v in g[c].astype(str).value_counts(dropna=False).sort_index().items())
    rows.append(r)
out = pd.DataFrame(rows)

# AD vs CN tests
tests = []
A, C = d[d._cls == "AD"], d[d._cls == "CN"]
for key, c in [("age", a.age), ("mmse", a.mmse)]:
    if col(c):
        xa, xc = pd.to_numeric(A[c], errors="coerce").dropna(), pd.to_numeric(C[c], errors="coerce").dropna()
        tests.append((key, "Mann-Whitney U", stats.mannwhitneyu(xa, xc).pvalue))
for key, c in [("sex", a.sex), ("field", a.field), ("vendor", a.vendor)]:
    if col(c):
        tab = pd.crosstab(d._cls, d[c].astype(str))
        if tab.shape[0] == 2 and tab.shape[1] >= 2:
            tests.append((key, "chi-square", stats.chi2_contingency(tab)[1]))
for k, t, p in tests:
    print(f"{a.name} AD vs CN, {k}: {t}, p = {p:.3g}")

pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 90)
print(out.to_string(index=False))
out.to_csv(a.out, index=False)
with open(a.out, "a") as f:
    for k, t, p in tests:
        f.write(f"# {a.name} AD vs CN {k}: {t}, p={p:.3g}\n")
print("written:", a.out)
