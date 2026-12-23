#!/usr/bin/env python3
"""ADNI-1 global CDR (0 / 0.5 / >=1) per class at the visit closest to the MRI. Run ON THE POD.
Prints and writes aggregates only.
    python3 cdr_adni.py --cdr CDR_<date>.csv --collection ADNI1_Complete_*.csv
Field names are detected: PTID (or none -> RID not supported), date VISDATE/EXAMDATE/USERDATE, score CDGLOBAL.
"""
import argparse, os, re
import pandas as pd
ap = argparse.ArgumentParser()
ap.add_argument("--manifests", default="DATA/manifests")
ap.add_argument("--cdr", required=True)
ap.add_argument("--collection", nargs="+", required=True)
ap.add_argument("--out", default="cdr_adni.csv")
a = ap.parse_args()
dg = lambda x: re.sub(r"\D", "", str(x))
s = pd.read_csv(os.path.join(a.manifests, "subjects_ADNI.csv")).drop_duplicates("uid")
m = pd.read_csv(os.path.join(a.manifests, "id_map_ADNI.csv")).drop_duplicates("uid")
d = s.merge(m[["uid", "original_id", "ref"]], on="uid", how="left")
d["_img"] = d["ref"].map(dg); d["_ptid"] = d["original_id"].astype(str)
col = pd.concat([pd.read_csv(f) for f in a.collection], ignore_index=True)
col["_img"] = col["Image Data ID"].map(dg); col["_acq"] = pd.to_datetime(col["Acq Date"], errors="coerce")
d = d.merge(col[["_img", "_acq"]].drop_duplicates("_img"), on="_img", how="left")
t = pd.read_csv(a.cdr, low_memory=False)
print("CDR columns:", list(t.columns)[:30])
dc = next((c for c in ("VISDATE", "EXAMDATE", "USERDATE") if c in t.columns), None)
sc = next((c for c in ("CDGLOBAL", "CDRGLOB") if c in t.columns), None)
assert "PTID" in t.columns and dc and sc, "missing PTID / date / CDGLOBAL: send me the column list"
t["_ptid"] = t["PTID"].astype(str); t["_ed"] = pd.to_datetime(t[dc], errors="coerce")
t[sc] = pd.to_numeric(t[sc], errors="coerce"); t = t[t[sc].isin([0, 0.5, 1, 2, 3])]
j = d[["uid", "_ptid", "_acq"]].merge(t[["_ptid", "_ed", sc]], on="_ptid", how="left")
j["_gap"] = (j["_ed"] - j["_acq"]).abs().dt.days
j = j.sort_values("_gap").drop_duplicates("uid")
d = d.merge(j[["uid", sc, "_gap"]], on="uid", how="left")
print("matched:", int(d[sc].notna().sum()), "of", len(d), "| gap days median, p90, max:",
      float(d["_gap"].median()), float(d["_gap"].quantile(.9)), float(d["_gap"].max()))
rows = []
for cls, g in list(d.groupby("group")) + [("All", d)]:
    x = g[sc]
    rows.append({"class": cls, "n": len(g), "cdr_0": int((x == 0).sum()), "cdr_0.5": int((x == 0.5).sum()),
                 "cdr_>=1": int((x >= 1).sum()), "missing": int(x.isna().sum())})
o = pd.DataFrame(rows); o.to_csv(a.out, index=False); print(o.to_string(index=False)); print("written:", a.out)
