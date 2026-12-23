#!/usr/bin/env python3
"""ADNI-1 aggregates: scanner manufacturer, model, field strength and MMSE per class.

Run ON THE POD (it needs id_map_ADNI.csv). Prints and writes ONLY aggregates.

    python3 table1_adni.py --manifests DATA/manifests \
        --meta ADSP_PHC_ADNI_T1_1.0_MetaData.csv \
        --mmse MMSE.csv \
        --collection ADNI1_Complete_1Yr_1.5T_<...>.csv
--meta       : "ADNI Meta Data for U24 Phase 1 T1 Release" (LONIUID, MANUFACTURER, MANUFACTURERMODELNAME, MAGNETICFIELDSTRENGTH)
--mmse       : "Mini Mental State Exam" table (PTID, EXAMDATE, MMSCORE)
--collection : the ADNI1_Complete image collection csv (Image Data ID, Subject, Acq Date)
Any of the three may be omitted.
"""
import argparse, os, re
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--manifests", default="DATA/manifests")
ap.add_argument("--meta")
ap.add_argument("--mmse")
ap.add_argument("--collection", nargs="+")
ap.add_argument("--out", default="table1_adni.csv")
a = ap.parse_args()
M = a.manifests


def digits(x):
    return re.sub(r"\D", "", str(x))


s = pd.read_csv(os.path.join(M, "subjects_ADNI.csv"))
m = pd.read_csv(os.path.join(M, "id_map_ADNI.csv"))
d = s.merge(m[["uid", "original_id", "ref"]], on="uid", how="left")
d["_img"] = d["ref"].map(digits)
d["_ptid"] = d["original_id"].astype(str)
print("ADNI participants:", len(d), d.groupby("group").size().to_dict())

rows = []


def counts(g, c):
    return "; ".join(f"{k}={v}" for k, v in g[c].astype(str).value_counts(dropna=False).sort_index().items())


# ---- scanner metadata ---------------------------------------------------
if a.meta:
    t = pd.read_csv(a.meta, low_memory=False)
    need = [c for c in ("LONIUID", "MANUFACTURER", "MANUFACTURERMODELNAME", "MAGNETICFIELDSTRENGTH") if c in t.columns]
    print("meta columns used:", need)
    t["_img"] = t["LONIUID"].map(digits)
    t = t[need + ["_img"]].drop_duplicates("_img")
    d = d.merge(t.drop(columns=["LONIUID"]), on="_img", how="left")
    ok = d["MANUFACTURER"].notna() if "MANUFACTURER" in d else pd.Series(False, index=d.index)
    print("scanner metadata matched by image id:", int(ok.sum()), "of", len(d))
    for cls, g in list(d.groupby("group")) + [("All", d)]:
        r = {"class": cls, "n": len(g)}
        for k, c in (("manufacturer", "MANUFACTURER"), ("model", "MANUFACTURERMODELNAME"), ("field_T", "MAGNETICFIELDSTRENGTH")):
            if c in g.columns:
                r[k + "_counts"] = counts(g, c)
        rows.append(r)

# ---- MMSE at the MRI visit -----------------------------------------------
if a.mmse and a.collection:
    col = pd.concat([pd.read_csv(f) for f in a.collection], ignore_index=True)
    col["_img"] = col["Image Data ID"].map(digits)
    col["_acq"] = pd.to_datetime(col["Acq Date"], errors="coerce")
    d = d.merge(col[["_img", "_acq"]].drop_duplicates("_img"), on="_img", how="left")
    mm = pd.read_csv(a.mmse, low_memory=False)
    sc = "MMSCORE" if "MMSCORE" in mm.columns else None
    if sc is None:
        print("no MMSCORE column; columns are:", list(mm.columns)[:40])
    else:
        mm["_ptid"] = mm["PTID"].astype(str)
        mm["_ed"] = pd.to_datetime(mm.get("EXAMDATE", mm.get("VISDATE")), errors="coerce")
        mm[sc] = pd.to_numeric(mm[sc], errors="coerce")
        mm = mm[mm[sc].between(0, 30)]
        j = d[["uid", "_ptid", "_acq"]].merge(mm[["_ptid", "_ed", sc]], on="_ptid", how="left")
        j["_gap"] = (j["_ed"] - j["_acq"]).abs().dt.days
        j = j.sort_values("_gap").drop_duplicates("uid")
        d = d.merge(j[["uid", sc, "_gap"]], on="uid", how="left")
        print("MMSE matched:", int(d[sc].notna().sum()), "of", len(d),
              "| gap to MRI date in days (median, 90th pct, max):",
              float(d["_gap"].median()), float(d["_gap"].quantile(0.9)), float(d["_gap"].max()))
        print("MMSE matched within 90 days:", int((d["_gap"] <= 90).sum()))
        by = {r["class"]: r for r in rows}
        for cls, g in list(d.groupby("group")) + [("All", d)]:
            x = g.loc[g["_gap"] <= 90, sc]
            if cls not in by:
                by[cls] = {"class": cls, "n": len(g)}
                rows.append(by[cls])
            r = by[cls]
            r.update(mmse_mean=round(x.mean(), 2), mmse_sd=round(x.std(), 2), mmse_n_within_90d=int(x.notna().sum()))

out = pd.DataFrame(list({r["class"]: r for r in rows}.values()))
out.to_csv(a.out, index=False)
print("\n" + out.to_string(index=False))
print("\nwritten:", a.out, "(aggregates only)")
