#!/usr/bin/env python3
"""Clinical aggregates (MMSE, CDR, field strength, NACC label check) per cohort and class.

Run ON THE POD (it needs id_map_*.csv, which never leaves the pod). Prints and writes
ONLY aggregates (counts, means, SDs). No identifier is printed or written.

    python3 table1_clin.py --manifests DATA/manifests \
        --oasis oasis_cross-sectional-XXXX.csv \
        --nacc-mri <csv with NACCID, MRI_DATE, DIAGNOSIS>.csv \
        --nacc-inv investigator_nacc75.csv \
        --adnimerge ADNIMERGE.csv            # optional
"""
import argparse, os, re
import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--manifests", default="DATA/manifests")
ap.add_argument("--oasis")
ap.add_argument("--nacc-mri")
ap.add_argument("--nacc-inv")
ap.add_argument("--adnimerge")
ap.add_argument("--out", default="table1_clin.csv")
a = ap.parse_args()
M = a.manifests


def load(coh):
    s = pd.read_csv(os.path.join(M, f"subjects_{coh}.csv"))
    m = pd.read_csv(os.path.join(M, f"id_map_{coh}.csv"))
    d = s.merge(m[["uid", "original_id", "ref"]], on="uid", how="left")
    d["original_id"] = d["original_id"].astype(str)
    d["ref"] = d["ref"].astype(str)
    return d


def d8(x):
    x = str(x).strip()
    if re.fullmatch(r"\d{8}", x):
        return x
    t = pd.to_datetime(x, errors="coerce")
    return None if pd.isna(t) else t.strftime("%Y%m%d")


rows = []


def summarize(d, coh, mmse=None, cdr=None, field=None):
    for cls, g in list(d.groupby("group")) + [("All", d)]:
        r = {"cohort": coh, "class": cls, "n": len(g)}
        if mmse:
            x = pd.to_numeric(g[mmse], errors="coerce")
            x = x.where((x >= 0) & (x <= 30))  # NACC/ADNI codes above 30 = missing
            r.update(mmse_mean=round(x.mean(), 2), mmse_sd=round(x.std(), 2), mmse_n_missing=int(x.isna().sum()))
        if cdr:
            r["cdr_counts"] = "; ".join(f"{k}={v}" for k, v in g[cdr].astype(str).value_counts(dropna=False).sort_index().items())
        if field:
            r["field_counts"] = "; ".join(f"{k}={v}" for k, v in g[field].astype(str).value_counts(dropna=False).sort_index().items())
        rows.append(r)


# ---- OASIS-1 -------------------------------------------------------------
if a.oasis:
    o = pd.read_csv(a.oasis, sep=";", decimal=",")
    if o.shape[1] == 1:
        o = pd.read_csv(a.oasis)
    d = load("OASIS").merge(o[["ID", "MMSE", "CDR"]].rename(columns={"ID": "original_id"}), on="original_id", how="left")
    print("OASIS: matched", int(d["MMSE"].notna().sum()), "MMSE of", len(d))
    summarize(d, "OASIS", "MMSE", "CDR")

# ---- NACC ----------------------------------------------------------------
if a.nacc_mri and a.nacc_inv:
    c = pd.read_csv(a.nacc_mri)
    c["_d8"] = c["MRI_DATE"].map(d8)
    c["NACCID"] = c["NACCID"].astype(str)
    dd = [k for k in ("ABS_DELTA_DAYS", "DELTA_DAYS") if k in c.columns]
    c["_dd"] = pd.to_numeric(c[dd[0]], errors="coerce").abs() if dd else 0
    c = c.sort_values(["NACCID", "_dd"])
    n = load("NACC")
    n = n.merge(c.drop_duplicates(["NACCID", "_d8"]).rename(columns={"NACCID": "original_id", "_d8": "ref"}),
                on=["original_id", "ref"], how="left", suffixes=("", "_mri"))
    print("NACC: matched MRI rows", int(n["MRI_DATE"].notna().sum()), "of", len(n))
    want = ["NACCID", "NACCVNUM", "VISITDATE", "NACCMMSE", "NACCMOCA", "CDRGLOB", "CDRSUM", "NACCUDSD", "NACCALZD", "NACCETPR"]
    hdr = list(pd.read_csv(a.nacc_inv, nrows=0).columns)
    use = [k for k in want if k in hdr]
    ids = set(n["original_id"])
    parts = []
    for ch in pd.read_csv(a.nacc_inv, usecols=use, chunksize=200000, low_memory=False):
        parts.append(ch[ch["NACCID"].astype(str).isin(ids)])
    inv = pd.concat(parts)
    inv["NACCID"] = inv["NACCID"].astype(str)
    if "NACCVNUM" in n.columns:  # visit chosen when the AD/CN label file was built
        n["NACCVNUM"] = pd.to_numeric(n["NACCVNUM"], errors="coerce")
        inv["NACCVNUM"] = pd.to_numeric(inv["NACCVNUM"], errors="coerce")
        d = n.merge(inv.drop_duplicates(["NACCID", "NACCVNUM"]).rename(columns={"NACCID": "original_id"}),
                    on=["original_id", "NACCVNUM"], how="left", suffixes=("", "_inv"))
        print("NACC: visit taken from NACCVNUM of the label file")
    else:  # nearest visit date
        inv["_vd"] = pd.to_datetime(inv["VISITDATE"], errors="coerce")
        n["_md"] = pd.to_datetime(n["ref"], format="%Y%m%d", errors="coerce")
        j = n.merge(inv.rename(columns={"NACCID": "original_id"}), on="original_id", how="left")
        j["_gap"] = (j["_vd"] - j["_md"]).abs().dt.days
        d = j.sort_values("_gap").drop_duplicates("uid")
        print("NACC: NO NACCVNUM in label file; nearest visit date used. Gap in days (median, max):",
              float(d["_gap"].median()), float(d["_gap"].max()))
    summarize(d, "NACC", "NACCMMSE", "CDRGLOB")
    for v in ("NACCMMSE", "NACCMOCA"):  # which cognitive screen exists at the MRI visit (counts only)
        if v in d.columns:
            x = pd.to_numeric(d[v], errors="coerce")
            cat = pd.cut(x, [-1e9, -0.5, 30.5, 87.5, 1e9], labels=["<0 (missing code)", "0-30 valid", "31-87", ">=88 (not-done code)"]).astype(str)
            print(f"\nNACC {v}: group x availability")
            print(pd.crosstab(d["group"], cat).to_string())
            ok = x.where((x >= 0) & (x <= 30))
            print(v, "valid score count/mean/sd by group:", ok.groupby(d["group"]).agg(["count", "mean", "std"]).round(2).to_dict("index"))
    # empirical check of the label definition (counts only)
    for v in ("NACCUDSD", "NACCALZD", "NACCETPR"):
        if v in d.columns:
            print(f"\nNACC label check: group x {v}")
            print(pd.crosstab(d["group"], d[v].astype(str)).to_string())

# ---- ADNI ----------------------------------------------------------------
if a.adnimerge:
    am = pd.read_csv(a.adnimerge, low_memory=False)
    d = load("ADNI")
    d["_img"] = d["ref"].astype(str).str.replace(r"^I", "", regex=True)
    if "IMAGEUID" in am.columns:
        am["_img"] = am["IMAGEUID"].astype(str).str.replace(r"\.0$", "", regex=True)
        cols = ["_img"] + [k for k in ("MMSE", "FLDSTRENG") if k in am.columns]
        d = d.merge(am[cols].drop_duplicates("_img"), on="_img", how="left")
        print("ADNI: matched by image id", int(d.get("MMSE", pd.Series(dtype=float)).notna().sum()), "of", len(d))
        summarize(d, "ADNI", "MMSE" if "MMSE" in d else None, None, "FLDSTRENG" if "FLDSTRENG" in d else None)
    else:
        print("ADNI: no IMAGEUID column in ADNIMERGE; send me its header")

out = pd.DataFrame(rows)
out.to_csv(a.out, index=False)
print("\n" + out.to_string(index=False))
print("\nwritten:", a.out, "(aggregates only)")
