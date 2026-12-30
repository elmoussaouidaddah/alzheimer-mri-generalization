#!/usr/bin/env python3
"""
prepare_data.py - a lancer sur le pod RunPod (CPU suffit).

Pour chaque cohorte (ADNI, OASIS, NACC) :
  1. lit les CSV de diagnostic,
  2. choisit UN scan T1 par sujet,
  3. extrait seulement ces fichiers depuis les zips / tar.gz,
  4. ecrit un tableau des sujets avec des identifiants pseudonymises (uid).

Sorties (sous --base, defaut DATA) :
  raw/<COHORTE>/<uid>/t1.nii            (ADNI, NACC)
  raw/OASIS/<uid>/t1.img + t1.hdr       (OASIS, format Analyze)
  manifests/subjects_<COHORTE>.csv      (tableau par cohorte)
  manifests/id_map_<COHORTE>.csv        (uid <-> identifiant d'origine : reste sur le pod)
  manifests/subjects_table.csv          (fusion de toutes les cohortes deja traitees)

Le journal n'affiche QUE des comptes et des moyennes, jamais d'identifiants.
Le script est reprenable : un fichier deja extrait (taille > 0) est saute.

Exemples :
  python3 prepare_data.py --dry-run                  # compte seulement, n'extrait rien
  python3 prepare_data.py --cohorts ADNI OASIS       # extraction ADNI + OASIS
  python3 prepare_data.py --cohorts NACC             # plus tard, quand les 245 zips sont la
  python3 prepare_data.py --cdr-ad-min 1             # OASIS : AD = CDR >= 1 (defaut 0.5)
"""
import argparse
import glob
import hashlib
import os
import re
import shutil
import sys
import tarfile
import zipfile

import pandas as pd

# ----------------------------------------------------------------------------
# utilitaires
# ----------------------------------------------------------------------------

def find_dir(base, name):
    """Trouve base/<name> sans tenir compte de la casse (ADNI vs nacc vs oasis)."""
    if not os.path.isdir(base):
        return None
    for d in os.listdir(base):
        if d.lower() == name.lower() and os.path.isdir(os.path.join(base, d)):
            return os.path.join(base, d)
    return None


def make_uid(cohort, original_id):
    h = hashlib.sha1(f"alz-project|{cohort}|{original_id}".encode()).hexdigest()[:8]
    return f"{cohort}_{h}"


def copy_stream(src, dst_path):
    os.makedirs(os.path.dirname(dst_path), exist_ok=True)
    tmp = dst_path + ".part"
    with open(tmp, "wb") as out:
        shutil.copyfileobj(src, out, length=1024 * 1024)
    os.replace(tmp, dst_path)


def done(path):
    return os.path.isfile(path) and os.path.getsize(path) > 0


def to_date8(x):
    s = str(x).strip()
    if re.fullmatch(r"\d{8}", s):
        return s
    try:
        return pd.to_datetime(s).strftime("%Y%m%d")
    except Exception:
        return None


def say(msg=""):
    print(msg, flush=True)


# ----------------------------------------------------------------------------
# ADNI
# ----------------------------------------------------------------------------
VISIT_RANK = {"sc": 0, "bl": 0, "scmri": 0, "m06": 1, "m12": 2}


def adni_desc_rank(d):
    """Plus petit = meilleur. Prefere les images pre-traitees completes."""
    d = str(d)
    if "Scaled_2" in d:
        return 90
    r = 10
    if "B1 Correction" in d:
        r -= 2
    if "N3" in d:
        r -= 2
    if "Scaled" in d:
        r -= 1
    if "GradWarp" in d:
        r -= 1
    if d.startswith("MPR;"):
        r -= 1
    return r


def process_adni(base, dry):
    adni_dir = find_dir(os.path.join(base, "raw_zips"), "ADNI")
    if not adni_dir:
        say("[ADNI] dossier raw_zips/ADNI introuvable -> ignore")
        return None
    csvs = sorted(glob.glob(os.path.join(adni_dir, "ADNI1_Complete*.csv")))
    zips = sorted(glob.glob(os.path.join(adni_dir, "*.zip")))
    if not csvs or not zips:
        say("[ADNI] CSV de collection ou zip introuvable -> ignore")
        return None
    df = pd.read_csv(csvs[0])
    need = {"Image Data ID", "Subject", "Group", "Visit", "Description"}
    if not need.issubset(df.columns):
        say(f"[ADNI] colonnes manquantes : {sorted(need - set(df.columns))}")
        return None
    say(f"[ADNI] lignes CSV : {len(df)} | sujets : {df['Subject'].nunique()}")

    zf = zipfile.ZipFile(zips[0])
    members = {}
    pat = re.compile(r"(?:^|/)(I\d+)/[^/]+\.nii$")
    for n in zf.namelist():
        m = pat.search(n)
        if m:
            members[m.group(1)] = n
    say(f"[ADNI] images .nii dans le zip : {len(members)}")

    df["_v"] = df["Visit"].astype(str).str.lower().map(VISIT_RANK).fillna(9)
    df["_d"] = df["Description"].map(adni_desc_rank)
    df = df.sort_values(["Subject", "_v", "_d"])

    rows, missing = [], 0
    for subj, g in df.groupby("Subject", sort=True):
        pick = None
        for _, r in g.iterrows():
            if str(r["Image Data ID"]) in members:
                pick = r
                break
        if pick is None:
            missing += 1
            continue
        grp = str(pick["Group"]).strip()
        if grp not in ("AD", "CN"):
            continue
        rows.append(dict(
            original_id=subj, group=grp, label=1 if grp == "AD" else 0,
            age=pick.get("Age"), sex=pick.get("Sex"),
            ref=str(pick["Image Data ID"]), member=members[str(pick["Image Data ID"])]))
    say(f"[ADNI] sujets sans image dans le zip : {missing}")
    out = pd.DataFrame(rows)
    if out.empty:
        say("[ADNI] aucun sujet AD/CN retenu")
        return None
    out["cohort"] = "ADNI"
    out["uid"] = out["original_id"].map(lambda x: make_uid("ADNI", x))
    out["image_path"] = out["uid"].map(lambda u: f"raw/ADNI/{u}/t1.nii")

    if not dry:
        n = 0
        for _, r in out.iterrows():
            dst = os.path.join(base, r["image_path"])
            if not done(dst):
                with zf.open(r["member"]) as src:
                    copy_stream(src, dst)
            n += 1
            if n % 50 == 0:
                say(f"[ADNI] extraits : {n}/{len(out)}")
    return out


# ----------------------------------------------------------------------------
# OASIS
# ----------------------------------------------------------------------------

def process_oasis(base, dry, cdr_ad_min):
    od = find_dir(os.path.join(base, "raw_zips"), "oasis")
    if not od:
        say("[OASIS] dossier raw_zips/oasis introuvable -> ignore")
        return None
    csvs = [p for p in glob.glob(os.path.join(od, "oasis_cross*sectional-*"))
            if p.lower().endswith(".csv") and "reliab" not in p.lower()]
    tars = sorted(glob.glob(os.path.join(od, "*disc*.tar.gz")))
    if not csvs or not tars:
        say("[OASIS] CSV ou archives introuvables -> ignore")
        return None
    df = pd.read_csv(csvs[0], sep=";", decimal=",")
    df.columns = [c.strip() for c in df.columns]
    if not {"ID", "CDR"}.issubset(df.columns):
        say(f"[OASIS] colonnes inattendues : {list(df.columns)}")
        return None
    df["CDR"] = pd.to_numeric(df["CDR"], errors="coerce")
    sel = df[df["CDR"].notna()].copy()
    sel["group"] = None
    sel.loc[sel["CDR"] == 0, "group"] = "CN"
    sel.loc[sel["CDR"] >= cdr_ad_min, "group"] = "AD"
    say(f"[OASIS] lignes CSV : {len(df)} | CDR renseigne : {len(sel)} "
        f"| seuil AD : CDR >= {cdr_ad_min}")
    sel = sel[sel["group"].notna()]
    out = pd.DataFrame(dict(
        original_id=sel["ID"].astype(str).str.strip(),
        group=sel["group"], label=(sel["group"] == "AD").astype(int),
        age=sel.get("Age"), sex=sel.get("M/F"), ref="mpr-1"))
    out["cohort"] = "OASIS"
    out["uid"] = out["original_id"].map(lambda x: make_uid("OASIS", x))
    out["image_path"] = out["uid"].map(lambda u: f"raw/OASIS/{u}/t1.img")
    out = out.reset_index(drop=True)

    if dry:
        say("[OASIS] dry-run : la presence des images n'est verifiee qu'a l'extraction")
        return out

    wanted = dict(zip(out["original_id"], out["uid"]))
    found = set()
    for tpath in tars:
        say(f"[OASIS] lecture d'une archive ({os.path.basename(tpath)[-14:]})")
        with tarfile.open(tpath, "r|gz") as tf:
            for m in tf:
                if not m.isfile():
                    continue
                parts = m.name.split("/")
                if len(parts) < 4 or parts[2] != "RAW" or parts[1] not in wanted:
                    continue
                mm = re.search(r"_mpr-1_anon\.(img|hdr)$", parts[-1])
                if not mm:
                    continue
                ext = mm.group(1)
                dst = os.path.join(base, "raw", "OASIS", wanted[parts[1]], f"t1.{ext}")
                if not done(dst):
                    copy_stream(tf.extractfile(m), dst)
                if ext == "img":
                    found.add(parts[1])
    before = len(out)
    out = out[out["original_id"].isin(found)].reset_index(drop=True)
    say(f"[OASIS] sujets avec image extraite : {len(out)}/{before}")
    return out


# ----------------------------------------------------------------------------
# NACC
# ----------------------------------------------------------------------------
T1_YES = re.compile(r"MPRAGE|T1W|IRFSPGR|BRAVO|SPGR|T1_|MPR", re.I)
T1_NO = re.compile(r"FLAIR|SWI|T2|DWI|DTI|PHA|MIP|MAG|LOCALIZER|SCOUT", re.I)


def pick_nacc_t1(zf):
    cands = []
    for info in zf.infolist():
        if info.is_dir() or not info.filename.lower().endswith(".nii"):
            continue
        series = info.filename.split("/")[-2] if "/" in info.filename else ""
        if T1_YES.search(series) and not T1_NO.search(series):
            pref = 0 if re.search(r"MPRAGE", series, re.I) else 1
            cands.append((pref, -info.file_size, info.filename))
    if not cands:
        return None
    cands.sort()
    return cands[0][2]


def process_nacc(base, dry, nacc_csv_name):
    nd = find_dir(os.path.join(base, "raw_zips"), "nacc")
    if not nd:
        say("[NACC] dossier raw_zips/nacc introuvable -> ignore")
        return None
    zdir = os.path.join(nd, "mri")
    zpat = re.compile(r"^(\d+)_(NACC\d+)_(\d{8})ni\.zip$")
    zmap = {}
    if os.path.isdir(zdir):
        for f in os.listdir(zdir):
            m = zpat.match(f)
            if m:
                zmap[(m.group(2), m.group(3))] = os.path.join(zdir, f)
    say(f"[NACC] zips de sessions IRM presents : {len(zmap)}")
    cpath = os.path.join(nd, nacc_csv_name)
    if not zmap or not os.path.isfile(cpath):
        say(f"[NACC] zips ou {nacc_csv_name} introuvable -> ignore")
        return None
    c = pd.read_csv(cpath)
    need = {"NACCID", "MRI_DATE", "DIAGNOSIS"}
    if not need.issubset(c.columns):
        say(f"[NACC] colonnes manquantes : {sorted(need - set(c.columns))}")
        return None
    c["_d8"] = c["MRI_DATE"].map(to_date8)
    if c["_d8"].isna().mean() > 0.5:
        say("[NACC] ATTENTION : format de MRI_DATE non reconnu pour la plupart des lignes")
    c["_key"] = list(zip(c["NACCID"].astype(str), c["_d8"]))
    c["_has"] = c["_key"].map(lambda k: k in zmap)
    say(f"[NACC] lignes candidates : {len(c)} | avec zip present : {int(c['_has'].sum())}")
    if "ABS_DELTA_DAYS" in c.columns:
        c["_dd"] = pd.to_numeric(c["ABS_DELTA_DAYS"], errors="coerce")
    elif "DELTA_DAYS" in c.columns:
        c["_dd"] = pd.to_numeric(c["DELTA_DAYS"], errors="coerce").abs()
    else:
        c["_dd"] = 0
    c = c[c["_has"] & c["DIAGNOSIS"].isin(["AD", "CN"])].sort_values(["NACCID", "_dd"])
    c = c.groupby("NACCID", as_index=False).first()
    say(f"[NACC] sujets AD/CN avec une session IRM presente : {len(c)}")

    # age / sexe (optionnel)
    c["age"], c["sex"] = None, None
    inv = os.path.join(nd, "investigator_nacc75.csv")
    if os.path.isfile(inv) and "NACCVNUM" in c.columns:
        try:
            want = set(zip(c["NACCID"], pd.to_numeric(c["NACCVNUM"], errors="coerce")))
            ids = set(c["NACCID"])
            parts = []
            hdr = list(pd.read_csv(inv, nrows=0).columns)
            sexcol = next((s for s in ("NACCSEX", "SEX") if s in hdr), None)
            cols = ["NACCID", "NACCVNUM", "NACCAGE"] + ([sexcol] if sexcol else [])
            for ch in pd.read_csv(inv, usecols=cols, chunksize=200000, low_memory=False):
                ch = ch[ch["NACCID"].isin(ids)]
                if len(ch):
                    parts.append(ch)
            if parts:
                d = pd.concat(parts)
                d["NACCVNUM"] = pd.to_numeric(d["NACCVNUM"], errors="coerce")
                d = d.drop_duplicates(["NACCID", "NACCVNUM"])
                c["_vn"] = pd.to_numeric(c["NACCVNUM"], errors="coerce")
                ren = {"NACCVNUM": "_vn", "NACCAGE": "_age"}
                if sexcol:
                    ren[sexcol] = "_sex"
                c = c.merge(d.rename(columns=ren), on=["NACCID", "_vn"], how="left")
                c["age"] = c["_age"]
                if sexcol:
                    c["sex"] = pd.to_numeric(c["_sex"], errors="coerce").map({1: "M", 2: "F"})
        except Exception as e:  # age/sexe facultatifs
            say(f"[NACC] age/sexe non lus ({type(e).__name__})")

    out = pd.DataFrame(dict(
        original_id=c["NACCID"].astype(str), group=c["DIAGNOSIS"],
        label=(c["DIAGNOSIS"] == "AD").astype(int), age=c["age"], sex=c["sex"],
        ref=c["_d8"], _zip=[zmap[k] for k in c["_key"]]))
    out["cohort"] = "NACC"
    out["uid"] = out["original_id"].map(lambda x: make_uid("NACC", x))
    out["image_path"] = out["uid"].map(lambda u: f"raw/NACC/{u}/t1.nii")
    keep, no_t1 = [], 0
    for _, r in out.iterrows():
        dst = os.path.join(base, r["image_path"])
        try:
            zf = zipfile.ZipFile(r["_zip"])
            mem = pick_nacc_t1(zf)
        except Exception:
            mem = None
        if mem is None:
            no_t1 += 1
            continue
        if not dry and not done(dst):
            with zf.open(mem) as src:
                copy_stream(src, dst)
        keep.append(r)
    say(f"[NACC] sessions sans T1 identifiable ou zip illisible : {no_t1}")
    out = pd.DataFrame(keep).drop(columns=["_zip"]).reset_index(drop=True)
    return out


# ----------------------------------------------------------------------------
# ecriture + resume
# ----------------------------------------------------------------------------
COLS = ["uid", "cohort", "group", "label", "age", "sex", "image_path"]


def save_cohort(base, cohort, out):
    md = os.path.join(base, "manifests")
    os.makedirs(md, exist_ok=True)
    out[COLS].to_csv(os.path.join(md, f"subjects_{cohort}.csv"), index=False)
    out[["uid", "cohort", "original_id", "ref"]].to_csv(
        os.path.join(md, f"id_map_{cohort}.csv"), index=False)
    os.chmod(os.path.join(md, f"id_map_{cohort}.csv"), 0o600)


def merge_and_report(base):
    md = os.path.join(base, "manifests")
    files = sorted(glob.glob(os.path.join(md, "subjects_[A-Z]*.csv")))
    files = [f for f in files if not f.endswith("subjects_table.csv")]
    if not files:
        return
    allt = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    allt.to_csv(os.path.join(md, "subjects_table.csv"), index=False)
    say("\n=== RESUME (comptes seulement) ===")
    say(str(pd.crosstab(allt["cohort"], allt["group"], margins=True)))
    allt["age"] = pd.to_numeric(allt["age"], errors="coerce")
    say("\nAge moyen (ecart-type) et n renseignes par cohorte/groupe :")
    g = allt.groupby(["cohort", "group"])["age"].agg(["mean", "std", "count"]).round(1)
    say(str(g))
    say("\nSexe (effectifs) :")
    say(str(pd.crosstab([allt["cohort"], allt["group"]], allt["sex"].fillna("?"))))
    say(f"\nTableau complet : {os.path.join(md, 'subjects_table.csv')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="DATA")
    ap.add_argument("--cohorts", nargs="+", default=["ADNI", "OASIS", "NACC"],
                    choices=["ADNI", "OASIS", "NACC"])
    ap.add_argument("--cdr-ad-min", type=float, default=0.5,
                    help="OASIS : seuil CDR pour AD (defaut 0.5)")
    ap.add_argument("--nacc-csv", default="nacc_candidates_90d_AD_CN.csv")
    ap.add_argument("--dry-run", action="store_true",
                    help="ne rien extraire, ne rien ecrire, compter seulement")
    a = ap.parse_args()

    fns = {
        "ADNI": lambda: process_adni(a.base, a.dry_run),
        "OASIS": lambda: process_oasis(a.base, a.dry_run, a.cdr_ad_min),
        "NACC": lambda: process_nacc(a.base, a.dry_run, a.nacc_csv),
    }
    results = {}
    for co in a.cohorts:
        say(f"\n--- {co} ---")
        out = fns[co]()
        if out is None or out.empty:
            continue
        results[co] = out
        say(f"[{co}] sujets retenus : {len(out)}  "
            f"(AD={int((out['group']=='AD').sum())}, CN={int((out['group']=='CN').sum())})")
        if not a.dry_run:
            save_cohort(a.base, co, out)

    if a.dry_run:
        say("\n=== DRY-RUN : rien n'a ete extrait ni ecrit ===")
        if results:
            allt = pd.concat(results.values(), ignore_index=True)
            say(str(pd.crosstab(allt["cohort"], allt["group"], margins=True)))
        return
    merge_and_report(a.base)


if __name__ == "__main__":
    sys.exit(main())
