#!/usr/bin/env python3
"""
preprocess_v2_nobet.py - variante de v2 : MEME recalage, MEME grille, mais le crane est conserve.

Seule difference avec preprocess_v2.py : l'image enregistree est l'image N4 complete (tete entiere),
et non l'image extraite par HD-BET. HD-BET sert uniquement a estimer la transformation
(comme dans v2), donc l'alignement spatial est identique a v2 ; ce qui change est la presence
du crane et du scalp dans l'image vue par le reseau.

Normalisation : bornes basses/hautes du cerveau recale (percentiles 1 et 99,5 dans le masque),
borne haute elargie au percentile 99,5 des voxels de la tete (sinon le scalp serait ecrete a la valeur
du cerveau) ; z-score avec la moyenne et l'ecart-type du cerveau, comme v2.

Sortie : <base>/processed_v2_nobet/<uid>.npy (float16, 128^3, 1,5 mm), log : preprocess_v2_nobet_log.csv.
Reprise automatique (sujets deja faits sautes). Comptes et metriques seulement, aucun identifiant imprime.

Test :   python3 preprocess_v2_nobet.py --limit 2 --qc 2
Complet : nohup python3 preprocess_v2_nobet.py > preprocess_v2_nobet.log 2>&1 &
"""
import argparse
import os
import shutil
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import SimpleITK as sitk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import preprocess_v2 as P  # noqa: E402  (fonctions N4, HD-BET, recalage de v2, inchangees)


def register_nobet(args):
    uid, full_img, bet_img, bet_mask, dst = args
    t0 = time.time()
    if os.path.isfile(dst) and os.path.getsize(dst) > 0:
        return uid, "skip", "", 0.0, np.nan, np.nan, np.nan
    try:
        T = P.get_template()
        bet = sitk.ReadImage(bet_img, sitk.sitkFloat32)
        full = sitk.ReadImage(full_img, sitk.sitkFloat32)
        msk = sitk.Cast(sitk.ReadImage(bet_mask) > 0, sitk.sitkUInt8)
        if full.GetSize() != bet.GetSize() or full.GetSpacing() != bet.GetSpacing():
            raise ValueError("geometrie differente entre image complete et image HD-BET")
        vol_l = float(sitk.GetArrayFromImage(msk).sum()) * float(np.prod(msk.GetSpacing())) / 1e6
        if vol_l < 0.5 or vol_l > 2.5:
            raise ValueError(f"volume cerveau implausible ({vol_l:.2f} L)")
        moving2 = P.to_iso(bet, 2.0)  # recalage estime sur le cerveau, comme v2
        ref = P.ref_grid()
        best = None
        for mode in (sitk.CenteredTransformInitializerFilter.MOMENTS,
                     sitk.CenteredTransformInitializerFilter.GEOMETRY):
            tx = P._register(T["fixed2"], moving2, mode)
            wm = sitk.GetArrayFromImage(sitk.Resample(msk, ref, tx, sitk.sitkNearestNeighbor, 0)
                                        ).transpose(2, 1, 0) > 0
            d = P._dice(wm, T["mask_grid"])
            if best is None or d > best[0]:
                best = (d, tx, wm)
            if best[0] >= 0.80:
                break
        dice, tx, wm = best
        if wm.sum() < 1000:
            raise ValueError("masque recale vide")
        head = sitk.GetArrayFromImage(sitk.Resample(full, ref, tx, sitk.sitkLinear, 0.0)).transpose(2, 1, 0)
        lo, hi = np.percentile(head[wm], [1.0, 99.5])
        if hi <= lo:
            raise ValueError("intensites degenerees")
        hi_head = np.percentile(head[head > lo], 99.5)
        data = np.clip(head, lo, max(hi, hi_head))
        mu, sd = data[wm].mean(), data[wm].std() + 1e-6
        vol = ((data - mu) / sd).astype(np.float32)
        if not np.isfinite(vol).all():
            raise ValueError("valeurs non finies")
        both = wm & T["mask_grid"]
        ncc = float(np.corrcoef(np.clip(head, lo, hi)[both], T["tpl_grid"][both])[0, 1]) if both.sum() > 1000 else np.nan
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".tmp.npy"
        np.save(tmp, vol.astype(np.float16))
        os.replace(tmp, dst)
        return uid, "ok", "", time.time() - t0, dice, ncc, vol_l
    except Exception as e:
        return uid, "erreur", f"recalage {type(e).__name__}: {str(e)[:80]}", time.time() - t0, np.nan, np.nan, np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="DATA")
    ap.add_argument("--cohorts", nargs="+", default=["ADNI", "OASIS", "NACC"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--chunk", type=int, default=100)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--out", default="processed_v2_nobet")
    ap.add_argument("--qc", type=int, default=0)
    ap.add_argument("--keep-tmp", action="store_true")
    ap.add_argument("--hdbet-home", default=None)
    a = ap.parse_args()

    out_dir = os.path.join(a.base, a.out)
    home = a.hdbet_home or os.path.join(os.path.dirname(os.path.abspath(a.base)), "tools", "home")
    tab = pd.read_csv(os.path.join(a.base, "manifests", "subjects_table.csv"))
    tab = tab[tab["cohort"].isin(a.cohorts)]
    if a.limit:
        tab = tab.groupby("cohort", group_keys=False).head(a.limit)
    todo = []
    for _, r in tab.iterrows():
        src = os.path.join(a.base, r["image_path"])
        dst = os.path.join(out_dir, f"{r['uid']}.npy")
        if os.path.isfile(src) and not os.path.isfile(dst):
            todo.append((r["uid"], src))
    print(f"sujets dans le tableau : {len(tab)} | a traiter : {len(todo)} | workers : {a.workers} "
          f"| lot : {a.chunk}", flush=True)
    P.get_template()
    rows, t_all = [], time.time()
    os.makedirs(out_dir, exist_ok=True)

    for ci in range(0, len(todo), a.chunk):
        ch = todo[ci:ci + a.chunk]
        wd = os.path.join(a.base, "work_v2nb", f"lot{ci // a.chunk}")
        in_d, bet_d = os.path.join(wd, "in"), os.path.join(wd, "bet")
        os.makedirs(in_d, exist_ok=True)
        print(f"\n--- lot {ci // a.chunk + 1}/{(len(todo) + a.chunk - 1) // a.chunk} ({len(ch)} sujets) ---", flush=True)

        t0 = time.time()
        jobs = [(u, s, os.path.join(in_d, f"{u}.nii.gz")) for u, s in ch]
        with Pool(a.workers, initializer=P._init_worker) as pool:
            res_a = pool.map(P.n4_one, jobs, chunksize=1)
        ok_a = [r[0] for r in res_a if r[1] in ("ok", "skip")]
        rows += [(r[0], r[1], r[2], r[3], np.nan, np.nan, np.nan) for r in res_a if r[1] == "erreur"]
        print(f"  A. N4 : {len(ok_a)}/{len(ch)} ok ({time.time() - t0:.0f} s)", flush=True)

        t0 = time.time()
        have = set(os.listdir(bet_d)) if os.path.isdir(bet_d) else set()
        if any(f"{u}.nii.gz" not in have or f"{u}_bet.nii.gz" not in have for u in ok_a):
            P.run_hdbet(in_d, bet_d, a.device, a.no_tta, home)
        have = set(os.listdir(bet_d)) if os.path.isdir(bet_d) else set()
        ok_b = [u for u in ok_a if f"{u}.nii.gz" in have and f"{u}_bet.nii.gz" in have]
        rows += [(u, "erreur", "HD-BET sans sortie", 0.0, np.nan, np.nan, np.nan) for u in ok_a if u not in ok_b]
        print(f"  B. HD-BET (recalage seulement) : {len(ok_b)}/{len(ok_a)} ok ({time.time() - t0:.0f} s)", flush=True)

        t0 = time.time()
        jobs = [(u, os.path.join(in_d, f"{u}.nii.gz"), os.path.join(bet_d, f"{u}.nii.gz"),
                 os.path.join(bet_d, f"{u}_bet.nii.gz"), os.path.join(out_dir, f"{u}.npy")) for u in ok_b]
        with Pool(a.workers, initializer=P._init_worker) as pool:
            res_c = pool.map(register_nobet, jobs, chunksize=1)
        rows += res_c
        n_ok = sum(1 for r in res_c if r[1] == "ok")
        print(f"  C. recalage + image complete : {n_ok}/{len(ok_b)} ok ({time.time() - t0:.0f} s) | "
              f"total {time.time() - t_all:.0f} s", flush=True)
        if not a.keep_tmp:
            shutil.rmtree(wd, ignore_errors=True)
    if not a.keep_tmp:
        shutil.rmtree(os.path.join(a.base, "work_v2nb"), ignore_errors=True)

    log = pd.DataFrame(rows, columns=["uid", "status", "detail", "seconds", "dice", "ncc", "volume_L"])
    lp = os.path.join(out_dir, "preprocess_v2_nobet_log.csv")
    if os.path.isfile(lp):
        old = pd.read_csv(lp)
        log = pd.concat([old[~old["uid"].isin(log["uid"])], log], ignore_index=True)
    log.to_csv(lp, index=False)

    print("\n=== RESUME (comptes seulement) ===")
    print(log["status"].value_counts().to_string())
    okl = log[log["status"] == "ok"]
    if len(okl):
        print(f"dice : mediane {okl['dice'].median():.3f} | min {okl['dice'].min():.3f}")
        print(f"correlation au gabarit (ncc) : mediane {okl['ncc'].median():.3f} | min {okl['ncc'].min():.3f}")
    # controle : meme alignement que v2 ? (ecarts agreges, sans identifiant)
    try:
        v2 = pd.read_csv(os.path.join(a.base, "processed_v2", "preprocess_v2_log.csv"))
        m = okl.merge(v2[v2["status"] == "ok"], on="uid", suffixes=("", "_v2"))
        if len(m):
            dd = (m["dice"] - m["dice_v2"]).abs()
            print(f"accord avec v2 sur {len(m)} sujets : |ecart dice| mediane {dd.median():.4f}, max {dd.max():.4f}")
    except Exception as e:
        print("comparaison au log v2 impossible :", type(e).__name__)

    if a.qc:
        pick = []
        for co, g in tab.groupby("cohort"):
            pick += [u for u in g["uid"].head(a.qc) if u in set(okl["uid"])]
        P.save_qc(os.path.join(out_dir, "qc"), out_dir, pick)
        print(f"images de controle : {os.path.join(out_dir, 'qc')}")


if __name__ == "__main__":
    sys.exit(main())
