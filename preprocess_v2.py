#!/usr/bin/env python3
"""
preprocess_v2.py - prétraitement v2, IDENTIQUE pour ADNI, OASIS et NACC.

Pour chaque ligne de manifests/subjects_table.csv (comme preprocess.py v1) :
  A. charge l'image (NIfTI ou Analyze), réoriente en RAS, garde le 1er volume si 4D,
     correction du biais d'intensité N4 (SimpleITK, masque de la tête, pyramide x4),
  B. extraction du cerveau avec HD-BET (GPU), par lots,
  C. recalage AFFINE (rigide puis 12 ddl, information mutuelle) sur le gabarit
     MNI152 1 mm (celui livré avec nilearn, sans téléchargement), rééchantillonnage
     en 128^3 a 1,5 mm dans l'espace MNI (boite centrée sur le cerveau),
     normalisation z-score dans le cerveau (écrêtage percentiles 1-99,5),
  -> <base>/processed_v2/<uid>.npy en float16 (meme format que v1 : train.py --proc processed_v2).

Contrôle qualité (comptes et métriques seulement, aucun identifiant réel) :
  dice = recouvrement du masque cerveau recalé avec le masque MNI, ncc = corrélation avec le
  gabarit dans le masque. Sujets avec dice < --dice-min marqués 'a_verifier' (conservés,
  à examiner dans processed_v2/qc/).

Les intermédiaires (work_v2/) sont effacés après chaque lot pour économiser le disque.
Reprise automatique : les sujets déjà dans processed_v2/ sont sautés.

Installation sur le pod (une fois) :
  pip install SimpleITK nilearn hd-bet nnunetv2
  Les poids de HD-BET (~quelques centaines de Mo) sont telechargés au premier lancement
  dans <base>/../tools/home/hd-bet_params (persistant sur le volume).

Exemples :
  python3 preprocess_v2.py --limit 2 --qc 2         # test : 2 sujets par cohorte
  nohup python3 preprocess_v2.py > preprocess_v2.log 2>&1 &
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from multiprocessing import Pool

import nibabel as nib
import numpy as np
import pandas as pd
import SimpleITK as sitk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import head_mask, load_3d  # noqa: E402  (chargement identique à la v1)

FLIP = np.diag([-1.0, -1.0, 1.0])  # RAS <-> LPS
GRID = dict(size=128, voxel=1.5, center_ras=(0.0, -18.0, 18.0))  # boîte 192 mm autour du cerveau MNI


# ----------------------------------------------------------------------------
# utilitaires
# ----------------------------------------------------------------------------
def to_sitk(arr, affine):
    """tableau (x,y,z) + affine RAS (nibabel) -> image SimpleITK (LPS) géométriquement identique."""
    A = np.asarray(affine, dtype=float)
    M = A[:3, :3]
    sp = np.linalg.norm(M, axis=0)
    R = M / sp
    img = sitk.GetImageFromArray(np.ascontiguousarray(np.asarray(arr).transpose(2, 1, 0), dtype=np.float32))
    img.SetSpacing([float(s) for s in sp])
    img.SetDirection([float(v) for v in (FLIP @ R).flatten()])
    img.SetOrigin([float(v) for v in (FLIP @ A[:3, 3])])
    return img


def ref_grid():
    """Image de référence 128^3 / 1,5 mm, axes (droite, antérieur, supérieur) = convention v1."""
    n, v = GRID["size"], GRID["voxel"]
    c = np.array(GRID["center_ras"], dtype=float)
    org_ras = c - v * (n - 1) / 2.0
    ref = sitk.Image([n, n, n], sitk.sitkFloat32)
    ref.SetSpacing([v] * 3)
    ref.SetDirection([float(x) for x in FLIP.flatten()])
    ref.SetOrigin([float(x) for x in (FLIP @ org_ras)])
    return ref


def to_iso(img, mm):
    sm = sitk.SmoothingRecursiveGaussian(img, mm * 0.5)
    size = [max(2, int(round(s * p / mm))) for s, p in zip(img.GetSize(), img.GetSpacing())]
    return sitk.Resample(sm, size, sitk.Transform(), sitk.sitkLinear, img.GetOrigin(),
                         [mm] * 3, img.GetDirection(), 0.0, sitk.sitkFloat32)


_TPL = {}


def get_template():
    """Gabarit MNI152 (cerveau) 1 mm et masque : fournis avec nilearn, sans réseau."""
    if not _TPL:
        from nilearn import datasets
        t = datasets.load_mni152_template(resolution=1)
        m = datasets.load_mni152_brain_mask(resolution=1)
        tpl = to_sitk(np.asarray(t.dataobj, dtype=np.float32), t.affine)
        msk = sitk.Cast(to_sitk(np.asarray(m.dataobj, dtype=np.float32), m.affine) > 0.5, sitk.sitkUInt8)
        ref = ref_grid()
        _TPL["fixed2"] = to_iso(tpl, 2.0)
        _TPL["tpl_grid"] = sitk.GetArrayFromImage(
            sitk.Resample(tpl, ref, sitk.Transform(), sitk.sitkLinear, 0.0)).transpose(2, 1, 0)
        _TPL["mask_grid"] = sitk.GetArrayFromImage(
            sitk.Resample(msk, ref, sitk.Transform(), sitk.sitkNearestNeighbor, 0)).transpose(2, 1, 0) > 0
    return _TPL


def _init_worker():
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)


# ----------------------------------------------------------------------------
# A. N4
# ----------------------------------------------------------------------------
def n4_one(args):
    uid, src, dst = args
    t0 = time.time()
    if os.path.isfile(dst) and os.path.getsize(dst) > 0:
        return uid, "skip", "", 0.0
    try:
        img = nib.as_closest_canonical(load_3d(src))
        arr = np.maximum(np.asarray(img.dataobj, dtype=np.float32), 0.0)
        mask = head_mask(arr)
        full = to_sitk(arr, img.affine)
        m = sitk.Cast(to_sitk(mask.astype(np.float32), img.affine) > 0.5, sitk.sitkUInt8)
        f = [4 if s >= 64 else 1 for s in full.GetSize()]
        small, msmall = sitk.Shrink(full, f), sitk.Shrink(m, f)
        corr = sitk.N4BiasFieldCorrectionImageFilter()
        corr.SetMaximumNumberOfIterations([50, 50, 25])
        corr.Execute(small, msmall)
        out = sitk.Cast(full / sitk.Exp(corr.GetLogBiasFieldAsImage(full)), sitk.sitkFloat32)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst[:-7] + ".tmp.nii.gz"
        sitk.WriteImage(out, tmp, True, 1)
        os.replace(tmp, dst)
        return uid, "ok", "", time.time() - t0
    except Exception as e:
        return uid, "erreur", f"N4 {type(e).__name__}: {str(e)[:80]}", time.time() - t0


# ----------------------------------------------------------------------------
# B. HD-BET
# ----------------------------------------------------------------------------
def run_hdbet(in_dir, out_dir, device, no_tta, home):
    exe = shutil.which("hd-bet")
    if exe is None:
        raise SystemExit("hd-bet introuvable : pip install hd-bet nnunetv2")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(home, exist_ok=True)
    cmd = [exe, "-i", in_dir, "-o", out_dir, "--save_bet_mask", "-device", device]
    if no_tta:
        cmd.append("--disable_tta")
    env = dict(os.environ, HOME=home)  # poids HD-BET gardés sur le volume
    r = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if r.returncode != 0:
        print(r.stdout[-1500:], flush=True)
        raise SystemExit(f"hd-bet a échoué (code {r.returncode})")


# ----------------------------------------------------------------------------
# C. recalage + rééchantillonnage + normalisation
# ----------------------------------------------------------------------------
def _register(fixed2, moving2, mode):
    rigid = sitk.Euler3DTransform()
    init = sitk.CenteredTransformInitializer(fixed2, moving2, rigid, mode)

    def stage(initial, shrink, sigma, lr, iters):
        R = sitk.ImageRegistrationMethod()
        R.SetMetricAsMattesMutualInformation(50)
        R.SetMetricSamplingStrategy(R.RANDOM)
        R.SetMetricSamplingPercentage(0.2, 42)
        R.SetInterpolator(sitk.sitkLinear)
        R.SetOptimizerAsRegularStepGradientDescent(lr, 1e-3, iters, 0.5, 1e-8)
        R.SetOptimizerScalesFromPhysicalShift()
        R.SetShrinkFactorsPerLevel(shrink)
        R.SetSmoothingSigmasPerLevel(sigma)
        R.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
        R.SetInitialTransform(initial, inPlace=True)  # 'initial' est optimisé sur place
        R.Execute(fixed2, moving2)
        return initial

    e = stage(init, [4, 2, 1], [2, 1, 0], 2.0, 150)
    aff = sitk.AffineTransform(3)
    aff.SetMatrix(e.GetMatrix())
    aff.SetTranslation(e.GetTranslation())
    aff.SetCenter(e.GetCenter())
    return stage(aff, [2, 1], [1, 0], 1.0, 150)


def _dice(a, b):
    return 2.0 * float((a & b).sum()) / max(float(a.sum() + b.sum()), 1.0)


def register_one(args):
    uid, bet_img, bet_mask, dst = args
    t0 = time.time()
    if os.path.isfile(dst) and os.path.getsize(dst) > 0:
        return uid, "skip", "", 0.0, np.nan, np.nan, np.nan
    try:
        T = get_template()
        img = sitk.ReadImage(bet_img, sitk.sitkFloat32)
        msk = sitk.Cast(sitk.ReadImage(bet_mask) > 0, sitk.sitkUInt8)
        vol_l = float(sitk.GetArrayFromImage(msk).sum()) * float(np.prod(msk.GetSpacing())) / 1e6
        if vol_l < 0.5 or vol_l > 2.5:
            raise ValueError(f"volume cerveau implausible ({vol_l:.2f} L)")
        moving2 = to_iso(img, 2.0)
        ref = ref_grid()
        best = None
        for mode in (sitk.CenteredTransformInitializerFilter.MOMENTS,
                     sitk.CenteredTransformInitializerFilter.GEOMETRY):
            tx = _register(T["fixed2"], moving2, mode)
            wm = sitk.GetArrayFromImage(sitk.Resample(msk, ref, tx, sitk.sitkNearestNeighbor, 0)
                                        ).transpose(2, 1, 0) > 0
            d = _dice(wm, T["mask_grid"])
            if best is None or d > best[0]:
                best = (d, tx, wm)
            if best[0] >= 0.80:  # bon recalage : inutile d'essayer l'autre initialisation
                break
        dice, tx, wm = best
        data = sitk.GetArrayFromImage(sitk.Resample(img, ref, tx, sitk.sitkLinear, 0.0)).transpose(2, 1, 0)
        if wm.sum() < 1000:
            raise ValueError("masque recalé vide")
        fg = data[wm]
        lo, hi = np.percentile(fg, [1.0, 99.5])
        if hi <= lo:
            raise ValueError("intensites degenerees")
        data = np.clip(data, lo, hi)
        mu, sd = data[wm].mean(), data[wm].std() + 1e-6
        vol = ((data - mu) / sd).astype(np.float32)
        vol[~wm] = (lo - mu) / sd  # fond = valeur basse constante (convention v1)
        if not np.isfinite(vol).all():
            raise ValueError("valeurs non finies")
        both = wm & T["mask_grid"]
        ncc = float(np.corrcoef(data[both], T["tpl_grid"][both])[0, 1]) if both.sum() > 1000 else np.nan
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".tmp.npy"
        np.save(tmp, vol.astype(np.float16))
        os.replace(tmp, dst)
        return uid, "ok", "", time.time() - t0, dice, ncc, vol_l
    except Exception as e:
        return uid, "erreur", f"recalage {type(e).__name__}: {str(e)[:80]}", time.time() - t0, np.nan, np.nan, np.nan


# ----------------------------------------------------------------------------
# contrôle visuel
# ----------------------------------------------------------------------------
def save_qc(outdir, base_out, uids):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    T = get_template()
    mk = T["mask_grid"]
    os.makedirs(outdir, exist_ok=True)
    c = [s // 2 for s in mk.shape]
    c = [int(round(np.mean(np.where(mk.any(axis=tuple(j for j in range(3) if j != i)))[0]))) for i in range(3)]
    for u in uids:
        p = os.path.join(base_out, f"{u}.npy")
        if not os.path.isfile(p):
            continue
        v = np.load(p).astype(np.float32)
        fig, ax = plt.subplots(1, 3, figsize=(9, 3))
        for a, (sl, ml), t in zip(ax, ((v[c[0]], mk[c[0]]), (v[:, c[1]], mk[:, c[1]]), (v[:, :, c[2]], mk[:, :, c[2]])),
                                  ("sagittal", "coronal", "axial")):
            a.imshow(np.rot90(sl), cmap="gray")
            a.contour(np.rot90(ml.astype(float)), levels=[0.5], colors="r", linewidths=0.6)
            a.set_title(f"{u} {t}", fontsize=7)
            a.axis("off")
        fig.savefig(os.path.join(outdir, f"{u}.png"), dpi=80, bbox_inches="tight")
        plt.close(fig)


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="DATA")
    ap.add_argument("--cohorts", nargs="+", default=["ADNI", "OASIS", "NACC"])
    ap.add_argument("--limit", type=int, default=0, help="n premiers sujets par cohorte (test)")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--chunk", type=int, default=100, help="sujets par lot (borne l'espace disque)")
    ap.add_argument("--device", default="cuda", help="cuda ou cpu (HD-BET)")
    ap.add_argument("--no-tta", action="store_true", help="HD-BET sans augmentation au test (plus rapide)")
    ap.add_argument("--out", default="processed_v2")
    ap.add_argument("--qc", type=int, default=0, help="n images de contrôle par cohorte")
    ap.add_argument("--dice-min", type=float, default=0.85)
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
    print(f"sujets dans le tableau : {len(tab)} | à traiter : {len(todo)} | workers : {a.workers} "
          f"| lot : {a.chunk}", flush=True)
    get_template()  # échoue tôt si nilearn est absent
    rows, t_all = [], time.time()
    os.makedirs(out_dir, exist_ok=True)

    for ci in range(0, len(todo), a.chunk):
        ch = todo[ci:ci + a.chunk]
        wd = os.path.join(a.base, "work_v2", f"lot{ci // a.chunk}")
        in_d, bet_d = os.path.join(wd, "in"), os.path.join(wd, "bet")
        os.makedirs(in_d, exist_ok=True)
        print(f"\n--- lot {ci // a.chunk + 1}/{(len(todo) + a.chunk - 1) // a.chunk} ({len(ch)} sujets) ---", flush=True)

        t0 = time.time()
        jobs = [(u, s, os.path.join(in_d, f"{u}.nii.gz")) for u, s in ch]
        with Pool(a.workers, initializer=_init_worker) as pool:
            res_a = pool.map(n4_one, jobs, chunksize=1)
        ok_a = [r[0] for r in res_a if r[1] in ("ok", "skip")]
        rows += [(r[0], r[1], r[2], r[3], np.nan, np.nan, np.nan) for r in res_a if r[1] == "erreur"]
        print(f"  A. N4 : {len(ok_a)}/{len(ch)} ok ({time.time() - t0:.0f} s)", flush=True)

        t0 = time.time()
        have = {f[:-7] for f in os.listdir(bet_d)} if os.path.isdir(bet_d) else set()
        if any(u not in have or f"{u}_bet" not in have for u in ok_a):
            run_hdbet(in_d, bet_d, a.device, a.no_tta, home)
        have = set(os.listdir(bet_d)) if os.path.isdir(bet_d) else set()
        ok_b = [u for u in ok_a if f"{u}.nii.gz" in have and f"{u}_bet.nii.gz" in have]
        rows += [(u, "erreur", "HD-BET sans sortie", 0.0, np.nan, np.nan, np.nan) for u in ok_a if u not in ok_b]
        print(f"  B. HD-BET : {len(ok_b)}/{len(ok_a)} ok ({time.time() - t0:.0f} s)", flush=True)

        t0 = time.time()
        jobs = [(u, os.path.join(bet_d, f"{u}.nii.gz"), os.path.join(bet_d, f"{u}_bet.nii.gz"),
                 os.path.join(out_dir, f"{u}.npy")) for u in ok_b]
        with Pool(a.workers, initializer=_init_worker) as pool:
            res_c = pool.map(register_one, jobs, chunksize=1)
        rows += res_c
        n_ok = sum(1 for r in res_c if r[1] == "ok")
        print(f"  C. recalage : {n_ok}/{len(ok_b)} ok ({time.time() - t0:.0f} s) | "
              f"total {time.time() - t_all:.0f} s", flush=True)
        if not a.keep_tmp:
            shutil.rmtree(wd, ignore_errors=True)
    shutil.rmtree(os.path.join(a.base, "work_v2"), ignore_errors=True) if not a.keep_tmp else None

    log = pd.DataFrame(rows, columns=["uid", "status", "detail", "seconds", "dice", "ncc", "volume_L"])
    lp = os.path.join(out_dir, "preprocess_v2_log.csv")
    if os.path.isfile(lp):  # on garde l'historique des lots précédents
        old = pd.read_csv(lp)
        log = pd.concat([old[~old["uid"].isin(log["uid"])], log], ignore_index=True)
    log["a_verifier"] = (log["status"] == "ok") & (log["dice"] < a.dice_min)
    log.to_csv(lp, index=False)

    print("\n=== RESUME (comptes seulement) ===")
    print(log["status"].value_counts().to_string())
    okl = log[log["status"] == "ok"]
    if len(okl):
        print(f"dice (masque recalé vs MNI) : médiane {okl['dice'].median():.3f} | min {okl['dice'].min():.3f} "
              f"| < {a.dice_min} : {int((okl['dice'] < a.dice_min).sum())}")
        print(f"corrélation au gabarit (ncc) : médiane {okl['ncc'].median():.3f} | min {okl['ncc'].min():.3f}")
        print(f"volume du cerveau (L) : médiane {okl['volume_L'].median():.2f} "
              f"[{okl['volume_L'].min():.2f}-{okl['volume_L'].max():.2f}]")
    if (log["status"] == "erreur").any():
        print("types d'erreurs :")
        print(log[log["status"] == "erreur"]["detail"].str.split(":").str[0].value_counts().to_string())

    if a.qc or (log["a_verifier"]).any():
        pick = list(log[log["a_verifier"]]["uid"][:30])
        if a.qc:
            for co, g in tab.groupby("cohort"):
                pick += [u for u in g["uid"].head(a.qc) if u in set(okl["uid"])]
        save_qc(os.path.join(out_dir, "qc"), out_dir, list(dict.fromkeys(pick)))
        print(f"images de contrôle : {os.path.join(out_dir, 'qc')}")


if __name__ == "__main__":
    sys.exit(main())
