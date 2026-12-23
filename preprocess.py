#!/usr/bin/env python3
"""
preprocess.py v1 - prétraitement IDENTIQUE pour ADNI, OASIS et NACC.

Pour chaque ligne de manifests/subjects_table.csv :
  1. charge l'image (NIfTI ou Analyze .img/.hdr), garde le 1er volume si 4D,
  2. réoriente en RAS (axes : droite, anterieur, superieur),
  3. rééchantillonne à --voxel mm isotrope (defaut 1.5, interpolation lineaire),
  4. masque de la tête (seuil d'Otsu + plus grande composante + trous remplis),
  5. recadre / complète à --size^3 (defaut 128^3 = 192 mm) :
       x, y centrés sur la tête, z ancré sur le sommet du crâne,
  6. normalise l'intensité : écrêtage percentiles 1-99,5 puis z-score sur la tête,
  7. écrit processed/<uid>.npy en float16.

Limites assumées (v1) : pas de correction de biais N4, pas de recalage au gabarit
MNI, pas de retrait du crâne. À documenter dans l'article ; la v2 les ajoutera.

Le journal ne contient que des comptes. Les noms de fichiers sont des uid pseudonymisés.

Exemples :
  python3.13 preprocess.py --limit 5 --qc 2       # test rapide sur 5 sujets
  python3.13 preprocess.py --workers 8            # tout, en parallèle
  python3.13 preprocess.py --cohorts ADNI OASIS
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import nibabel as nib
import numpy as np
import pandas as pd
from nibabel.processing import resample_to_output
from scipy import ndimage as ndi


# ----------------------------------------------------------------------------
def otsu(x, bins=256):
    hist, edges = np.histogram(x, bins=bins)
    centers = (edges[:-1] + edges[1:]) / 2.0
    hist = hist.astype(np.float64)
    w1 = np.cumsum(hist)
    w2 = np.cumsum(hist[::-1])[::-1]
    m1 = np.cumsum(hist * centers) / np.maximum(w1, 1e-9)
    m2 = (np.cumsum((hist * centers)[::-1]) / np.maximum(w2[::-1], 1e-9))[::-1]
    var = w1[:-1] * w2[1:] * (m1[:-1] - m2[1:]) ** 2
    return centers[int(np.argmax(var))]


def load_3d(path):
    img = nib.load(path)
    arr = np.asanyarray(img.dataobj).astype(np.float32)
    while arr.ndim > 3:
        arr = arr[..., 0]
    if arr.ndim != 3:
        raise ValueError("image non 3D")
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    affine = img.affine
    if path.lower().endswith((".img", ".hdr")):
        # OASIS-1 brut (Analyze) : l'en-tete ne donne AUCUNE orientation fiable.
        # Axes du tableau : 0 = anterieur, 1 = superieur, 2 = gauche-droite
        # (acquisition sagittale 256x256x128). On construit l'affine RAS+ correspondant.
        z = img.header.get_zooms()[:3]
        affine = np.array([[0.0, 0.0, z[2], 0.0],
                           [z[0], 0.0, 0.0, 0.0],
                           [0.0, z[1], 0.0, 0.0],
                           [0.0, 0.0, 0.0, 1.0]])
    return nib.Nifti1Image(arr, affine)


def head_mask(data):
    hi = np.percentile(data, 99.5)
    clipped = np.clip(data, 0, hi)
    smooth = ndi.gaussian_filter(clipped, 1.0)
    thr = otsu(smooth[smooth > 0] if (smooth > 0).any() else smooth.ravel())
    m = smooth > thr
    m = ndi.binary_opening(m, iterations=2)
    lab, n = ndi.label(m)
    if n == 0:
        raise ValueError("masque vide")
    sizes = ndi.sum(m, lab, index=np.arange(1, n + 1))
    m = lab == (1 + int(np.argmax(sizes)))
    # trous remplis coupe par coupe (plus robuste que le 3D si le crane est ouvert)
    m = ndi.binary_fill_holes(m)
    return m


def window_copy(src, start, size):
    """Copie src dans un cube vide size^3, en démarrant à 'start' (peut être négatif)."""
    out = np.zeros((size, size, size), dtype=np.float32)
    s_lo = [max(0, s) for s in start]
    d_lo = [max(0, -s) for s in start]
    ext = [min(src.shape[i] - s_lo[i], size - d_lo[i]) for i in range(3)]
    if min(ext) <= 0:
        raise ValueError("fenetre hors image")
    out[d_lo[0]:d_lo[0] + ext[0], d_lo[1]:d_lo[1] + ext[1], d_lo[2]:d_lo[2] + ext[2]] = \
        src[s_lo[0]:s_lo[0] + ext[0], s_lo[1]:s_lo[1] + ext[1], s_lo[2]:s_lo[2] + ext[2]]
    return out


def process_one(args):
    uid, src, dst, voxel, size = args
    t0 = time.time()
    if os.path.isfile(dst) and os.path.getsize(dst) > 0:
        return uid, "skip", "", 0.0
    try:
        img = nib.as_closest_canonical(load_3d(src))
        img = resample_to_output(img, voxel_sizes=voxel, order=1, mode="constant", cval=0.0)
        data = np.asarray(img.dataobj, dtype=np.float32)
        mask = head_mask(data)
        fg = data[mask]
        lo, hi = np.percentile(fg, [1.0, 99.5])
        if hi <= lo:
            raise ValueError("intensites degenerees")
        data = np.clip(data, lo, hi)
        mu, sd = data[mask].mean(), data[mask].std() + 1e-6
        data = (data - mu) / sd
        data[~mask] = (lo - mu) / sd  # fond = valeur basse constante

        xs = np.where(mask.any(axis=(1, 2)))[0]
        ys = np.where(mask.any(axis=(0, 2)))[0]
        zs = np.where(mask.any(axis=(0, 1)))[0]
        cx, cy, ztop = (xs[0] + xs[-1]) // 2, (ys[0] + ys[-1]) // 2, zs[-1]
        start = (cx - size // 2, cy - size // 2, ztop - size + 1 + 4)  # 4 voxels de marge au-dessus
        bg = (lo - mu) / sd
        vol = window_copy(data - bg, start, size) + bg
        if not np.isfinite(vol).all():
            raise ValueError("valeurs non finies")
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        tmp = dst + ".tmp.npy"
        np.save(tmp, vol.astype(np.float16))
        os.replace(tmp, dst)
        return uid, "ok", "", time.time() - t0
    except Exception as e:  # une image defectueuse ne doit pas arreter le lot
        return uid, "erreur", f"{type(e).__name__}: {str(e)[:80]}", time.time() - t0


def save_qc(base, df, n_per_cohort, outdir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(outdir, exist_ok=True)
    for co, g in df.groupby("cohort"):
        for _, r in g.head(n_per_cohort).iterrows():
            p = os.path.join(base, "processed", f"{r['uid']}.npy")
            if not os.path.isfile(p):
                continue
            v = np.load(p).astype(np.float32)
            c = [s // 2 for s in v.shape]
            fig, ax = plt.subplots(1, 3, figsize=(9, 3))
            for a, sl, t in zip(ax, (v[c[0]], v[:, c[1]], v[:, :, c[2]]),
                                ("sagittal", "coronal", "axial")):
                a.imshow(np.rot90(sl), cmap="gray")
                a.set_title(f"{r['uid']} {t}", fontsize=7)
                a.axis("off")
            fig.savefig(os.path.join(outdir, f"{r['uid']}.png"), dpi=80, bbox_inches="tight")
            plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="DATA")
    ap.add_argument("--cohorts", nargs="+", default=["ADNI", "OASIS", "NACC"])
    ap.add_argument("--voxel", type=float, default=1.5)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    ap.add_argument("--limit", type=int, default=0, help="n premiers sujets par cohorte (test)")
    ap.add_argument("--qc", type=int, default=0, help="n images de contrôle par cohorte")
    a = ap.parse_args()

    tab = pd.read_csv(os.path.join(a.base, "manifests", "subjects_table.csv"))
    tab = tab[tab["cohort"].isin(a.cohorts)]
    if a.limit:
        tab = tab.groupby("cohort", group_keys=False).head(a.limit)
    jobs = []
    for _, r in tab.iterrows():
        src = os.path.join(a.base, r["image_path"])
        if not os.path.isfile(src):
            continue
        jobs.append((r["uid"], src, os.path.join(a.base, "processed", f"{r['uid']}.npy"),
                     a.voxel, a.size))
    print(f"sujets dans le tableau : {len(tab)} | images trouvées : {len(jobs)} "
          f"| workers : {a.workers}", flush=True)
    res = []
    t0 = time.time()
    with Pool(a.workers) as pool:
        for i, out in enumerate(pool.imap_unordered(process_one, jobs, chunksize=1), 1):
            res.append(out)
            if i % 25 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)} ({time.time() - t0:.0f} s)", flush=True)
    log = pd.DataFrame(res, columns=["uid", "status", "detail", "seconds"])
    os.makedirs(os.path.join(a.base, "processed"), exist_ok=True)
    log.to_csv(os.path.join(a.base, "processed", "preprocess_log.csv"), index=False)
    print("\n=== RESUME (comptes seulement) ===")
    print(log["status"].value_counts().to_string())
    if (log["status"] == "erreur").any():
        print("types d'erreurs :")
        print(log[log["status"] == "erreur"]["detail"].str.split(":").str[0]
              .value_counts().to_string())
    if a.qc:
        save_qc(a.base, tab, a.qc, os.path.join(a.base, "processed", "qc"))
        print(f"images de contrôle : {os.path.join(a.base, 'processed', 'qc')}")


if __name__ == "__main__":
    sys.exit(main())
