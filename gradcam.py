#!/usr/bin/env python3
"""
gradcam.py - cartes d'explicabilité Grad-CAM, MOYENNÉES par cohorte et par groupe (AD / CN).

Pour chaque sujet, Grad-CAM de la sortie "AD" au niveau d'un étage du réseau (par défaut l'étage 2 :
grille 16 x 16 x 16, ~ 12 mm par cellule ; l'étage 3 donne 8^3, plus grossier), moyenné sur les 5 réseaux des plis, remis à
l'échelle du sujet (maximum = 1) puis moyenné sur les sujets du groupe. Seules des cartes de groupe sont
écrites (n >= --min-n) : aucune carte ni image individuelle n'est enregistrée.
Cohortes : test interne ADNI (50 sujets du split de l'expérience), OASIS-1 et NACC (tous les sujets).

Quantification : "enrichissement" = activation moyenne dans une région divisée par l'activation moyenne dans
tout le cerveau (1 = répartition uniforme). Région cible : hippocampe + amygdale (atlas AAL3, téléchargé par nilearn ;
Harvard-Oxford en repli). Régions de comparaison, elles aussi centrales : thalamus, noyaux gris centraux, cervelet. Une activation qui n'est pas plus forte dans l'hippocampe que dans ces régions ne dit rien
de spécifique. Si l'atlas ne peut pas être téléchargé, le script se rabat sur une boîte approximative du lobe
temporal interne et une boîte de contrôle 50 mm plus haut (résultat alors beaucoup moins informatif).

Sorties : results/gradcam/<out>/ : cartes de groupe (.nii.gz, grille MNI 1,5 mm), figure PNG, tableau CSV.
Exemple :
  python3 gradcam.py --exp v2_r18 --out v2_r18
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from train import Net, load_set


def grid_coords(n, v=1.5, center=(0.0, -18.0, 18.0)):
    """Coordonnées MNI (mm) des centres de voxels : axes (droite, antérieur, supérieur), comme preprocess_v2."""
    ax = [c + v * (np.arange(n) - (n - 1) / 2.0) for c in center]
    return np.meshgrid(*ax, indexing="ij")


def _resampled_labels(img, n, gx, gy, gz):
    import nibabel as nib
    from nilearn import image
    aff = np.diag([1.5, 1.5, 1.5, 1.0])
    aff[:3, 3] = [gx[0, 0, 0], gy[0, 0, 0], gz[0, 0, 0]]
    res = image.resample_to_img(img, nib.Nifti1Image(np.zeros((n, n, n), np.float32), aff),
                                interpolation="nearest", copy_header=True, force_resample=True)
    return np.rint(res.get_fdata()).astype(int)


def build_rois(n, gx, gy, gz, data_dir):
    """Régions d'intérêt sur la grille de 128^3 : atlas AAL3 (ou Harvard-Oxford) si possible, sinon boîtes."""
    import nibabel as nib
    from nilearn import datasets
    try:  # 1) AAL3 : hippocampe, amygdale, thalamus, noyaux gris centraux, cervelet
        at = datasets.fetch_atlas_aal(data_dir=data_dir)
        img = at.maps if hasattr(at.maps, "get_fdata") else nib.load(at.maps)
        lab = _resampled_labels(img, n, gx, gy, gz)
        ids = {nm: int(i) for nm, i in zip(at.labels, at.indices)}

        def pick(*prefixes):
            return np.isin(lab, [v for k, v in ids.items() if any(k.lower().startswith(p) for p in prefixes)])
        rois = {"hippocampe+amygdale": pick("hippocampus", "amygdala"), "thalamus": pick("thal"),
                "noyaux gris centraux": pick("caudate", "putamen", "pallidum"),
                "cervelet": pick("cerebelum", "vermis")}
        if all(m.any() for m in rois.values()):
            print("atlas AAL3 : " + ", ".join(f"{k} {int(m.sum())} voxels" for k, m in rois.items()), flush=True)
            return rois, True
        print("atlas AAL3 : régions introuvables", flush=True)
    except Exception as e:
        print(f"atlas AAL3 indisponible ({type(e).__name__}: {str(e)[:80]})", flush=True)
    try:  # 2) Harvard-Oxford
        atlas = datasets.fetch_atlas_harvard_oxford("sub-maxprob-thr25-1mm", data_dir=data_dir)
        img = atlas.maps if hasattr(atlas.maps, "get_fdata") else nib.load(atlas.maps)
        lab = _resampled_labels(img, n, gx, gy, gz)
        names = list(atlas.labels)

        def pick2(*keys):
            return np.isin(lab, [i for i, nm in enumerate(names) if i > 0 and any(k in str(nm).lower() for k in keys)])
        rois = {"hippocampe+amygdale": pick2("hippocampus", "amygdala"), "thalamus": pick2("thalamus"),
                "tronc cerebral": pick2("brain-stem", "brain stem"),
                "noyaux gris centraux": pick2("caudate", "putamen", "pallidum")}
        if all(m.any() for m in rois.values()):
            print("atlas Harvard-Oxford : " + ", ".join(f"{k} {int(m.sum())} voxels" for k, m in rois.items()), flush=True)
            return rois, True
    except Exception as e:
        print(f"atlas Harvard-Oxford indisponible ({type(e).__name__})", flush=True)
    print("-> boîtes approximatives (résultat peu informatif)", flush=True)
    box = (np.abs(gx) >= 16) & (np.abs(gx) <= 36) & (gy >= -42) & (gy <= -6)
    return {"boite temporale interne (approx.)": box & (gz >= -28) & (gz <= -4),
            "boite controle (+50 mm)": box & (gz >= 22) & (gz <= 46)}, False


def gradcam_batch(model, xb, layer_idx):
    store = {}
    h = model.layers[layer_idx].register_forward_hook(lambda m, i, o: store.__setitem__("a", o))
    with torch.enable_grad():
        logit = model(xb)[:, 0]
        g = torch.autograd.grad(logit.sum(), store["a"])[0]
    h.remove()
    a = store["a"].detach()
    w = g.mean(dim=(2, 3, 4), keepdim=True)
    cam = F.relu((w * a).sum(1, keepdim=True))
    cam = F.interpolate(cam, size=xb.shape[2:], mode="trilinear", align_corners=False)[:, 0]
    mx = cam.flatten(1).max(1)[0].clamp_min(1e-8).view(-1, 1, 1, 1)
    return (cam / mx).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="DATA")
    ap.add_argument("--root", default="ALZHEIMER_RESEARCH")
    ap.add_argument("--exp", required=True)
    ap.add_argument("--proc", default="processed_v2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", type=int, default=2, choices=[2, 3, 4],
                    help="étage du réseau (2: grille 16^3, 3: 8^3, 4: 4^3)")
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--min-n", type=int, default=10)
    ap.add_argument("--qc-min-ncc", type=float, default=None)
    a = ap.parse_args()

    exp = os.path.join(a.root, "experiments", a.exp)
    cfg = json.load(open(os.path.join(exp, "config.json")))
    if cfg.get("arch", "small") != "small":
        raise SystemExit("gradcam.py ne gère que le réseau compact (--arch small)")
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models = []
    for k in range(cfg["folds"]):
        m = Net(cfg["width"]).to(dev)
        m.load_state_dict(torch.load(os.path.join(exp, f"fold{k}", "best.pt"), map_location=dev))
        models.append(m.eval())
    layer_idx = 2 * a.stage - 1  # sortie du 2e bloc de l'étage
    print(f"appareil {dev} | {len(models)} réseaux | étage {a.stage}", flush=True)

    tab = pd.read_csv(os.path.join(a.base, "manifests", "subjects_table.csv"))
    sp = pd.read_csv(os.path.join(exp, "split.csv"))
    excl = set()
    if a.qc_min_ncc is not None:
        lg = pd.read_csv(os.path.join(a.base, a.proc, "preprocess_v2_log.csv"))
        excl = set(lg[(lg["status"] == "ok") & (lg["ncc"] < a.qc_min_ncc)]["uid"])
        print(f"exclusion qualité (ncc < {a.qc_min_ncc}) : {len(excl)} sujet(s)", flush=True)
    cohorts = {"ADNI_test_interne": tab[tab["uid"].isin(sp[sp["role"] == "test"]["uid"])],
               "OASIS": tab[tab["cohort"] == "OASIS"], "NACC": tab[tab["cohort"] == "NACC"]}

    out_dir = os.path.join(a.root, "results", "gradcam", a.out)
    os.makedirs(out_dir, exist_ok=True)
    import nibabel as nib
    summary, maps, rois = [], {}, None
    for name, df in cohorts.items():
        df = df[~df["uid"].isin(excl)]
        uids, X, y = load_set(a.base, df, a.proc)
        if X is None:
            continue
        n = X.shape[-1]
        gx, gy, gz = grid_coords(n)
        if rois is None:
            rois, atlas_ok = build_rois(n, gx, gy, gz, os.path.join(a.root, "atlas"))
        acc = {g: dict(cam=np.zeros((n, n, n), np.float32), img=np.zeros((n, n, n), np.float32), k=0, enr={r: [] for r in rois})
               for g in (0, 1)}
        for i in range(0, len(uids), a.bs):
            xb = X[i:i + a.bs].float().to(dev)
            cam = np.mean([gradcam_batch(m, xb, layer_idx) for m in models], axis=0)
            xn = xb[:, 0].cpu().numpy()
            for j in range(len(xn)):
                g = int(y[i + j])
                brain = np.abs(xn[j] - xn[j][0, 0, 0]) > 1e-3
                cj = cam[j] / max(cam[j].max(), 1e-8)
                if brain.any() and cj[brain].mean() > 0:
                    for rn, rm in rois.items():
                        if (rm & brain).any():
                            acc[g]["enr"][rn].append(cj[rm & brain].mean() / cj[brain].mean())
                acc[g]["cam"] += cj
                acc[g]["img"] += xn[j]
                acc[g]["k"] += 1
        aff = np.diag([1.5, 1.5, 1.5, 1.0])
        aff[:3, 3] = [gx[0, 0, 0], gy[0, 0, 0], gz[0, 0, 0]]
        for g, lab in ((1, "AD"), (0, "CN")):
            d = acc[g]
            if d["k"] < a.min_n:
                print(f"{name} {lab} : {d['k']} sujets (< {a.min_n}) -> ignoré", flush=True)
                continue
            camm, imgm = d["cam"] / d["k"], d["img"] / d["k"]
            maps[(name, lab)] = (camm, imgm)
            nib.save(nib.Nifti1Image(camm, aff), os.path.join(out_dir, f"cam_{name}_{lab}.nii.gz"))
            nib.save(nib.Nifti1Image(imgm, aff), os.path.join(out_dir, f"moyenne_image_{name}_{lab}.nii.gz"))
            row = dict(cohorte=name, groupe=lab, n=d["k"])
            for rn, v in d["enr"].items():
                row[f"enrichissement_{rn}"] = float(np.mean(v)) if len(v) else np.nan
                row[f"ecart_type_{rn}"] = float(np.std(v, ddof=1)) if len(v) > 1 else np.nan
            summary.append(row)
            print(f"{name:<18} {lab}  n={d['k']:>3}  " + " | ".join(
                f"{rn} {np.mean(v):.2f}±{np.std(v, ddof=1):.2f}" for rn, v in d["enr"].items() if len(v) > 1), flush=True)
        if acc[1]["k"] >= a.min_n and acc[0]["k"] >= a.min_n:
            dd = []
            for rn in rois:
                x1, x0 = np.array(acc[1]["enr"][rn]), np.array(acc[0]["enr"][rn])
                sp_ = np.sqrt(((len(x1) - 1) * x1.var(ddof=1) + (len(x0) - 1) * x0.var(ddof=1)) / (len(x1) + len(x0) - 2))
                dd.append(f"{rn} {(x1.mean() - x0.mean()) / sp_:+.2f}")
            print(f"{name:<18} écart AD-CN (d de Cohen) : " + " | ".join(dd), flush=True)
    pd.DataFrame(summary).to_csv(os.path.join(out_dir, "resume.csv"), index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = [n for n in cohorts if (n, "AD") in maps and (n, "CN") in maps]
    if names:
        fig, axs = plt.subplots(len(names), 4, figsize=(13, 3.3 * len(names)), squeeze=False)
        n = maps[(names[0], "AD")][0].shape[0]
        gx, gy, gz = grid_coords(n)
        ix = lambda v, ax_: int(np.argmin(np.abs(np.unique(ax_) - v)))
        iy, iz, ixl = ix(-22, gy), ix(-14, gz), ix(-26, gx)
        views = {"cor": (lambda t: t[:, iy, :].T, "coronale y=-22"), "ax": (lambda t: t[:, :, iz].T, "axiale z=-14"),
                 "sag": (lambda t: t[ixl, :, :].T, "sagittale x=-26")}
        for r, name in enumerate(names):
            cam1, img1 = maps[(name, "AD")]
            cam0, img0 = maps[(name, "CN")]
            img = (img1 + img0) / 2
            brain = np.abs(img - img[0, 0, 0]) > 0.05
            diff = cam1 - cam0
            lim = max(np.abs(diff[brain]).max(), 1e-6)
            lo, hi = np.percentile(cam1[brain], [5, 99.5])
            for c, (kind, view) in enumerate((("AD", "cor"), ("diff", "cor"), ("diff", "ax"), ("diff", "sag"))):
                sl, vname = views[view]
                ax_ = axs[r, c]
                ax_.imshow(sl(img), cmap="gray", origin="lower")
                m = np.ma.masked_where(~sl(brain), sl(cam1 if kind == "AD" else diff))
                if kind == "AD":
                    ax_.imshow(m, cmap="hot", alpha=0.7, origin="lower", vmin=lo, vmax=hi)
                    ax_.set_title(f"{name} | AD (activation) | {vname}", fontsize=8)
                else:
                    ax_.imshow(m, cmap="bwr", alpha=0.7, origin="lower", vmin=-lim, vmax=lim)
                    ax_.set_title(f"{name} | AD moins CN (±{lim:.2f}) | {vname}", fontsize=8)
                ax_.axis("off")
                if view != "sag":
                    ax_.text(2, 2, "G", color="w", fontsize=8)
                    ax_.text(n - 8, 2, "D", color="w", fontsize=8)
        fig.suptitle("Grad-CAM moyen par groupe (sortie AD) : colonne 1 = activation moyenne des AD, "
                     "autres colonnes = différence AD moins CN (rouge : plus forte chez les AD)", fontsize=9)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "gradcam_groupes.png"), dpi=140)
    print(f"\nsorties : {out_dir}\nRappel : cartes grossières (étage {a.stage}) ; "
          f"une moyenne de groupe ne dit rien d'un sujet individuel.")


if __name__ == "__main__":
    main()
