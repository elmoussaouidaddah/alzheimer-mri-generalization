#!/usr/bin/env python3
"""
calibration.py - calibration des probabilités et comportement du seuil, par jeu et par expérience.

Pour chaque expérience (--exps, par ex. les 5 graines d'une même configuration) et chaque jeu
(validation ADNI hors-pli, test interne ADNI, OASIS, NACC), on calcule à partir des prédictions
déjà enregistrées (aucun GPU, aucune donnée d'image) :
  * Brier (plus bas = mieux) et sa référence "prévalence constante" ;
  * ECE (erreur de calibration, 5 classes d'effectifs égaux) ;
  * pente et intercept de calibration (régression logistique du vrai label sur logit(p)) :
    pente 1 / intercept 0 = calibré ; pente < 1 = trop sûr de lui ; intercept > 0 = sous-estime l'AD ;
  * à seuil FIXE (Youden sur ADNI hors-pli) : part prédite AD vs part réelle d'AD, sensibilité, spécificité ;
  * à seuil PROPRE à la cohorte (Youden sur la cohorte elle-même) : borne optimiste, EXPLORATOIRE
    (utilise les étiquettes de la cohorte : ne pas présenter comme performance de généralisation).
Sorties : results/metrics/calibration_<out>.csv (une ligne par expérience x jeu),
          results/metrics/calibration_<out>_resume.csv (moyenne ± écart-type entre expériences),
          results/figures/calibration_<out>.png (courbes de fiabilité, 1re expérience).

Exemple :
  python3 calibration.py --exps v2_r18 v2_r18_s1 v2_r18_s2 v2_r18_s3 v2_r18_s4 --out v2_5graines
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve

SETS = ["ADNI_validation_hors_pli", "ADNI_test_interne", "OASIS", "NACC"]


def qc_excluded(base, min_ncc, proc="processed_v2"):
    """Sujets exclus par la règle qualité : corrélation avec le gabarit (ncc) < min_ncc dans le journal du
    prétraitement v2. Renvoie l'ensemble des identifiants (jamais affichés) et affiche seulement des comptes."""
    if min_ncc is None:
        return set()
    lg = pd.read_csv(os.path.join(base, proc, "preprocess_v2_log.csv"))
    bad = lg[(lg["status"] == "ok") & (lg["ncc"] < min_ncc)]
    cnt = bad["uid"].str.split("_").str[0].value_counts().to_dict()
    print(f"exclusion qualité (ncc < {min_ncc}) : {len(bad)} sujet(s) {cnt if cnt else ''}", flush=True)
    return set(bad["uid"])


def youden(y, p):
    fpr, tpr, th = roc_curve(y, p)
    return float(th[np.argmax(tpr - fpr)])


def sets_for(exp_dir):
    files = sorted(glob.glob(os.path.join(exp_dir, "preds_fold*.csv")))
    if not files:
        raise SystemExit(f"aucun preds_fold*.csv dans {exp_dir}")
    P = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    oof = P[P["split"] == "val"]
    assert oof["uid"].is_unique, "un sujet de validation apparaît dans plusieurs plis"
    out = {"ADNI_validation_hors_pli": oof[["uid", "label", "prob"]]}
    for name, g in P[P["split"] != "val"].groupby("split"):
        e = g.groupby("uid", as_index=False).agg(label=("label", "first"), prob=("prob", "mean"))
        out[{"test": "ADNI_test_interne"}.get(name, name.replace("ext_", ""))] = e
    return out


def reliability(y, p, nb=5):
    """Classes d'effectifs égaux -> (proba moyenne prédite, fréquence observée, effectif)."""
    o = np.argsort(p)
    bins = np.array_split(o, nb)
    return (np.array([p[b].mean() for b in bins]), np.array([y[b].mean() for b in bins]),
            np.array([len(b) for b in bins]))


def ece(y, p, nb=5):
    mp, fo, n = reliability(y, p, nb)
    return float(np.sum(n * np.abs(mp - fo)) / n.sum())


def slope_intercept(y, p):
    z = np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6))).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(z, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def sens_spec(y, p, thr):
    pos = p >= thr
    return (float(pos[y == 1].mean()) if (y == 1).any() else np.nan,
            float((~pos)[y == 0].mean()) if (y == 0).any() else np.nan, float(pos.mean()))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="ALZHEIMER_RESEARCH")
    ap.add_argument("--exps", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--base", default="DATA")
    ap.add_argument("--qc-min-ncc", type=float, default=None,
                    help="exclure les sujets dont la corrélation avec le gabarit (prétraitement v2) est inférieure à ce seuil")
    a = ap.parse_args()

    rows, first = [], None
    excl = qc_excluded(a.base, a.qc_min_ncc)
    for ex in a.exps:
        S = sets_for(os.path.join(a.root, "experiments", ex))
        S = {k: v[~v["uid"].isin(excl)] for k, v in S.items()}
        first = first or S
        thr = youden(S[SETS[0]]["label"].to_numpy(), S[SETS[0]]["prob"].to_numpy())
        for name in SETS:
            if name not in S:
                continue
            y, p = S[name]["label"].to_numpy().astype(int), S[name]["prob"].to_numpy()
            if len(set(y)) < 2:
                continue
            sl, ic = slope_intercept(y, p)
            se, sp, pr = sens_spec(y, p, thr)
            thr_c = youden(y, p)
            se_c, sp_c, _ = sens_spec(y, p, thr_c)
            rows.append(dict(exp=ex, jeu=name, n=len(y), prevalence_AD=y.mean(),
                             brier=float(np.mean((p - y) ** 2)),
                             brier_prevalence_seule=float(np.mean((y.mean() - y) ** 2)),
                             ece=ece(y, p), pente=sl, intercept=ic, seuil_ADNI=thr,
                             part_predite_AD=pr, sens_seuil_ADNI=se, spec_seuil_ADNI=sp,
                             bacc_seuil_ADNI=(se + sp) / 2, seuil_cohorte_exploratoire=thr_c,
                             bacc_seuil_cohorte_exploratoire=(se_c + sp_c) / 2))
    D = pd.DataFrame(rows)
    mdir = os.path.join(a.root, "results", "metrics")
    fdir = os.path.join(a.root, "results", "figures")
    os.makedirs(mdir, exist_ok=True)
    os.makedirs(fdir, exist_ok=True)
    D.to_csv(os.path.join(mdir, f"calibration_{a.out}.csv"), index=False)

    num = [c for c in D.columns if c not in ("exp", "jeu")]
    R = D.groupby("jeu", sort=False)[num].agg(["mean", "std"])
    R.columns = [f"{c}_{s}" for c, s in R.columns]
    R.to_csv(os.path.join(mdir, f"calibration_{a.out}_resume.csv"))

    print(f"{len(a.exps)} expérience(s) ; moyenne ± écart-type entre expériences "
          f"(l'écart-type reflète initialisation + découpage ADNI, pas l'incertitude d'échantillonnage)\n")
    show = [("brier", "Brier"), ("brier_prevalence_seule", "Brier réf."), ("ece", "ECE"),
            ("pente", "pente"), ("intercept", "intercept"), ("part_predite_AD", "% prédit AD"),
            ("prevalence_AD", "% AD réel"), ("bacc_seuil_ADNI", "bacc seuil ADNI"),
            ("bacc_seuil_cohorte_exploratoire", "bacc seuil cohorte*")]
    for name in SETS:
        d = D[D["jeu"] == name]
        if d.empty:
            continue
        print(f"{name} (n={int(d['n'].iloc[0])})")
        print("   " + " | ".join(f"{lab} {d[c].mean():.3f}±{d[c].std(ddof=1) if len(d) > 1 else 0:.3f}"
                                  for c, lab in show))
    print("\n* seuil choisi avec les étiquettes de la cohorte : borne optimiste, exploratoire.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.8), sharex=True, sharey=True)
    for i, name in enumerate(SETS):
        if name not in first:
            ax[i].axis("off")
            continue
        y, p = first[name]["label"].to_numpy().astype(int), first[name]["prob"].to_numpy()
        mp, fo, n = reliability(y, p, 5)
        ax[i].plot([0, 1], [0, 1], "k--", lw=1)
        ax[i].plot(mp, fo, "o-", color="#1f77b4")
        for x_, y_, n_ in zip(mp, fo, n):
            ax[i].annotate(str(n_), (x_, y_), textcoords="offset points", xytext=(4, -10), fontsize=7)
        ax[i].set_title(f"{name}\nBrier {np.mean((p - y) ** 2):.3f}, ECE {ece(y, p):.3f}", fontsize=9)
        ax[i].set_xlabel("probabilité prédite (moyenne par classe)")
        ax[i].set_xlim(0, 1)
        ax[i].set_ylim(0, 1)
    ax[0].set_ylabel("fréquence observée d'AD")
    fig.suptitle(f"Fiabilité - expérience {a.exps[0]} (5 classes d'effectifs égaux ; effectif annoté)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(fdir, f"calibration_{a.out}.png"), dpi=150)
    print(f"\ntableaux : {mdir}/calibration_{a.out}[_resume].csv\nfigure : {fdir}/calibration_{a.out}.png")


if __name__ == "__main__":
    main()
