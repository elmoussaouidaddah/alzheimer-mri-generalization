#!/usr/bin/env python3
"""
evaluate.py - métriques finales d'une expérience train.py.

Règles :
  * prédiction d'un sujet = moyenne des probabilités des plis (ensemble) pour test / externes ;
    pour la validation ADNI, chaque sujet a UNE prédiction hors-pli (out-of-fold) ;
  * le seuil de décision est fixé UNE fois, par l'indice de Youden sur les prédictions de
    validation ADNI hors-pli, puis appliqué tel quel au test interne, à OASIS et à NACC ;
  * intervalles de confiance à 95 % par bootstrap sur les sujets ;
  * référence "âge seul" : AUC obtenue en classant les sujets par leur âge. Si le modèle ne fait pas
    mieux que cette référence sur un jeu externe, la performance peut venir d'un biais d'âge ;
  * --age-min / --age-max : analyse de sensibilité sur une tranche d'âge commune.

Exemples :
  python3.13 evaluate.py --exp r18_v1
  python3.13 evaluate.py --exp r18_v1 --age-min 60 --age-max 90
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve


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


def youden_threshold(y, p):
    fpr, tpr, thr = roc_curve(y, p)
    j = tpr - fpr
    best = np.flatnonzero(j >= j.max() - 1e-12)
    t = thr[best[len(best) // 2]]
    return float(min(max(t, 0.0), 1.0))


def point_metrics(y, p, thr):
    pred = (p >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    return dict(auc=roc_auc_score(y, p), sens=sens, spec=spec, bacc=(sens + spec) / 2,
                acc=(tp + tn) / max(len(y), 1))


def bootstrap(y, p, thr, n=2000, seed=0):
    rng = np.random.default_rng(seed)
    res = []
    for _ in range(n):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2:
            continue
        res.append(point_metrics(y[i], p[i], thr))
    d = pd.DataFrame(res)
    return {k: (float(d[k].quantile(0.025)), float(d[k].quantile(0.975))) for k in d.columns}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="DATA")
    ap.add_argument("--root", default="ALZHEIMER_RESEARCH")
    ap.add_argument("--exp", required=True)
    ap.add_argument("--age-min", type=float, default=None)
    ap.add_argument("--age-max", type=float, default=None)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--qc-min-ncc", type=float, default=None,
                    help="exclure les sujets dont la corrélation avec le gabarit (prétraitement v2) est inférieure à ce seuil")
    a = ap.parse_args()

    exp = os.path.join(a.root, "experiments", a.exp)
    files = sorted(glob.glob(os.path.join(exp, "preds_fold*.csv")))
    if not files:
        raise SystemExit("aucun preds_fold*.csv : lancez train.py d'abord")
    P = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    tab = pd.read_csv(os.path.join(a.base, "manifests", "subjects_table.csv"))[["uid", "age"]]
    print(f"fichiers de prédictions trouvés : {len(files)}")

    oof = P[P["split"] == "val"][["uid", "cohort", "label", "prob"]]
    assert oof["uid"].is_unique, "un sujet de validation apparaît dans plusieurs plis"
    sets = {"ADNI_validation_hors_pli": oof}
    for name, g in P[P["split"] != "val"].groupby("split"):
        e = g.groupby("uid", as_index=False).agg(cohort=("cohort", "first"),
                                                 label=("label", "first"), prob=("prob", "mean"))
        sets[{"test": "ADNI_test_interne"}.get(name, name.replace("ext_", ""))] = e

    excl = qc_excluded(a.base, a.qc_min_ncc)
    if excl:
        sets = {k: v[~v["uid"].isin(excl)] for k, v in sets.items()}
        oof = sets["ADNI_validation_hors_pli"]
    thr = youden_threshold(oof["label"].to_numpy(), oof["prob"].to_numpy())
    print(f"seuil fixé sur la validation ADNI hors-pli (Youden) : {thr:.3f}\n")

    rows = []
    for name, d in sets.items():
        d = d.merge(tab, on="uid", how="left")
        variants = [("tous", d)]
        if a.age_min is not None or a.age_max is not None:
            lo = -np.inf if a.age_min is None else a.age_min
            hi = np.inf if a.age_max is None else a.age_max
            variants.append((f"age {a.age_min}-{a.age_max}", d[(d["age"] >= lo) & (d["age"] <= hi)]))
        for vname, dd in variants:
            y, p = dd["label"].to_numpy().astype(int), dd["prob"].to_numpy()
            if len(set(y)) < 2:
                continue
            m = point_metrics(y, p, thr)
            ci = bootstrap(y, p, thr, a.boot)
            ok = dd["age"].notna()
            age_auc = roc_auc_score(y[ok], dd["age"][ok]) if ok.sum() > 10 and len(set(y[ok])) == 2 else np.nan
            row = dict(jeu=name, sous_ensemble=vname, n=len(y), n_AD=int(y.sum()), n_CN=int((1 - y).sum()),
                       AUC_age_seul=age_auc)
            for k in ("auc", "bacc", "sens", "spec", "acc"):
                row[k] = m[k]; row[k + "_lo"], row[k + "_hi"] = ci[k]
            rows.append(row)
    R = pd.DataFrame(rows)
    os.makedirs(os.path.join(a.root, "results", "metrics"), exist_ok=True)
    outp = os.path.join(a.root, "results", "metrics", f"summary_{a.exp}{'_qc' if a.qc_min_ncc is not None else ''}.csv")
    R.to_csv(outp, index=False)

    pd.set_option("display.width", 200)
    show = R.copy()
    for k in ("auc", "bacc", "sens", "spec"):
        show[k] = show.apply(lambda r: f"{r[k]:.3f} [{r[k+'_lo']:.3f}-{r[k+'_hi']:.3f}]" if k in ("auc", "bacc")
                             else f"{r[k]:.3f}", axis=1)
    show["AUC_age_seul"] = show["AUC_age_seul"].map(lambda v: "" if pd.isna(v) else f"{v:.3f}")
    print(show[["jeu", "sous_ensemble", "n", "n_AD", "n_CN", "auc", "bacc", "sens", "spec",
                "AUC_age_seul"]].to_string(index=False))
    print(f"\ntableau complet : {outp}")

    try:  # courbes ROC
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.figure(figsize=(4.5, 4.5))
        for name, d in sets.items():
            y, p = d["label"].to_numpy().astype(int), d["prob"].to_numpy()
            if len(set(y)) == 2:
                f, t, _ = roc_curve(y, p)
                plt.plot(f, t, label=f"{name} ({roc_auc_score(y, p):.2f})")
        plt.plot([0, 1], [0, 1], "k:", lw=0.8)
        plt.xlabel("1 - spécificité"); plt.ylabel("sensibilité"); plt.legend(fontsize=6)
        fig = os.path.join(a.root, "results", "figures", f"roc_{a.exp}{'_qc' if a.qc_min_ncc is not None else ''}.png")
        os.makedirs(os.path.dirname(fig), exist_ok=True)
        plt.savefig(fig, dpi=150, bbox_inches="tight")
        print(f"courbes ROC : {fig}")
    except Exception as e:
        print(f"(figure non produite : {type(e).__name__})")


if __name__ == "__main__":
    main()
