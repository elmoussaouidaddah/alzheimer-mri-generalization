#!/usr/bin/env python3
"""
subgroups.py - AUC par sous-groupe (sexe, tranche d'âge) à partir des prédictions déjà enregistrées.

Aucun GPU, aucune image. Sorties = agrégats seulement (effectifs et AUC par sous-groupe), jamais de sujet.
  * OASIS-1 et NACC (mêmes sujets pour toutes les graines) : AUC de la probabilité moyenne sur les graines,
    avec IC95 % bootstrap sur les sujets (1000 tirages) ;
  * ADNI hors-pli (le découpage change avec la graine) : AUC moyenne ± écart-type entre graines.
Un sous-groupe est rapporté seulement s'il contient au moins --min-class sujets de chaque classe.

Exemple :
  python3 subgroups.py --exps v2_r18 v2_r18_s1 v2_r18_s2 v2_r18_s3 v2_r18_s4 --out v2_5graines
  (ajouter --qc-min-ncc 0.2 pour exclure les images non standard)
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


def qc_excluded(base, min_ncc, proc="processed_v2"):
    if min_ncc is None:
        return set()
    lg = pd.read_csv(os.path.join(base, proc, "preprocess_v2_log.csv"))
    bad = lg[(lg["status"] == "ok") & (lg["ncc"] < min_ncc)]
    print(f"exclusion qualité (ncc < {min_ncc}) : {len(bad)} sujet(s) "
          f"{bad['uid'].str.split('_').str[0].value_counts().to_dict() or ''}", flush=True)
    return set(bad["uid"])


def load_sets(exp_dir):
    files = sorted(glob.glob(os.path.join(exp_dir, "preds_fold*.csv")))
    if not files:
        raise SystemExit(f"aucun preds_fold*.csv dans {exp_dir}")
    P = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    out = {"ADNI_validation_hors_pli": P[P["split"] == "val"][["uid", "label", "prob"]].set_index("uid")}
    for co in ("OASIS", "NACC"):
        g = P[P["split"] == f"ext_{co}"]
        if len(g):
            out[co] = g.groupby("uid").agg(label=("label", "first"), prob=("prob", "mean"))
    return out


def age_band(a):
    return pd.cut(a, [-np.inf, 70, 80, np.inf], labels=["< 70 ans", "70-79 ans", ">= 80 ans"], right=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="DATA")
    ap.add_argument("--root", default="ALZHEIMER_RESEARCH")
    ap.add_argument("--exps", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-class", type=int, default=8)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--qc-min-ncc", type=float, default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    excl = qc_excluded(a.base, a.qc_min_ncc)
    tab = pd.read_csv(os.path.join(a.base, "manifests", "subjects_table.csv")).set_index("uid")[["age", "sex"]]
    print("valeurs de la colonne sexe :", tab["sex"].value_counts(dropna=False).to_dict(), flush=True)

    S = [load_sets(os.path.join(a.root, "experiments", e)) for e in a.exps]
    rows = []
    for name in S[0]:
        def subs(idx):
            d = tab.loc[idx]
            out = {"tous": np.ones(len(d), bool)}
            for v in sorted(d["sex"].dropna().unique(), key=str):
                out[f"sexe = {v}"] = (d["sex"] == v).to_numpy()
            ab = age_band(d["age"])
            for lab in ab.cat.categories:
                out[f"age {lab}"] = (ab == lab).to_numpy()
            return out

        if name == "ADNI_validation_hors_pli":  # un découpage par graine : AUC par graine puis moyenne
            per = {}
            for s in S:
                d = s[name]
                d = d[~d.index.isin(excl)]
                for lab, m in subs(d.index).items():
                    y, p = d["label"].to_numpy()[m].astype(int), d["prob"].to_numpy()[m]
                    if min((y == 1).sum(), (y == 0).sum()) >= a.min_class:
                        per.setdefault(lab, []).append((roc_auc_score(y, p), len(y), int(y.sum())))
            for lab, v in per.items():
                x = np.array(v)
                rows.append(dict(jeu=name, sous_groupe=lab, n=int(x[:, 1].mean()), n_AD=int(x[:, 2].mean()),
                                 auc=x[:, 0].mean(), ic_bas=np.nan, ic_haut=np.nan,
                                 ecart_type_graines=x[:, 0].std(ddof=1) if len(x) > 1 else np.nan))
        else:  # mêmes sujets pour toutes les graines : AUC de la probabilité moyenne + bootstrap
            idx = S[0][name].index
            idx = idx[~idx.isin(excl)]
            y_all = S[0][name].loc[idx, "label"].to_numpy().astype(int)
            P = np.mean([s[name].loc[idx, "prob"].to_numpy() for s in S], axis=0)
            for lab, m in subs(idx).items():
                y, p = y_all[m], P[m]
                if min((y == 1).sum(), (y == 0).sum()) < a.min_class:
                    continue
                bs = []
                for _ in range(a.boot):
                    i = rng.integers(0, len(y), len(y))
                    if len(set(y[i])) == 2:
                        bs.append(roc_auc_score(y[i], p[i]))
                lo, hi = np.percentile(bs, [2.5, 97.5])
                rows.append(dict(jeu=name, sous_groupe=lab, n=len(y), n_AD=int(y.sum()),
                                 auc=roc_auc_score(y, p), ic_bas=lo, ic_haut=hi, ecart_type_graines=np.nan))
    R = pd.DataFrame(rows)
    path = os.path.join(a.root, "results", "metrics", f"subgroups_{a.out}.csv")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    R.to_csv(path, index=False)
    for name, g in R.groupby("jeu", sort=False):
        print(f"\n{name}")
        for _, r in g.iterrows():
            ci = (f" [{r['ic_bas']:.3f}-{r['ic_haut']:.3f}]" if not np.isnan(r["ic_bas"])
                  else f" ± {r['ecart_type_graines']:.3f} (graines)")
            print(f"   {r['sous_groupe']:<14} n={int(r['n']):>3} (AD {int(r['n_AD']):>3})  AUC {r['auc']:.3f}{ci}")
    print(f"\ntableau : {path}\n(sous-groupes exploratoires, effectifs parfois faibles ; non corrigés pour les comparaisons multiples)")


if __name__ == "__main__":
    main()
