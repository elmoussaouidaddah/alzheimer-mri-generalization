#!/usr/bin/env python3
import argparse
import os

import pandas as pd

METRIQUES = ["auc", "bacc", "sens", "spec", "AUC_age_seul"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", nargs="+", required=True)
    ap.add_argument("--root", default="ALZHEIMER_RESEARCH")
    ap.add_argument("--out", default=None)
    ap.add_argument("--suffix", default="", help="par ex. _qc pour lire summary_<exp>_qc.csv (evaluate.py --qc-min-ncc)")
    a = ap.parse_args()

    frames = []
    for e in a.exps:
        p = os.path.join(a.root, "results", "metrics", f"summary_{e}{a.suffix}.csv")
        if not os.path.isfile(p):
            print(f"[ignoré] {e} : {p} introuvable (lancez evaluate.py --exp {e})")
            continue
        d = pd.read_csv(p)
        d["exp"] = e
        frames.append(d)
    if len(frames) < 2:
        raise SystemExit("il faut au moins 2 graines évaluées")

    allr = pd.concat(frames, ignore_index=True)
    cles = ["jeu", "sous_ensemble"]
    ordre = allr.drop_duplicates(cles)[cles]
    g = allr.groupby(cles, sort=False)

    res = g[METRIQUES].agg(["mean", "std", "min", "max"])
    res.columns = [f"{m}_{s}" for m, s in res.columns]
    res.insert(0, "n_graines", g["exp"].nunique())
    res.insert(1, "n", g["n"].first())
    res = ordre.merge(res.reset_index(), on=cles)

    aff = res[cles + ["n_graines", "n"]].copy()
    for m in ["auc", "bacc", "sens", "spec"]:
        aff[m] = [f"{mu:.3f} ± {sd:.3f}" for mu, sd in zip(res[f"{m}_mean"], res[f"{m}_std"])]
    aff["auc_min-max"] = [f"{lo:.3f}-{hi:.3f}" for lo, hi in zip(res["auc_min"], res["auc_max"])]
    aff["AUC_age_seul"] = res["AUC_age_seul_mean"].round(3)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    print(f"\ngraines utilisées : {', '.join(sorted(allr['exp'].unique()))}\n")
    print(aff.to_string(index=False))

    out = a.out or "_".join(a.exps[:1]) + f"_{allr['exp'].nunique()}graines"
    op = os.path.join(a.root, "results", "metrics", f"aggregate_{out}.csv")
    res.to_csv(op, index=False)
    print(f"\nfichier : {op}")
    print("Remarque : --seed modifie aussi le découpage ADNI (test interne et plis) : l'écart-type "
          "reflète donc la variabilité due à l'initialisation ET au découpage, pas l'incertitude "
          "d'échantillonnage (voir les IC bootstrap de chaque summary_*.csv). OASIS et NACC sont "
          "identiques pour toutes les graines.")


if __name__ == "__main__":
    main()
