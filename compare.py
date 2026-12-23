#!/usr/bin/env python3
"""
compare.py - comparaison appariée de deux configurations sur OASIS et NACC (bootstrap sur les sujets).

Une "configuration" = une ou plusieurs expériences (ex. les 5 graines d'un réseau). Pour chaque
cohorte externe, on tire des sujets avec remise (les MÊMES sujets pour A et B : c'est l'appariement),
on calcule l'AUC moyenne sur les graines de chaque configuration, puis la différence B - A.
On rapporte la différence observée, son intervalle percentile à 95 % et la proportion de tirages où
la différence change de signe (p bilatéral approché). Seules OASIS et NACC sont comparables sujet par
sujet : les sujets du test interne ADNI changent avec la graine.
L'intervalle reflète l'échantillonnage des SUJETS (pas la variabilité entre graines, déjà moyennée).

Exemple :
  python3 compare.py --a v1_5 r18_v1 r18_v1_s1 r18_v1_s2 r18_v1_s3 r18_v1_s4 \
                     --b v2_5 v2_r18 v2_r18_s1 v2_r18_s2 v2_r18_s3 v2_r18_s4 --out v1_vs_v2
(le premier mot après --a / --b est le nom de la configuration, les suivants sont les expériences)
"""
import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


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


def ext_probs(exp_dir, cohort):
    files = sorted(glob.glob(os.path.join(exp_dir, "preds_fold*.csv")))
    if not files:
        raise SystemExit(f"aucun preds_fold*.csv dans {exp_dir}")
    P = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    g = P[P["split"] == f"ext_{cohort}"]
    if g.empty:
        return None
    return g.groupby("uid").agg(label=("label", "first"), prob=("prob", "mean"))


def load(root, exps, cohort, excl=frozenset()):
    dfs = [ext_probs(os.path.join(root, "experiments", e), cohort) for e in exps]
    if any(d is None for d in dfs):
        return None
    dfs = [d[~d.index.isin(excl)] for d in dfs]
    uids = dfs[0].index
    for d in dfs[1:]:
        assert d.index.equals(uids), "sujets différents entre expériences"
    y = dfs[0]["label"].to_numpy().astype(int)
    return uids, y, np.stack([d["prob"].to_numpy() for d in dfs])  # (n_exp, n_sujets)


def mean_auc(y, P):
    return float(np.mean([roc_auc_score(y, p) for p in P]))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="ALZHEIMER_RESEARCH")
    ap.add_argument("--a", nargs="+", required=True)
    ap.add_argument("--b", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--boot", type=int, default=2000)
    ap.add_argument("--base", default="DATA")
    ap.add_argument("--qc-min-ncc", type=float, default=None,
                    help="exclure les sujets dont la corrélation avec le gabarit (prétraitement v2) est inférieure à ce seuil")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    (na, *ea), (nb, *eb) = a.a, a.b
    rng = np.random.default_rng(a.seed)
    excl = qc_excluded(a.base, a.qc_min_ncc)
    rows = []
    for co in ("OASIS", "NACC"):
        A, B = load(a.root, ea, co, excl), load(a.root, eb, co, excl)
        if A is None or B is None:
            print(f"{co} : absent d'une des configurations -> ignoré")
            continue
        assert A[0].equals(B[0]) and (A[1] == B[1]).all(), "sujets/étiquettes différents entre A et B"
        y, PA, PB = A[1], A[2], B[2]
        n = len(y)
        obs_a, obs_b = mean_auc(y, PA), mean_auc(y, PB)
        d = np.empty(a.boot)
        for i in range(a.boot):
            idx = rng.integers(0, n, n)
            if len(set(y[idx])) < 2:
                d[i] = np.nan
                continue
            d[i] = mean_auc(y[idx], PB[:, idx]) - mean_auc(y[idx], PA[:, idx])
        d = d[~np.isnan(d)]
        lo, hi = np.percentile(d, [2.5, 97.5])
        p = 2 * min((d <= 0).mean(), (d >= 0).mean())
        rows.append(dict(jeu=co, n=n, config_A=na, auc_A=obs_a, config_B=nb, auc_B=obs_b,
                         diff_B_moins_A=obs_b - obs_a, ic_bas=lo, ic_haut=hi, p_bilateral=min(1.0, p),
                         n_graines_A=len(ea), n_graines_B=len(eb)))
    R = pd.DataFrame(rows)
    out = os.path.join(a.root, "results", "metrics", f"compare_{a.out}.csv")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    R.to_csv(out, index=False)
    for r in rows:
        print(f"{r['jeu']} (n={r['n']}) : AUC {na} {r['auc_A']:.3f} -> {nb} {r['auc_B']:.3f} | "
              f"diff {r['diff_B_moins_A']:+.3f} [{r['ic_bas']:+.3f}, {r['ic_haut']:+.3f}] | p~{r['p_bilateral']:.3f}")
    print(f"\ntableau : {out}\n(l'IC reflète l'échantillonnage des sujets ; comparaisons multiples non corrigées)")


if __name__ == "__main__":
    main()
