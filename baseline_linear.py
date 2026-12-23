#!/usr/bin/env python3
"""
baseline_linear.py - référence classique : voxels sous-échantillonnés -> ACP -> régression logistique.

Même protocole que train.py, pour une comparaison sans ambiguïté :
  * les MÊMES sujets dans les MÊMES jeux : on relit le split.csv d'une expérience existante (--like) ;
  * pour chaque pli k : apprentissage sur les autres plis ADNI, prédiction du pli k (val), du test
    interne, d'OASIS et de NACC ; le seuil est fixé ensuite par evaluate.py (Youden sur les
    prédictions hors-échantillon d'ADNI), comme pour le réseau ;
  * OASIS et NACC ne servent ni à l'apprentissage ni au réglage ;
  * le seul hyperparamètre (C de la régression, force de régularisation) est choisi par
    validation croisée INTERNE aux sujets d'apprentissage (3 plis, AUC), jamais sur le pli de
    validation, le test interne ou une cohorte externe.
Sorties : experiments/<exp>/{config.json, split.csv, preds_fold<k>.csv} (même format que train.py),
donc evaluate.py et aggregate.py fonctionnent tels quels. Aucun GPU nécessaire.

Exemple :
  python3 baseline_linear.py --exp lin_v2 --like v2_r18 --proc processed_v2
"""
import argparse
import json
import os
import shutil
import time

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline


def pool(a, f):
    """Moyenne par blocs f x f x f (recadrage au multiple de f)."""
    d, h, w = (s // f * f for s in a.shape)
    a = a[:d, :h, :w].astype(np.float32)
    return a.reshape(d // f, f, h // f, f, w // f, f).mean(axis=(1, 3, 5)).ravel()


def features(base, proc, uids, f, cache):
    if cache and os.path.isfile(cache):
        z = np.load(cache, allow_pickle=True)
        if list(z["uids"]) == list(uids):
            return z["X"]
    X = np.stack([pool(np.load(os.path.join(base, proc, f"{u}.npy")), f) for u in uids])
    if cache:
        np.savez(cache, X=X, uids=np.array(uids))
    return X


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="DATA")
    ap.add_argument("--root", default="ALZHEIMER_RESEARCH")
    ap.add_argument("--exp", required=True)
    ap.add_argument("--like", required=True, help="expérience dont on réutilise split.csv (mêmes sujets)")
    ap.add_argument("--proc", default="processed_v2")
    ap.add_argument("--pool", type=int, default=4, help="facteur de sous-échantillonnage (4 -> 6 mm)")
    ap.add_argument("--ncomp", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    out = os.path.join(args.root, "experiments", args.exp)
    os.makedirs(out, exist_ok=True)
    src = os.path.join(args.root, "experiments", args.like)
    shutil.copy(os.path.join(src, "split.csv"), os.path.join(out, "split.csv"))
    cfg_like = json.load(open(os.path.join(src, "config.json")))
    folds = cfg_like["folds"]
    json.dump(dict(arch="pca_logreg", like=args.like, proc=args.proc, pool=args.pool,
                   ncomp=args.ncomp, seed=args.seed, folds=folds, width=0), open(
        os.path.join(out, "config.json"), "w"), indent=1)

    tab = pd.read_csv(os.path.join(args.base, "manifests", "subjects_table.csv"))
    sp = pd.read_csv(os.path.join(out, "split.csv"))
    adni = tab[tab["uid"].isin(sp["uid"])].set_index("uid").loc[sp["uid"]].reset_index()
    role = sp["role"].to_numpy()
    y = adni["label"].to_numpy().astype(int)
    t0 = time.time()
    cache = os.path.join(args.root, "experiments", f"_feat_{args.proc}_p{args.pool}")
    XA = features(args.base, args.proc, list(adni["uid"]), args.pool, cache + "_ADNI.npz")
    ext = {}
    for co in ("OASIS", "NACC"):
        d = tab[(tab["cohort"] == co)]
        d = d[[os.path.isfile(os.path.join(args.base, args.proc, f"{u}.npy")) for u in d["uid"]]]
        if len(d):
            ext[co] = (list(d["uid"]), features(args.base, args.proc, list(d["uid"]), args.pool,
                                                cache + f"_{co}.npz"), d["label"].to_numpy().astype(int))
    print(f"caractéristiques : {XA.shape[1]} voxels/sujet ({time.time() - t0:.0f} s) | "
          + " | ".join(f"{co} {len(v[0])}" for co, v in ext.items()), flush=True)

    test_idx = np.where(role == "test")[0]
    for k in range(folds):
        va = np.where(role == f"val{k}")[0]
        tr = np.where(np.isin(role, [f"val{j}" for j in range(folds) if j != k]))[0]
        assert not set(tr) & set(va) and not set(tr) & set(test_idx), "fuite entre jeux"
        ncomp = min(args.ncomp, len(tr) - 1)
        pipe = Pipeline([("pca", PCA(ncomp, whiten=True, svd_solver="randomized", random_state=args.seed)),
                         ("lr", LogisticRegression(class_weight="balanced", max_iter=5000))])
        gs = GridSearchCV(pipe, {"lr__C": [1e-4, 1e-3, 1e-2, 1e-1, 1.0]}, scoring="roc_auc",
                          cv=StratifiedKFold(3, shuffle=True, random_state=args.seed + k), n_jobs=1)
        gs.fit(XA[tr], y[tr])
        mdl = gs.best_estimator_
        rows = []

        def add(split, cohort, ids, yy, pp):
            rows.extend(dict(uid=u, cohort=cohort, split=split, label=int(l), prob=float(p), fold=k)
                        for u, l, p in zip(ids, yy, pp))
        pr = lambda X: mdl.predict_proba(X)[:, 1]
        add("val", "ADNI", [adni["uid"][i] for i in va], y[va], pr(XA[va]))
        add("test", "ADNI", [adni["uid"][i] for i in test_idx], y[test_idx], pr(XA[test_idx]))
        for co, (eu, eX, ey) in ext.items():
            add(f"ext_{co}", co, eu, ey, pr(eX))
        pd.DataFrame(rows).to_csv(os.path.join(out, f"preds_fold{k}.csv"), index=False)
        print(f"pli {k} : C={gs.best_params_['lr__C']:g} | AUC interne (CV) {gs.best_score_:.3f}", flush=True)
    print("terminé. Lancez ensuite evaluate.py --exp", args.exp, flush=True)


if __name__ == "__main__":
    main()
