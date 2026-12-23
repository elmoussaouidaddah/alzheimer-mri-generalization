#!/usr/bin/env python3
"""
train.py - entraînement ADNI (AD vs CN), prédictions externes OASIS et NACC.

Protocole :
  * ADNI : 1 sujet = 1 scan, donc toute séparation est par sujet (pas de fuite).
    - un jeu de TEST interne est mis de côté (--test-frac, stratifié) et jamais utilisé pour choisir quoi que ce soit ;
    - le reste est découpé en --folds plis stratifiés (validation croisée) ;
    - pour chaque pli : on entraîne sur les autres plis, on choisit la meilleure époque sur l'AUC de validation.
  * OASIS et NACC : JAMAIS utilisés pour entraîner, régler ou choisir une époque. Seulement prédits.
  * Chaque sortie de pli contient val / test interne / OASIS / NACC (moyenne avec/sans retournement G-D).

Sorties (dans --root/experiments/<exp>/) :
  split.csv, fold<k>/history.csv, fold<k>/best.pt, preds_fold<k>.csv, config.json
Le journal ne contient que des comptes et des métriques agrégées.

Exemples :
  python3.13 train.py --exp r18_v1                       # 5 plis, 60 époques
  python3.13 train.py --exp debug --epochs 3 --folds 2   # essai rapide
Reprise : un pli dont preds_fold<k>.csv existe est sauté.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split


# ----------------------------------------------------------------------------
# modèle : petit ResNet 3D
# ----------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, cin, cout, stride):
        super().__init__()
        self.c1 = nn.Conv3d(cin, cout, 3, stride, 1, bias=False)
        self.b1 = nn.BatchNorm3d(cout)
        self.c2 = nn.Conv3d(cout, cout, 3, 1, 1, bias=False)
        self.b2 = nn.BatchNorm3d(cout)
        self.sc = None
        if stride != 1 or cin != cout:
            self.sc = nn.Sequential(nn.Conv3d(cin, cout, 1, stride, bias=False),
                                    nn.BatchNorm3d(cout))

    def forward(self, x):
        y = F.relu(self.b1(self.c1(x)), inplace=True)
        y = self.b2(self.c2(y))
        return F.relu(y + (x if self.sc is None else self.sc(x)), inplace=True)


class Net(nn.Module):
    def __init__(self, width=16, drop=0.3):
        super().__init__()
        w = width
        self.stem = nn.Sequential(nn.Conv3d(1, w, 7, 2, 3, bias=False), nn.BatchNorm3d(w),
                                  nn.ReLU(inplace=True), nn.MaxPool3d(3, 2, 1))
        chans, layers, cin = [w, 2 * w, 4 * w, 8 * w], [], w
        for i, c in enumerate(chans):
            layers += [Block(cin, c, 1 if i == 0 else 2), Block(c, c, 1)]
            cin = c
        self.layers = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Flatten(),
                                  nn.Dropout(drop), nn.Linear(cin, 1))

    def forward(self, x):
        return self.head(self.layers(self.stem(x)))


# ----------------------------------------------------------------------------
# modèle de comparaison : ResNet-18 3D de MedicalNet (Chen et al. 2019), préentraîné
# (architecture reproduite à l'identique : shortcut de type A, dilatation 2 et 4
#  dans les étages 3 et 4 ; les noms des paramètres suivent le dépôt MedicalNet)
# ----------------------------------------------------------------------------
class MNBlock(nn.Module):
    def __init__(self, cin, cout, stride=1, dilation=1):
        super().__init__()
        self.conv1 = nn.Conv3d(cin, cout, 3, stride, dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm3d(cout)
        self.conv2 = nn.Conv3d(cout, cout, 3, 1, dilation, dilation=dilation, bias=False)
        self.bn2 = nn.BatchNorm3d(cout)
        self.stride, self.cin, self.cout = stride, cin, cout

    def forward(self, x):
        y = F.relu(self.bn1(self.conv1(x)), inplace=True)
        y = self.bn2(self.conv2(y))
        r = x
        if self.stride != 1 or self.cin != self.cout:  # shortcut type A (sans paramètre)
            r = F.avg_pool3d(x, 1, self.stride)
            r = torch.cat([r, torch.zeros(r.size(0), self.cout - self.cin, *r.shape[2:],
                                          device=r.device, dtype=r.dtype)], 1)
        return F.relu(y + r, inplace=True)


class MedicalNet18(nn.Module):
    def __init__(self, drop=0.3):
        super().__init__()
        self.conv1 = nn.Conv3d(1, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm3d(64)
        self.maxpool = nn.MaxPool3d(3, 2, 1)
        cfg = [(64, 1, 1), (128, 2, 1), (256, 1, 2), (512, 1, 4)]  # (canaux, stride, dilatation)
        cin, layers = 64, []
        for c, st, di in cfg:
            layers.append(nn.Sequential(MNBlock(cin, c, st, di), MNBlock(c, c, 1, di)))
            cin = c
        self.layer1, self.layer2, self.layer3, self.layer4 = layers
        self.head = nn.Sequential(nn.AdaptiveAvgPool3d(1), nn.Flatten(),
                                  nn.Dropout(drop), nn.Linear(512, 1))

    def forward(self, x):
        x = self.maxpool(F.relu(self.bn1(self.conv1(x)), inplace=True))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        return self.head(x)


def load_medicalnet(model, path):
    """Charge les poids MedicalNet (fichier .pth). Refuse de continuer si trop peu de
    paramètres correspondent (le nom des clés d'un fichier mal choisi ne doit pas passer en silence)."""
    ck = torch.load(path, map_location="cpu")
    sd = ck.get("state_dict", ck)
    sd = {k.replace("module.", "", 1): v for k, v in sd.items()}
    own = model.state_dict()
    ok = {k: v for k, v in sd.items() if k in own and own[k].shape == v.shape}
    need = [k for k in own if not k.startswith("head.") and not k.endswith("num_batches_tracked")]
    n_ok = sum(1 for k in need if k in ok)
    print(f"poids préentraînés : {n_ok}/{len(need)} tenseurs du réseau chargés "
          f"({len(sd) - len(ok)} du fichier ignorés)", flush=True)
    if n_ok < 0.95 * len(need):
        raise SystemExit("ERREUR : le fichier de poids ne correspond pas à l'architecture (<95 %).")
    model.load_state_dict(ok, strict=False)
    return model


def make_model(args):
    if getattr(args, "arch", "small") == "medicalnet18":
        m = MedicalNet18()
        if getattr(args, "pretrained", None) and not getattr(args, "_skip_pretrained", False):
            load_medicalnet(m, args.pretrained)
        return m
    return Net(args.width)


# ----------------------------------------------------------------------------
# augmentation sur GPU (par lot)
# ----------------------------------------------------------------------------
def augment(x, max_rot_deg=6.0, max_scale=0.05, max_shift=0.06):
    """x : [B,1,D,H,W] avec D = axe gauche-droite (tableaux RAS). Retournement G-D 1 fois sur 2."""
    B, dev = x.shape[0], x.device
    rv = (torch.rand(B, 3, device=dev) * 2 - 1) * math.radians(max_rot_deg)
    K = torch.zeros(B, 3, 3, device=dev)
    K[:, 0, 1], K[:, 0, 2] = -rv[:, 2], rv[:, 1]
    K[:, 1, 0], K[:, 1, 2] = rv[:, 2], -rv[:, 0]
    K[:, 2, 0], K[:, 2, 1] = -rv[:, 1], rv[:, 0]
    R = torch.matrix_exp(K)
    s = 1 + (torch.rand(B, 1, 1, device=dev) * 2 - 1) * max_scale
    t = (torch.rand(B, 3, 1, device=dev) * 2 - 1) * max_shift * 2
    theta = torch.cat([R * s, t], dim=2)
    flip = torch.rand(B, device=dev) < 0.5
    theta[flip, 2, :] *= -1  # ligne 2 de theta <-> dimension D (gauche-droite)
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    x = x * (1 + 0.1 * torch.randn(B, 1, 1, 1, 1, device=dev)) \
        + 0.1 * torch.randn(B, 1, 1, 1, 1, device=dev) + 0.03 * torch.randn_like(x)
    return x


# ----------------------------------------------------------------------------
# données
# ----------------------------------------------------------------------------
def load_set(base, df, proc="processed"):
    """Charge les .npy d'un jeu de sujets -> (uids, tenseur float16 [N,1,D,H,W], labels)."""
    keep, arrs = [], []
    for _, r in df.iterrows():
        p = os.path.join(base, proc, f"{r['uid']}.npy")
        if os.path.isfile(p):
            keep.append(r)
            arrs.append(np.load(p))
    if not keep:
        return [], None, np.zeros(0, np.float32)
    X = torch.from_numpy(np.stack(arrs)).unsqueeze(1)
    d = pd.DataFrame(keep)
    return list(d["uid"]), X, d["label"].to_numpy().astype(np.float32)


@torch.no_grad()
def predict(model, X, dev, amp, bs=16, tta=True):
    model.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs].to(dev).float()
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
            p = torch.sigmoid(model(xb).float())
            if tta:
                p = (p + torch.sigmoid(model(torch.flip(xb, dims=[2])).float())) / 2
        out.append(p.squeeze(1).cpu())
    return torch.cat(out).numpy() if out else np.zeros(0)


def bce(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


# ----------------------------------------------------------------------------
def run_fold(k, tr, va, X, y, args, dev, amp, out_dir):
    fdir = os.path.join(out_dir, f"fold{k}")
    os.makedirs(fdir, exist_ok=True)
    torch.manual_seed(args.seed + k)
    rng = np.random.default_rng(args.seed + k)
    model = make_model(args).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.wd)
    steps_per_ep = max(1, len(tr) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * steps_per_ep, pct_start=0.15)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    npos = float(y[tr].sum())
    pw = torch.tensor((len(tr) - npos) / max(npos, 1.0), device=dev)
    best_auc, best_loss, best_state, bad, hist = -1.0, 9e9, None, 0, []
    for ep in range(args.epochs):
        t0 = time.time()
        model.train()
        perm = rng.permutation(tr)
        tl, nb = 0.0, 0
        for i in range(0, len(perm) - 1, args.bs):
            idx = perm[i:i + args.bs]
            if len(idx) < 2:
                continue
            xb = augment(X[idx].to(dev).float())
            yb = torch.from_numpy(y[idx]).to(dev)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=amp):
                logit = model(xb).squeeze(1)
            loss = F.binary_cross_entropy_with_logits(logit.float(), yb, pos_weight=pw)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if sched.last_epoch < sched.total_steps - 1:
                sched.step()
            tl += float(loss.detach())
            nb += 1
        pv = predict(model, X[va], dev, amp, tta=False)
        vauc = roc_auc_score(y[va], pv) if len(set(y[va])) == 2 else float("nan")
        vloss = bce(y[va], pv)
        hist.append(dict(epoch=ep + 1, train_loss=tl / max(nb, 1), val_loss=vloss, val_auc=vauc))
        better = (vauc > best_auc + 1e-6) or (abs(vauc - best_auc) <= 1e-6 and vloss < best_loss)
        if better:
            best_auc, best_loss, bad = vauc, vloss, 0
            best_state = {kk: v.detach().cpu().clone() for kk, v in model.state_dict().items()}
        else:
            bad += 1
        print(f"  pli {k} époque {ep + 1:3d}/{args.epochs}  perte {tl / max(nb, 1):.3f}  "
              f"val AUC {vauc:.3f}  ({time.time() - t0:.0f} s)", flush=True)
        if bad >= args.patience:
            print(f"  pli {k} : arrêt anticipé (patience {args.patience})", flush=True)
            break
    pd.DataFrame(hist).to_csv(os.path.join(fdir, "history.csv"), index=False)
    model.load_state_dict(best_state)
    torch.save(best_state, os.path.join(fdir, "best.pt"))
    return model, best_auc


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="DATA")
    ap.add_argument("--root", default="ALZHEIMER_RESEARCH")
    ap.add_argument("--exp", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--only-folds", type=int, nargs="*", default=None)
    ap.add_argument("--test-frac", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-2)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--arch", choices=["small", "medicalnet18"], default="small",
                    help="small = ResNet 3D maison (2 M param.) ; medicalnet18 = ResNet-18 3D MedicalNet (33 M)")
    ap.add_argument("--pretrained", default=None,
                    help="fichier .pth MedicalNet (avec --arch medicalnet18 ; sans lui : initialisation aléatoire)")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--proc", default="processed",
                    help="dossier des images prétraitées dans --base (processed = v1, processed_v2 = v2)")
    ap.add_argument("--predict-only", nargs="+", choices=["OASIS", "NACC"], default=None,
                    help="ne pas entraîner : prédire ces cohortes avec les modèles déjà entraînés")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = dev.type == "cuda"
    torch.backends.cudnn.benchmark = True
    out_dir = os.path.join(args.root, "experiments", args.exp)
    os.makedirs(out_dir, exist_ok=True)
    cfg_path = os.path.join(out_dir, "config.json")
    if args.predict_only:  # on reprend la configuration d'origine (largeur du réseau, plis)
        cfg = json.load(open(cfg_path))
        args.width, args.folds = cfg["width"], cfg["folds"]
        args.arch = cfg.get("arch", "small")
        args._skip_pretrained = True
    else:
        json.dump(vars(args), open(cfg_path, "w"), indent=1)
    print(f"appareil : {dev} | AMP : {amp}", flush=True)

    tab = pd.read_csv(os.path.join(args.base, "manifests", "subjects_table.csv"))
    adni = tab[tab["cohort"] == "ADNI"].reset_index(drop=True)
    uids, X, y = load_set(args.base, adni, args.proc)
    if X is None:
        raise SystemExit("aucune image ADNI prétraitée trouvée")
    adni = adni.set_index("uid").loc[uids].reset_index()
    print(f"ADNI : {len(uids)} sujets (AD={int(y.sum())}, CN={int((1 - y).sum())}) | "
          f"volume {tuple(X.shape[2:])}", flush=True)

    # ----- séparation par sujet (écrite une fois, relue ensuite)
    sp_path = os.path.join(out_dir, "split.csv")
    if os.path.isfile(sp_path):
        sp = pd.read_csv(sp_path).set_index("uid").loc[uids]
        role = sp["role"].to_numpy()
    else:
        idx = np.arange(len(uids))
        trval, test = train_test_split(idx, test_size=args.test_frac, stratify=y,
                                       random_state=args.seed)
        role = np.empty(len(uids), dtype=object)
        role[test] = "test"
        skf = StratifiedKFold(args.folds, shuffle=True, random_state=args.seed)
        for k, (_, va) in enumerate(skf.split(trval, y[trval])):
            role[trval[va]] = f"val{k}"
        pd.DataFrame(dict(uid=uids, role=role)).to_csv(sp_path, index=False)
    test_idx = np.where(role == "test")[0]
    print(f"jeu de test interne : {len(test_idx)} sujets (jamais utilisé pour le réglage)", flush=True)

    # ----- jeux externes (prédiction seulement)
    ext = {}
    for co in ("OASIS", "NACC"):
        eu, eX, ey = load_set(args.base, tab[tab["cohort"] == co], args.proc)
        if eX is not None:
            ext[co] = (eu, eX, ey)
            print(f"{co} (externe) : {len(eu)} sujets (AD={int(ey.sum())}, CN={int((1 - ey).sum())})",
                  flush=True)

    folds = args.only_folds if args.only_folds is not None else range(args.folds)

    if args.predict_only:  # prédire un jeu externe arrivé APRES l'entraînement (ex. NACC complet)
        tag = "_".join(args.predict_only)
        for k in folds:
            bp = os.path.join(out_dir, f"fold{k}", "best.pt")
            if not os.path.isfile(bp):
                print(f"pli {k} : best.pt absent -> sauté", flush=True)
                continue
            model = make_model(args).to(dev)
            model.load_state_dict(torch.load(bp, map_location=dev))
            rows = []
            for co in args.predict_only:
                if co not in ext:
                    print(f"{co} : aucune image prétraitée -> ignoré", flush=True)
                    continue
                eu, eX, ey = ext[co]
                pp = predict(model, eX, dev, amp, tta=not args.no_tta)
                rows.extend(dict(uid=u, cohort=co, split=f"ext_{co}", label=int(l), prob=float(p), fold=k)
                            for u, l, p in zip(eu, ey, pp))
            if rows:
                pd.DataFrame(rows).to_csv(os.path.join(out_dir, f"preds_fold{k}_{tag}.csv"), index=False)
                print(f"pli {k} : {len(rows)} prédictions externes écrites", flush=True)
        print("terminé. Relancez evaluate.py --exp", args.exp)
        return

    for k in folds:
        pred_path = os.path.join(out_dir, f"preds_fold{k}.csv")
        if os.path.isfile(pred_path):
            print(f"pli {k} déjà fait -> sauté", flush=True)
            continue
        va = np.where(role == f"val{k}")[0]
        tr = np.where(np.isin(role, [f"val{j}" for j in range(args.folds) if j != k]))[0]
        assert not set(tr) & set(va) and not set(tr) & set(test_idx), "fuite entre jeux"
        print(f"\n=== pli {k} : train {len(tr)} | val {len(va)} ===", flush=True)
        model, vauc = run_fold(k, tr, va, X, y, args, dev, amp, out_dir)
        tta = not args.no_tta
        rows = []

        def add(split, cohort, ids, yy, pp):
            rows.extend(dict(uid=u, cohort=cohort, split=split, label=int(l), prob=float(p), fold=k)
                        for u, l, p in zip(ids, yy, pp))
        add("val", "ADNI", [uids[i] for i in va], y[va], predict(model, X[va], dev, amp, tta=tta))
        add("test", "ADNI", [uids[i] for i in test_idx], y[test_idx],
            predict(model, X[test_idx], dev, amp, tta=tta))
        for co, (eu, eX, ey) in ext.items():
            add(f"ext_{co}", co, eu, ey, predict(model, eX, dev, amp, tta=tta))
        pd.DataFrame(rows).to_csv(pred_path, index=False)
        print(f"pli {k} terminé : meilleure val AUC {vauc:.3f}", flush=True)
        del model
        if dev.type == "cuda":
            torch.cuda.empty_cache()
    print("\nterminé. Lancez ensuite evaluate.py --exp", args.exp)


if __name__ == "__main__":
    main()
