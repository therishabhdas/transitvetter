"""Cross-validation by star. Test stars are left out. Run: python src/evaluate.py"""
import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from torch import nn

from baseline import split_of
from train_cnn import TransitNet, predict


def load_pool():
    X, y, star = [], [], []
    for path in sorted(Path("data/processed").glob("*.npz")):
        kepid = int(path.stem)
        if split_of(kepid) == "test":
            continue
        z = np.load(path)
        X.append(np.hstack([z["global_view"], z["local_view"]]))
        y.append((z["label"] == "PC").astype(int))
        star.append(np.full(len(z["label"]), kepid))
    return np.vstack(X).astype(np.float32), np.concatenate(y), np.concatenate(star)


def cnn_scores(X, y, star, Xv, seed):
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # early stopping uses stars from the training folds, never the scored fold
    tr, es = next(GroupShuffleSplit(1, test_size=0.15, random_state=seed)
                  .split(X, y, star))
    Xt, yt = torch.tensor(X[tr]), torch.tensor(y[tr], dtype=torch.float32)
    Xe, ye = torch.tensor(X[es]), torch.tensor(y[es], dtype=torch.float32)

    model = TransitNet().to(device)
    model(Xt[:2].to(device))
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    loss_fn = nn.BCEWithLogitsLoss(
        pos_weight=((len(yt) - yt.sum()) / yt.sum()).to(device))

    best, state, wait = float("inf"), None, 0
    for epoch in range(40):
        model.train()
        for idx in torch.randperm(len(yt)).split(32):
            if len(idx) < 2:
                continue
            xb = Xt[idx].clone()
            flip = torch.rand(len(idx)) < 0.5
            xb[flip] = torch.cat([xb[flip, :2001].flip(1), xb[flip, 2001:].flip(1)], 1)
            loss = loss_fn(model(xb.to(device)), yt[idx].to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
        p = torch.tensor(predict(model, Xe, device)).clamp(1e-7, 1 - 1e-7)
        val_loss = nn.functional.binary_cross_entropy(p, ye).item()
        if val_loss < best:
            best, state, wait = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait == 15:
                break
    model.load_state_dict(state)
    return predict(model, torch.tensor(Xv), device)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()

    X, y, star = load_pool()
    print(f"{len(y)} signals, {y.sum()} planets, {len(np.unique(star))} stars")
    rows = []
    folds = StratifiedGroupKFold(args.folds, shuffle=True, random_state=42)
    for fold, (tr, va) in enumerate(folds.split(X, y, star), 1):
        scores = {
            "logistic regression": LogisticRegression(C=0.1, max_iter=5000)
                .fit(X[tr], y[tr]).predict_proba(X[va])[:, 1],
            "random forest": RandomForestClassifier(n_estimators=300, random_state=42)
                .fit(X[tr], y[tr]).predict_proba(X[va])[:, 1],
            "cnn": cnn_scores(X[tr], y[tr], star[tr], X[va], seed=fold),
        }
        for name, p in scores.items():
            rows.append(dict(model=name, fold=fold,
                             pr_auc=average_precision_score(y[va], p),
                             roc_auc=roc_auc_score(y[va], p)))
            print(f"fold {fold}  {name}: PR-AUC {rows[-1]['pr_auc']:.3f}", flush=True)

    df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    df.to_csv("results/metrics.csv", index=False)
    print(df.groupby("model")[["pr_auc", "roc_auc"]].agg(["mean", "std"]).round(3))


if __name__ == "__main__":
    main()