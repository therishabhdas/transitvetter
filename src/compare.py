"""CNN with odd/even/secondary inputs vs the original, on the same folds.

Needs results/predictions.csv from errors.py. Run: python src/compare.py
"""
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from torch import nn

from errors import load_info
from evaluate import load_pool
from train_cnn import conv_branch, predict


class ExtraNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.glob = conv_branch([16, 32, 64, 128, 256], 5)
        self.local = conv_branch([16, 32], 7)
        self.extra = conv_branch([16, 32], 7)
        self.extra[0] = nn.Conv1d(3, 16, 5, padding=2)  # odd, even, secondary
        self.head = nn.Sequential(
            nn.LazyLinear(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 1))

    def forward(self, x):
        parts = [self.glob(x[:, None, :2001]), self.local(x[:, None, 2001:2202]),
                 self.extra(x[:, 2202:].reshape(len(x), 3, 201))]
        return self.head(torch.cat(parts, 1)).squeeze(1)


def mirror(xb):
    """Flip each view in time separately."""
    sizes = [2001, 201, 201, 201, 201]
    return torch.cat([s.flip(1) for s in xb.split(sizes, 1)], 1)


def train_and_score(X, y, star, Xv, seed):
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr, es = next(GroupShuffleSplit(1, test_size=0.15, random_state=seed)
                  .split(X, y, star))
    Xt, yt = torch.tensor(X[tr]), torch.tensor(y[tr], dtype=torch.float32)
    Xe, ye = torch.tensor(X[es]), torch.tensor(y[es], dtype=torch.float32)
    model = ExtraNet().to(device)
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
            xb = Xt[idx]
            flip = torch.rand(len(idx)) < 0.5
            xb = torch.where(flip[:, None], mirror(xb), xb)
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
    X, y, star = load_pool()
    info = load_info()
    extra = np.vstack([np.load(Path("data/extra") / f"{k}.npz")["views"]
                       for k in info.kepid.unique()])
    X = np.hstack([X, extra.reshape(len(extra), -1)]).astype(np.float32)

    old = pd.read_csv("results/predictions.csv")
    info = info.merge(old, on=["kepid", "planet", "label"], how="left")
    assert len(info) == len(X) and info.score.notna().all(), "rerun errors.py first"
    info["new_score"] = np.nan

    folds = StratifiedGroupKFold(5, shuffle=True, random_state=42)
    for fold, (tr, va) in enumerate(folds.split(X, y, star), 1):
        info.loc[va, "new_score"] = train_and_score(X[tr], y[tr], star[tr], X[va], fold)
        a = average_precision_score(y[va], info.score.values[va])
        b = average_precision_score(y[va], info.new_score.values[va])
        print(f"fold {fold}: PR-AUC before {a:.3f}, after {b:.3f}", flush=True)

    info.to_csv("results/comparison.csv", index=False)
    for name in ["score", "new_score"]:
        yes = info[name] >= 0.5
        print(f"{name}: planets found {(yes & (info.label == 'PC')).sum()}, "
              f"AFP false alarms {(yes & (info.label == 'AFP')).sum()}, "
              f"NTP false alarms {(yes & (info.label == 'NTP')).sum()}")


if __name__ == "__main__":
    main()