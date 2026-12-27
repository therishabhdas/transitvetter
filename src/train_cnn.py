"""Two-branch 1D CNN. Run from the repo root: python src/train_cnn.py"""
import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from baseline import load  # same star-level split as the baselines


def conv_branch(channels, pool):
    layers, last = [], 1
    for c in channels:
        layers += [nn.Conv1d(last, c, 5, padding=2), nn.BatchNorm1d(c), nn.ReLU(),
                   nn.Conv1d(c, c, 5, padding=2), nn.BatchNorm1d(c), nn.ReLU(),
                   nn.MaxPool1d(pool, stride=2)]
        last = c
    return nn.Sequential(*layers, nn.Flatten())


class TransitNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.glob = conv_branch([16, 32, 64, 128, 256], 5)
        self.local = conv_branch([16, 32], 7)
        self.head = nn.Sequential(
            nn.LazyLinear(256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 256), nn.ReLU(), nn.Dropout(0.3),
            nn.Linear(256, 1))

    def forward(self, x):
        g, l = x[:, None, :2001], x[:, None, 2001:]
        return self.head(torch.cat([self.glob(g), self.local(l)], 1)).squeeze(1)


def predict(model, X, device):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(b.to(device)).sigmoid().cpu()
                          for b in X.split(256)]).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    data = load()
    (Xtr, ytr), (Xv, yv) = data["train"], data["val"]
    Xtr, Xv = (torch.tensor(a, dtype=torch.float32) for a in (Xtr, Xv))
    loader = DataLoader(TensorDataset(Xtr, torch.tensor(ytr, dtype=torch.float32)),
                        batch_size=32, shuffle=True)

    model = TransitNet().to(device)
    model(Xtr[:2].to(device))  # sets the size of the first dense layer
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    weight = torch.tensor((len(ytr) - ytr.sum()) / max(ytr.sum(), 1), device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=weight.float())

    Path("results").mkdir(exist_ok=True)
    best, wait = float("inf"), 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            flip = torch.rand(len(xb), device=device) < 0.5  # mirror in time
            mirrored = torch.cat([xb[:, :2001].flip(1), xb[:, 2001:].flip(1)], 1)
            xb = torch.where(flip[:, None], mirrored, xb)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
        p = predict(model, Xv, device)
        p_safe = np.clip(p, 1e-7, 1 - 1e-7)
        val_loss = -np.mean(yv * np.log(p_safe) + (1 - yv) * np.log(1 - p_safe))
        print(f"epoch {epoch:2d}  train loss {total / len(ytr):.3f}  "
              f"val loss {val_loss:.3f}  PR-AUC {average_precision_score(yv, p):.3f}  "
              f"ROC-AUC {roc_auc_score(yv, p):.3f}", flush=True)
        if val_loss < best:
            best, wait = val_loss, 0
            torch.save(model.state_dict(), "results/transitnet.pt")
        else:
            wait += 1
            if wait == 15:
                print("stopping early")
                break


if __name__ == "__main__":
    main()